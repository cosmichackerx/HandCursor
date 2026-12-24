"""Uses an Android phone as the camera, through its USB cable.

Two ways in, both over adb (Android's USB debugging link):

* "direct": scrcpy's small server streams the camera as H.264. Nothing is
  installed on the phone, but it needs Android 12 or newer.
* "app": the IP Webcam app streams from the phone, for older versions.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile
from collections import deque
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from core.camera import Camera

logger = logging.getLogger(__name__)

# The server refuses a client of any other version, so all three go together.
_VERSION = "5.2"
_DOWNLOAD_URL = (
    f"https://github.com/Genymobile/scrcpy/releases/download/v{_VERSION}/scrcpy-win64-v{_VERSION}.zip"
)
_DOWNLOAD_SHA256 = "f5f70ed1f7fa09577f1b6d79743623bfd52f325c5e4d3c37eec6771d8234e0fa"
_DOWNLOAD_FILES = ("adb.exe", "AdbWinApi.dll", "AdbWinUsbApi.dll", "scrcpy-server")

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools" / "scrcpy"
_REMOTE_SERVER = "/data/local/tmp/handcursor-scrcpy.jar"
_IP_WEBCAM_PORT = 8080
_DIRECT_MIN_SDK = 31  # Android 12

_CONNECT_SECONDS = 12.0
_RETRY_SECONDS = 1.5
_LONGEST_SIDE = 640
_ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}
# Without these, video players buffer seconds of picture before showing any.
_LOW_DELAY = "fflags;nobuffer|flags;low_delay|probesize;32768|analyzeduration;0"


class PhoneError(Exception):
    """A connection problem, worded for the user."""


# ── Tools ────────────────────────────────────────────────────────────────────


def find_adb() -> Optional[Path]:
    """Prefer an adb the user already has: two versions fight over the phone."""
    sdk = Path(os.environ.get("LOCALAPPDATA", "")) / "Android/Sdk/platform-tools/adb.exe"
    on_path = shutil.which("adb")
    for candidate in (on_path and Path(on_path), sdk, TOOLS_DIR / "adb.exe"):
        if candidate and candidate.is_file():
            return candidate
    return None


def needs_setup(mode: str) -> bool:
    return find_adb() is None or (
        mode == "direct" and not (TOOLS_DIR / "scrcpy-server").is_file()
    )


def install_tools(on_progress: Callable[[float], None]) -> None:
    """Download scrcpy's official release and keep the four files needed."""
    TOOLS_DIR.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TOOLS_DIR.parent) as folder:
        archive = Path(folder) / "scrcpy.zip"
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(_DOWNLOAD_URL, timeout=20) as reply, archive.open("wb") as out:
                total = int(reply.headers.get("Content-Length") or 0)
                done = 0
                while chunk := reply.read(1 << 16):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if total:
                        on_progress(done / total)
        except OSError as exc:
            raise PhoneError("The download failed. Check your internet connection and try again.") from exc
        if digest.hexdigest() != _DOWNLOAD_SHA256:
            raise PhoneError("The download was damaged, so it wasn't installed. Try again.")

        TOOLS_DIR.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as contents:
            for entry in contents.infolist():
                name = Path(entry.filename).name
                if name in _DOWNLOAD_FILES:
                    (TOOLS_DIR / name).write_bytes(contents.read(entry))


def _adb_command(*args: str) -> List[str]:
    adb = find_adb()
    if adb is None:
        raise PhoneError("Set up phone support in the Alter Cam tab.")
    return [str(adb), *args]


def _adb(*args: str, timeout: float = 15.0) -> str:
    try:
        result = subprocess.run(
            _adb_command(*args), capture_output=True, text=True, encoding="utf-8",
            errors="replace", stdin=subprocess.DEVNULL, timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PhoneError("The phone isn't answering. Unplug the cable and plug it back in.") from exc
    if result.returncode != 0:
        logger.warning("adb %s failed: %s", args, (result.stderr or result.stdout).strip())
        raise PhoneError("The phone connection failed. Unplug the cable and plug it back in.")
    return result.stdout


def find_phone() -> Tuple[str, str]:
    """Return the connected phone's serial number and model name."""
    problem = "No phone found. Plug it in with a USB cable and turn on USB debugging."
    for line in _adb("devices", "-l").splitlines()[1:]:
        parts = line.split()
        if len(parts) < 2 or parts[0].startswith("emulator-"):
            continue
        if parts[1] == "device":
            model = next((p[6:] for p in parts if p.startswith("model:")), "Your phone")
            return parts[0], model.replace("_", " ")
        if parts[1] == "unauthorized":
            problem = "Look at your phone and tap Allow on the USB debugging message."
        else:
            problem = "The phone isn't ready. Unlock it, or plug the cable back in."
    raise PhoneError(problem)


# ── Video ────────────────────────────────────────────────────────────────────


class PhoneCapture:
    """Reads like cv2.VideoCapture, and reconnects whenever the phone drops."""

    def __init__(self, mode: str, facing: str, rotation: int) -> None:
        self.rotation = rotation
        self.problem = "Connecting to your phone…"
        self._mode = mode
        self._facing = facing
        self._cancelled = threading.Event()
        self._video: Optional[cv2.VideoCapture] = None
        self._server: Optional[subprocess.Popen] = None
        self._server_log: deque[str] = deque(maxlen=20)
        self._serial = ""
        self._port = ""

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._video is None:
            try:
                self._connect()
            except PhoneError as exc:
                self.problem = str(exc)
                self.release()
                self._cancelled.wait(_RETRY_SECONDS)
                return False, None
        ok, frame = self._video.read()
        if not ok:
            self.problem = "Reconnecting to your phone…"
            self.release()
            return False, None
        self.problem = ""
        return True, self._prepare(frame)

    def cancel(self) -> None:
        """Make a blocked read return; safe to call from any thread."""
        self._cancelled.set()
        self._stop_server()

    def release(self) -> None:
        if self._video is not None:
            self._video.release()
            self._video = None
        self._stop_server()
        if self._port:
            try:
                _adb("-s", self._serial, "forward", "--remove", f"tcp:{self._port}", timeout=2.0)
            except PhoneError:
                pass  # Unplugging already removed it
            self._port = ""

    def _prepare(self, frame: np.ndarray) -> np.ndarray:
        scale = _LONGEST_SIDE / max(frame.shape[:2])
        if scale < 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        turn = _ROTATIONS.get(self.rotation)
        return frame if turn is None else cv2.rotate(frame, turn)

    def _connect(self) -> None:
        self._serial, _ = find_phone()
        if self._mode == "app":
            self._forward(f"tcp:{_IP_WEBCAM_PORT}")
            self._video = self._open(f"http://127.0.0.1:{self._port}/video", "")
            if self._video is None:
                raise PhoneError("Open the IP Webcam app on your phone and tap Start server.")
            return

        self._start_server()
        deadline = time.monotonic() + _CONNECT_SECONDS
        while time.monotonic() < deadline and not self._cancelled.is_set():
            # Until the server listens, adb accepts the connection and drops it.
            self._video = self._open(f"tcp://127.0.0.1:{self._port}", "|input_format;h264")
            if self._video is not None:
                return
            if self._server is None or self._server.poll() is not None:
                break
            self._cancelled.wait(0.2)
        logger.warning("Phone camera did not start: %s", " / ".join(self._server_log))
        raise PhoneError(
            "The phone's camera didn't start. Unlock the phone and close other camera apps."
        )

    def _forward(self, target: str) -> None:
        self._port = _adb("-s", self._serial, "forward", "tcp:0", target).strip()

    def _start_server(self) -> None:
        server = TOOLS_DIR / "scrcpy-server"
        if not server.is_file():
            raise PhoneError("Set up phone support in the Alter Cam tab.")
        version = _adb("-s", self._serial, "shell", "getprop", "ro.build.version.sdk").strip()
        if version.isdigit() and int(version) < _DIRECT_MIN_SDK:
            raise PhoneError(
                "This phone is older than Android 12. In the Alter Cam tab, set Connection to IP Webcam app."
            )
        _adb("-s", self._serial, "push", str(server), _REMOTE_SERVER)
        session = f"{random.getrandbits(31):08x}"
        self._forward(f"localabstract:scrcpy_{session}")
        self._server_log.clear()
        self._server = subprocess.Popen(
            _adb_command(
                "-s", self._serial, "shell", f"CLASSPATH={_REMOTE_SERVER}", "app_process", "/",
                "com.genymobile.scrcpy.Server", _VERSION, f"scid={session}", "tunnel_forward=true",
                "audio=false", "control=false", "cleanup=false", "raw_stream=true",
                "video_source=camera", f"camera_facing={self._facing}", "camera_ar=4:3",
                f"max_size={_LONGEST_SIDE}", "camera_fps=30", "video_bit_rate=4000000",
            ),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW,
        )
        threading.Thread(
            target=self._keep_log, args=(self._server,), daemon=True, name="PhoneLog"
        ).start()

    def _keep_log(self, server: subprocess.Popen) -> None:
        for line in server.stdout:
            self._server_log.append(line.strip())

    def _stop_server(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.kill()

    @staticmethod
    def _open(url: str, extra: str) -> Optional[cv2.VideoCapture]:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = _LOW_DELAY + extra
        video = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
            cv2.CAP_PROP_N_THREADS, 1,  # Each extra decoder thread adds a frame of delay
        ])
        if video.isOpened():
            return video
        video.release()
        return None


class PhoneCamera(Camera):
    """A Camera fed by a phone. Opens at once and connects in the background."""

    def __init__(self, mode: str, facing: str, rotation: int) -> None:
        self._phone = PhoneCapture(mode, facing, rotation)
        self._start(lambda: self._phone)

    @property
    def problem(self) -> str:
        return self._phone.problem or super().problem

    @property
    def is_streaming(self) -> bool:
        return not self._phone.problem

    def set_rotation(self, rotation: int) -> None:
        self._phone.rotation = rotation

    def close(self) -> None:
        self._phone.cancel()
        super().close()
