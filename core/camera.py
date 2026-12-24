"""Webcam reader that always hands over the newest frame."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Optional

# Otherwise some webcams take many seconds to open.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_RELEASE_WAIT_SECONDS = 5.0


class Camera:
    """Reads the webcam on its own thread so stale frames never queue up."""

    _in_use = threading.Lock()  # A webcam can take seconds to let go after close()

    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        self._start(lambda: self._open(index, width, height, fps))

    def _start(self, open_capture: Callable[[], Any]) -> None:
        """Run a capture on one thread for its whole life.

        Windows camera drivers can corrupt memory if a capture is opened on one
        thread and read or released on another.
        """
        self._opened = threading.Event()
        self._error: Optional[Exception] = None
        self._ready = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._stopping = False
        self._thread = threading.Thread(
            target=self._run, args=(open_capture,), daemon=True, name="Camera"
        )
        self._thread.start()
        self._opened.wait()
        if self._error is not None:
            raise RuntimeError("Cannot open camera") from self._error

    @property
    def problem(self) -> str:
        """Why no picture is arriving, for the user."""
        return "Camera not responding"

    @staticmethod
    def _open(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
        size_and_rate = [
            cv2.CAP_PROP_FRAME_WIDTH, width,
            cv2.CAP_PROP_FRAME_HEIGHT, height,
            cv2.CAP_PROP_FPS, fps,
        ]
        compressed = [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")]
        # Media Foundation delivers more frames than the older DirectShow. The
        # settings go in with the open: changing them later restarts the camera.
        for backend, options in (
            (cv2.CAP_MSMF, size_and_rate),
            (cv2.CAP_DSHOW, compressed + size_and_rate),
        ):
            capture = cv2.VideoCapture(index, backend, options)
            if capture.isOpened():
                return capture
            capture.release()
        raise RuntimeError("Cannot open camera")

    def _run(self, open_capture: Callable[[], Any]) -> None:
        is_owner = Camera._in_use.acquire(timeout=_RELEASE_WAIT_SECONDS)
        try:
            self._read_until_closed(open_capture)
        finally:
            if is_owner:
                Camera._in_use.release()

    def _read_until_closed(self, open_capture: Callable[[], Any]) -> None:
        try:
            capture = open_capture()
        except Exception as exc:
            self._error = exc
            return
        finally:
            self._opened.set()
        try:
            while not self._stopping:
                ok, frame = capture.read()
                if not ok:
                    time.sleep(0.01)
                    continue
                with self._ready:
                    self._frame = frame
                    self._ready.notify()
        except cv2.error:
            logger.exception("Camera reading failed.")
        finally:
            capture.release()

    def read(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        """Wait for a frame not returned before; None if the camera is silent."""
        with self._ready:
            if self._frame is None:
                self._ready.wait(timeout)
            frame, self._frame = self._frame, None
            return frame

    def close(self) -> None:
        self._stopping = True
        self._thread.join(timeout=2.0)
