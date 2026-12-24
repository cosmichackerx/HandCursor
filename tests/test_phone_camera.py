import hashlib
import io
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import phone_camera
from core.phone_camera import PhoneCamera, PhoneCapture, PhoneError, find_phone, install_tools


class FindPhoneTests(unittest.TestCase):
    def find(self, *lines):
        listing = "\n".join(("List of devices attached", *lines, ""))
        with patch.object(phone_camera, "_adb", return_value=listing):
            return find_phone()

    def test_ready_phone_is_named(self):
        self.assertEqual(
            self.find("R5CT  device product:o1s model:SM_G991B device:o1s transport_id:1"),
            ("R5CT", "SM G991B"),
        )

    def test_ready_phone_wins_over_one_waiting_for_approval(self):
        self.assertEqual(self.find("A unauthorized", "B device model:Pixel_7")[0], "B")

    def test_each_problem_says_what_to_do(self):
        for lines, hint in (
            ((), "Plug it in"),
            (("A unauthorized transport_id:1",), "tap Allow"),
            (("A offline",), "Unlock"),
            (("emulator-5554 device",), "Plug it in"),
        ):
            with self.assertRaisesRegex(PhoneError, hint):
                self.find(*lines)


class InstallTests(unittest.TestCase):
    def install(self, digest=None):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            for name in (*phone_camera._DOWNLOAD_FILES, "scrcpy.exe"):
                archive.writestr(f"scrcpy-win64/{name}", name)
        body = data.getvalue()
        reply = io.BytesIO(body)
        reply.headers = {"Content-Length": str(len(body))}
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        target = Path(folder.name) / "tools" / "scrcpy"
        progress = []
        with patch.object(phone_camera, "TOOLS_DIR", target), patch.object(
            phone_camera, "_DOWNLOAD_SHA256", digest or hashlib.sha256(body).hexdigest()
        ), patch("urllib.request.urlopen", return_value=reply):
            try:
                install_tools(progress.append)
            finally:
                self.files = sorted(p.name for p in target.parent.rglob("*") if p.is_file())
        return progress

    def test_keeps_only_the_needed_files(self):
        self.assertEqual(self.install()[-1], 1.0)
        self.assertEqual(self.files, sorted(phone_camera._DOWNLOAD_FILES))

    def test_altered_download_is_not_installed(self):
        with self.assertRaisesRegex(PhoneError, "damaged"):
            self.install(digest="0" * 64)
        self.assertEqual(self.files, [])


class PhoneCaptureTests(unittest.TestCase):
    def test_old_android_is_sent_to_the_app(self):
        capture = PhoneCapture("direct", "front", 0)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "scrcpy-server").touch()
            with patch.object(phone_camera, "TOOLS_DIR", Path(folder)), patch.object(
                phone_camera, "_adb", return_value="30\n"
            ), self.assertRaisesRegex(PhoneError, "IP Webcam"):
                capture._start_server()

    def test_picture_is_shrunk_and_turned(self):
        capture = PhoneCapture("app", "front", 90)
        self.assertEqual(capture._prepare(np.zeros((1080, 1920, 3), np.uint8)).shape, (640, 360, 3))
        capture.rotation = 0
        self.assertEqual(capture._prepare(np.zeros((480, 640, 3), np.uint8)).shape, (480, 640, 3))

    def test_missing_phone_neither_blocks_nor_slows_closing(self):
        with patch.object(phone_camera, "find_phone", side_effect=PhoneError("Plug it in")):
            started = time.monotonic()
            camera = PhoneCamera("direct", "front", 0)
            self.assertIsNone(camera.read(0.3))
            self.assertEqual(camera.problem, "Plug it in")
            self.assertFalse(camera.is_streaming)
            camera.close()
            self.assertLess(time.monotonic() - started, 1.0)
            self.assertFalse(camera._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
