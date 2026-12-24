import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.camera import Camera


class CameraThreadTests(unittest.TestCase):
    def fake(self, opens=True):
        threads = self.threads = {}

        class Capture:
            def __init__(self, *_):
                threads["open"] = threading.get_ident()

            def isOpened(self):
                return opens

            def set(self, *_):
                return True

            def read(self):
                threads["read"] = threading.get_ident()
                time.sleep(0.005)
                return True, np.zeros((4, 4, 3), np.uint8)

            def release(self):
                threads["release"] = threading.get_ident()

            def __del__(self):
                threads["destroy"] = threading.get_ident()

        return patch("cv2.VideoCapture", Capture)

    def test_driver_only_ever_sees_one_thread(self):
        with self.fake():
            camera = Camera(0, 640, 480, 30)
            self.assertIsNotNone(camera.read())
            camera.close()
        self.assertEqual(set(self.threads), {"open", "read", "release", "destroy"})
        self.assertEqual(len(set(self.threads.values())), 1)
        self.assertNotIn(threading.get_ident(), self.threads.values())

    def test_restart_waits_for_a_slow_release(self):
        events = []

        class Slow:
            def __init__(self, *_):
                events.append("open")

            def isOpened(self):
                return True

            def read(self):
                time.sleep(0.005)
                return True, np.zeros((4, 4, 3), np.uint8)

            def release(self):
                time.sleep(2.4)  # Longer than close() waits
                events.append("released")

        with patch("cv2.VideoCapture", Slow):
            first = Camera(0, 640, 480, 30)
            first.close()
            second = Camera(0, 640, 480, 30)
            self.assertEqual(events, ["open", "released", "open"])
            second.close()
            second._thread.join()

    def test_missing_camera_raises(self):
        with self.fake(opens=False), self.assertRaises(RuntimeError):
            Camera(0, 640, 480, 30)


if __name__ == "__main__":
    unittest.main()
