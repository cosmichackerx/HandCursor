"""
Comprehensive automated tests for HandCursor (Cursor Move, Left Click, Right Click).
Tests core systems, gesture recognition, anti-jitter smoothing, and configuration.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from config import AppConfig
from core.gesture_engine import GestureEngine, Gesture
from core.hand_tracker import HandData, HandTracker
from core.smoothing import CursorSmoother, KalmanFilter1D, ExponentialMovingAverage
from core.cursor_controller import CursorController


class TestHandCursorCore(unittest.TestCase):

    def test_config_load_and_save(self):
        """Test configuration serialization and defaults."""
        cfg = AppConfig.load()
        self.assertEqual(cfg.camera_width, 640)
        self.assertEqual(cfg.camera_height, 480)
        self.assertIn("pointer", cfg.gestures_enabled)
        self.assertTrue(cfg.gestures_enabled["pointer"])
        self.assertIn("left_click", cfg.gestures_enabled)
        self.assertTrue(cfg.gestures_enabled["left_click"])
        self.assertIn("right_click", cfg.gestures_enabled)
        self.assertTrue(cfg.gestures_enabled["right_click"])
        self.assertIn("drag", cfg.gestures_enabled)
        self.assertTrue(cfg.gestures_enabled["drag"])
        self.assertIn("show_task_view", cfg.gestures_enabled)
        self.assertTrue(cfg.gestures_enabled["show_task_view"])
        self.assertEqual(cfg.max_hands, 2)

    def test_kalman_filter_convergence(self):
        """Test that Kalman filter smooths noisy input toward true position."""
        kf = KalmanFilter1D(process_noise=1.0, measurement_noise=10.0, initial_value=100.0)
        # Feed noisy measurements around 200
        for _ in range(20):
            val = kf.update(200.0 + np.random.normal(0, 5))
        self.assertAlmostEqual(val, 200.0, delta=10.0)

    def test_cursor_smoother_2d(self):
        """Test 2D CursorSmoother outputs valid coordinates."""
        smoother = CursorSmoother(process_noise=1.0, measurement_noise=15.0)
        res = smoother.update(500.0, 500.0)
        self.assertIsNotNone(res.x)
        self.assertIsNotNone(res.y)
        self.assertEqual(res.raw_x, 500.0)
        self.assertEqual(res.raw_y, 500.0)

    def test_tracker_rejects_degenerate_hand_landmarks(self):
        landmarks = [(0.5, 0.5, 0.0)] * 21
        self.assertFalse(HandTracker._is_plausible_hand(landmarks))
        landmarks[0] = (0.5, 0.8, 0.0)
        landmarks[9] = (0.5, 0.4, 0.0)
        self.assertFalse(HandTracker._is_plausible_hand(landmarks))
        for mcp, pip, dip, tip, dx in (
            (5, 6, 7, 8, -0.15),
            (9, 10, 11, 12, -0.05),
            (13, 14, 15, 16, 0.05),
            (17, 18, 19, 20, 0.15),
        ):
            landmarks[mcp] = (0.5 + dx, 0.4, 0.0)
            landmarks[pip] = (0.5 + dx, 0.35, 0.0)
            landmarks[dip] = (0.5 + dx, 0.30, 0.0)
            landmarks[tip] = (0.5 + dx, 0.25, 0.0)
        self.assertTrue(HandTracker._is_plausible_hand(landmarks))

    def test_tracker_requires_confident_stable_hand_candidate(self):
        tracker = object.__new__(HandTracker)
        tracker._min_candidate_confidence = 0.60
        tracker._max_hands = 1
        tracker._tracked_centroid = None
        tracker._tracked_area = 0.0
        tracker._tracked_palm_scale = 0.0
        tracker._last_tracked_time = 0.0
        tracker._pending_centroid = None
        tracker._pending_frames = 0

        landmarks = [(0.5, 0.5, 0.0)] * 21
        landmarks[0] = (0.5, 0.85, 0.0)
        for mcp, pip, dip, tip, dx in (
            (5, 6, 7, 8, -0.15),
            (9, 10, 11, 12, -0.05),
            (13, 14, 15, 16, 0.05),
            (17, 18, 19, 20, 0.15),
        ):
            landmarks[mcp] = (0.5 + dx, 0.45, 0.0)
            landmarks[pip] = (0.5 + dx, 0.40, 0.0)
            landmarks[dip] = (0.5 + dx, 0.35, 0.0)
            landmarks[tip] = (0.5 + dx, 0.30, 0.0)

        class FakeLandmarker:
            def __init__(self, source_landmarks):
                self.confidence = 0.80
                self.landmarks = source_landmarks

            def detect(self, _image):
                result_landmarks = [
                    SimpleNamespace(x=x, y=y, z=z) for x, y, z in self.landmarks
                ]
                return SimpleNamespace(
                    hand_landmarks=[result_landmarks],
                    handedness=[[
                        SimpleNamespace(category_name="Right", score=self.confidence)
                    ]],
                )

        tracker._landmarker = FakeLandmarker(landmarks)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertEqual(tracker.process(frame, auto_enhance=False), [])
        self.assertEqual(len(tracker.process(frame, auto_enhance=False)), 1)

        tracker._tracked_palm_scale = 0.05
        tracker._landmarker.landmarks = [
            (x + 0.30, y, z) for x, y, z in landmarks
        ]
        self.assertEqual(tracker.process(frame, auto_enhance=False), [])
        self.assertEqual(len(tracker.process(frame, auto_enhance=False)), 1)

        tracker._tracked_centroid = None
        tracker._last_tracked_time = 0.0
        tracker._pending_centroid = None
        tracker._pending_frames = 0
        tracker._landmarker.confidence = 0.59
        self.assertEqual(tracker.process(frame, auto_enhance=False), [])

    def test_tracker_keeps_two_stable_hands_for_bilateral_gesture(self):
        tracker = object.__new__(HandTracker)
        tracker._min_candidate_confidence = 0.60
        tracker._max_hands = 2
        tracker._tracked_centroid = None
        tracker._tracked_area = 0.0
        tracker._tracked_palm_scale = 0.0
        tracker._last_tracked_time = 0.0
        tracker._pending_centroid = None
        tracker._pending_frames = 0

        base = [(0.5, 0.5, 0.0)] * 21
        base[0] = (0.5, 0.85, 0.0)
        for mcp, pip, dip, tip, dx in (
            (5, 6, 7, 8, -0.15),
            (9, 10, 11, 12, -0.05),
            (13, 14, 15, 16, 0.05),
            (17, 18, 19, 20, 0.15),
        ):
            base[mcp] = (0.5 + dx, 0.45, 0.0)
            base[pip] = (0.5 + dx, 0.40, 0.0)
            base[dip] = (0.5 + dx, 0.35, 0.0)
            base[tip] = (0.5 + dx, 0.30, 0.0)
        second = [(x + 0.30, y, z) for x, y, z in base]

        class FakeLandmarker:
            def detect(self, _image):
                return SimpleNamespace(
                    hand_landmarks=[
                        [SimpleNamespace(x=x, y=y, z=z) for x, y, z in candidate]
                        for candidate in (base, second)
                    ],
                    handedness=[
                        [SimpleNamespace(category_name="Right", score=0.9)],
                        [SimpleNamespace(category_name="Left", score=0.9)],
                    ],
                )

        tracker._landmarker = FakeLandmarker()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertEqual(tracker.process(frame, auto_enhance=False), [])
        self.assertEqual(len(tracker.process(frame, auto_enhance=False)), 2)

    def test_task_view_shortcut_uses_win_tab(self):
        from unittest.mock import patch

        with (
            patch("core.cursor_controller._user32.keybd_event") as key_event,
            patch("core.cursor_controller.time.sleep"),
        ):
            CursorController.show_task_view()
        self.assertEqual(
            [call.args[:3] for call in key_event.call_args_list],
            [
                (0x5B, 0, 0),
                (0x09, 0, 0),
                (0x09, 0, 2),
                (0x5B, 0, 2),
            ],
        )

    def test_gesture_engine_initialization(self):
        """Test GestureEngine initializes with correct screen dimensions."""
        engine = GestureEngine(screen_width=1920, screen_height=1080)
        self.assertEqual(engine.screen_width, 1920)
        self.assertEqual(engine.screen_height, 1080)

    def test_gesture_engine_pointer_detection(self):
        """Test that index finger up triggers POINTER gesture."""
        engine = GestureEngine(screen_width=1920, screen_height=1080)
        landmarks = [(0.5, 0.5, 0.0)] * 21
        # Index extended: tip.y (0.2) < pip.y (0.5)
        landmarks[6] = (0.5, 0.5, 0.0)   # INDEX_PIP
        landmarks[8] = (0.5, 0.2, 0.0)   # INDEX_TIP
        # Other fingers folded (tip.y > pip.y)
        for tip, pip in [(12, 10), (16, 14), (20, 18)]:
            landmarks[pip] = (0.5, 0.6, 0.0)
            landmarks[tip] = (0.5, 0.7, 0.0)
        # Thumb folded
        landmarks[4] = (0.5, 0.7, 0.0)
        landmarks[3] = (0.4, 0.7, 0.0)

        hand = HandData(landmarks=landmarks, handedness="Right", landmark_pixels=[(320, 240)] * 21)
        res = engine.update(hand)
        self.assertEqual(res.gesture, Gesture.POINTER)
        self.assertGreater(res.cursor_x, 0)
        self.assertGreater(res.cursor_y, 0)

    def test_closed_fist_drags_and_open_hand_releases(self):
        engine = GestureEngine(screen_width=1920, screen_height=1080)
        landmarks = [(0.5, 0.5, 0.0)] * 21
        landmarks[0] = (0.5, 0.8, 0.0)
        landmarks[9] = (0.5, 0.4, 0.0)
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            landmarks[pip] = (0.5, 0.55, 0.0)
            landmarks[tip] = (0.5, 0.60, 0.0)
        landmarks[2] = (0.50, 0.50, 0.0)
        landmarks[3] = (0.50, 0.50, 0.0)
        landmarks[4] = (0.50, 0.60, 0.0)

        pointing_landmarks = landmarks.copy()
        pointing_landmarks[6] = (0.5, 0.55, 0.0)
        pointing_landmarks[8] = (0.5, 0.30, 0.0)
        pointing = HandData(
            landmarks=pointing_landmarks,
            handedness="Right",
            landmark_pixels=[(320, 240)] * 21,
        )
        pointer_result = engine.update(pointing)
        self.assertEqual(pointer_result.gesture, Gesture.POINTER)

        fist = HandData(landmarks=landmarks.copy(), handedness="Right", landmark_pixels=[(320, 240)] * 21)
        self.assertEqual(engine.update(fist).gesture, Gesture.NONE)
        drag_result = engine.update(fist)
        self.assertEqual(drag_result.gesture, Gesture.DRAG)
        self.assertAlmostEqual(drag_result.cursor_x, pointer_result.cursor_x, delta=1.0)
        self.assertAlmostEqual(drag_result.cursor_y, pointer_result.cursor_y, delta=1.0)

        landmarks = [(x + 0.05, y, z) for x, y, z in landmarks]
        fist = HandData(landmarks=landmarks.copy(), handedness="Right", landmark_pixels=[(320, 240)] * 21)
        moved_result = engine.update(fist)
        self.assertEqual(moved_result.gesture, Gesture.DRAG)
        self.assertGreater(moved_result.cursor_x, drag_result.cursor_x)

        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            landmarks[pip] = (0.5, 0.55, 0.0)
            landmarks[tip] = (0.5, 0.30, 0.0)
        landmarks[4] = (0.30, 0.45, 0.0)
        open_hand = HandData(landmarks=landmarks, handedness="Right", landmark_pixels=[(320, 240)] * 21)
        self.assertEqual(engine.update(open_hand).gesture, Gesture.NONE)
        release_result = engine.update(open_hand)
        self.assertEqual(release_result.gesture, Gesture.OPEN_HAND)
        self.assertAlmostEqual(release_result.cursor_x, moved_result.cursor_x, delta=1.0)

    def test_cursor_controller_methods(self):
        """Test cursor controller methods without interacting with the desktop."""
        from unittest.mock import patch
        with patch("core.cursor_controller._user32.SetCursorPos") as move, \
             patch("core.cursor_controller._user32.mouse_event") as mouse:
            CursorController.move_cursor(100, 100)
            CursorController.left_click()
            CursorController.right_click()
        move.assert_called_once_with(100, 100)
        self.assertEqual(mouse.call_count, 4)

    def test_window_move_rejects_popup_menu_targets(self):
        """A popup menu must not be dragged or treated as an ordinary window."""
        from unittest.mock import patch

        def set_popup_class(_hwnd, name_buffer, _length):
            name_buffer.value = "#32768"
            return len(name_buffer.value)

        with (
            patch.object(CursorController, "get_cursor_position", return_value=(200, 100)),
            patch("core.cursor_controller._user32.WindowFromPoint", return_value=10),
            patch("core.cursor_controller._user32.GetClassNameW", side_effect=set_popup_class),
            patch("core.cursor_controller._user32.GetAncestor") as get_ancestor,
        ):
            self.assertFalse(CursorController.start_window_move())
            self.assertTrue(CursorController._window_move_blocked)
            get_ancestor.assert_not_called()
        CursorController.end_window_move()

    def test_one_euro_filter_responsiveness(self):
        """Test OneEuroFilter1D smooths small jitters while tracking fast changes."""
        from core.smoothing import OneEuroFilter1D
        oef = OneEuroFilter1D(min_cutoff=1.0, beta=0.007)
        # Seed at t=0
        v0 = oef.update(100.0, timestamp=0.0)
        self.assertEqual(v0, 100.0)
        # Small jitter around 100 at t=33ms
        v_smooth = oef.update(101.0, timestamp=0.033)
        self.assertLess(abs(v_smooth - 100.0), 0.5)
        # Fast jump to 500 at t=66ms
        v_jump = oef.update(500.0, timestamp=0.066)
        self.assertGreater(v_jump, 300.0)

    def test_interaction_margin_mapping(self):
        """Test active interaction margin maps correctly to screen edges."""
        engine = GestureEngine(screen_width=1920, screen_height=1080, margin=0.15)
        # Point right at the left margin (0.15) -> maps to 0.0 (left edge of screen)
        x_min, _ = engine._map_to_screen(0.15, 0.5)
        self.assertAlmostEqual(x_min, 0.0, places=1)

        # Point right at the right margin (0.85) -> maps to 1919.0 (right edge of screen)
        x_max, _ = engine._map_to_screen(0.85, 0.5)
        self.assertAlmostEqual(x_max, 1919.0, places=1)

        # Point in exact center (0.5) -> maps to screen center (959.5)
        x_mid, y_mid = engine._map_to_screen(0.5, 0.5)
        self.assertAlmostEqual(x_mid, 959.5, delta=2.0)
        self.assertAlmostEqual(y_mid, 539.5, delta=2.0)

    def test_cursor_smoother_stationary_hysteresis_lock(self):
        """Test that stationary noisy input produces 100% frozen cursor output (0px jitter)."""
        import random
        smoother = CursorSmoother(deadzone_pixels=20.0)
        rng = random.Random(42)
        base_x, base_y = 500.0, 500.0
        outputs = []
        for _ in range(30):
            nx = rng.uniform(-10.0, 10.0)
            ny = rng.uniform(-10.0, 10.0)
            res = smoother.update(base_x + nx, base_y + ny)
            outputs.append((res.x, res.y))

        # Output must be locked to a single coordinate
        self.assertEqual(len(set(outputs)), 1)
        self.assertTrue(smoother.is_locked)


if __name__ == "__main__":
    unittest.main()
