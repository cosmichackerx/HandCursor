"""End-to-end checks: noisy simulated hand in, mouse events out."""

from __future__ import annotations

import math
import random
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from core.cursor_controller import CursorController
from core.gesture_engine import Gesture, GestureEngine
from core.hand_tracker import HandData
from core.pointer_motion import PointerMotion
from gui.app import HandCursorApp
from test_gesture_scenarios import make_hand


class Desk:
    """A fake desktop driven by the real app logic."""

    grab = None  # Replaces what happens when a fist closes over a window

    def __init__(self, seed=0, sensitivity=1.5, noise=0.0015, fps=30.0, mode="trackpad"):
        self.rng = random.Random(seed)
        self.noise, self.fps, self.now = noise, fps, 50.0
        self.cursor, self.events, self.path = (960, 540), [], []
        self.wheel = []
        app = self.app = SimpleNamespace(
            config=SimpleNamespace(gestures_enabled={}, cursor_sensitivity=sensitivity, click_sound=False, scroll_sensitivity=5.0),
            _drag_active=False, _drag_blocked=False, _window_move_active=False,
            _drag_result_anchor=None, _drag_cursor_anchor=None, _drag_smoothed_delta=(0.0, 0.0),
            _scroll_debt=0.0, _last_scroll_time=0.0,
            _left_down=False, _last_press=(float("-inf"), 0, 0),
            _pointer=PointerMotion(1920, 1080, sensitivity, 0.2, mode),
            _gesture_engine=GestureEngine(1920, 1080), _flicker_logger=Mock(),
        )
        for name in (
            "_is_gesture_enabled", "_execute_gesture_action", "_move_drag_cursor", "_release_drag",
            "_press_left_button", "_release_left_button", "_rewind_cursor", "_move_cursor",
            "_scroll", "_play_click",
        ):
            setattr(app, name, MethodType(getattr(HandCursorApp, name), app))

    def frame(self, landmarks):
        self.now += self.rng.uniform(0.85, 1.15) / self.fps
        noisy = [tuple(v + self.rng.gauss(0, self.noise) for v in point) for point in landmarks]
        hand = HandData(noisy, "Right", [(0, 0)] * 21)

        def move(x, y):
            self.cursor = (x, y)

        def log(name):
            return lambda *_: self.events.append((name, self.cursor))

        with (
            patch("gui.app.time.perf_counter", lambda: self.now),
            patch.object(CursorController, "get_cursor_position", lambda: self.cursor),
            patch.object(CursorController, "move_cursor", move),
            patch.object(CursorController, "start_drag", log("down")),
            patch.object(CursorController, "end_drag", log("up")),
            patch.object(CursorController, "right_click", log("right")),
            patch.object(CursorController, "scroll", lambda delta: self.wheel.append(delta)),
            patch.object(CursorController, "start_window_move", self.grab or (lambda: self.events.append(("grab", self.cursor)) or True)),
            patch.object(CursorController, "move_window_by", lambda *_: True),
        ):
            result = self.app._gesture_engine.update(hand, self.now)
            self.app._execute_gesture_action(result.gesture, result)
        self.path.append(self.cursor)
        return result

    def morph(self, start, end, seconds, x0=0.5, x1=None, y0=0.5, y1=None):
        """Blend smoothly between two poses, as a real hand does."""
        x1 = x0 if x1 is None else x1
        y1 = y0 if y1 is None else y1
        frames = max(1, round(seconds * self.fps))
        for i in range(1, frames + 1):
            t = i / frames
            t = t * t * (3 - 2 * t)
            a, b = (make_hand(pose, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t).landmarks for pose in (start, end))
            self.frame([tuple(p + (q - p) * t for p, q in zip(u, v)) for u, v in zip(a, b)])

    def names(self):
        return [name for name, _ in self.events]


class TestPointerControl(unittest.TestCase):
    def test_a_fist_over_a_protected_window_does_not_lock_the_mouse(self):
        for seed in range(10):
            desk = Desk(seed)
            desk.morph("pointer", "pointer", 0.5)

            def refuse():
                CursorController._window_move_blocked = True
                return False

            with patch.object(Desk, "grab", staticmethod(refuse)):
                desk.morph("pointer", "fist", 0.2)
                desk.morph("fist", "fist", 0.5)
            CursorController._window_move_blocked = False
            self.assertEqual(desk.names(), [])
            before = desk.cursor
            desk.morph("fist", "pointer", 0.2)
            desk.morph("pointer", "pointer", 0.6, 0.5, 0.6)
            self.assertNotEqual(desk.cursor, before)
            desk.morph("pointer", "pinch", 0.2)
            desk.morph("pinch", "pinch", 0.15)
            desk.morph("pinch", "pointer", 0.2)
            self.assertEqual(desk.names(), ["down", "up"], seed)

    def click_trials(self, **world):
        for seed in range(40):
            desk = Desk(seed, **world)
            desk.morph("pointer", "pointer", 0.6, 0.45, 0.5)
            desk.morph("pointer", "pointer", 0.5)
            aim = desk.cursor
            closing = desk.rng.uniform(0.10, 0.25)
            desk.morph("pointer", "pinch", closing)
            desk.morph("pinch", "pinch", 0.12)
            desk.morph("pinch", "pointer", 0.12)
            desk.morph("pointer", "pointer", 0.4)
            yield desk, aim

    def test_click_lands_where_the_user_aimed(self):
        for world in ({}, {"fps": 15.0}, {"sensitivity": 3.0}, {"noise": 0.003}):
            with self.subTest(world=world):
                misses = []
                for desk, aim in self.click_trials(**world):
                    self.assertEqual(desk.names(), ["down", "up"])
                    misses.append(math.dist(desk.events[0][1], aim))
                    self.assertEqual(desk.events[0][1], desk.events[1][1])
                self.assertLess(sorted(misses)[-3], 12, misses)

    def test_double_pinch_lands_both_clicks_on_one_pixel(self):
        for seed in range(30):
            desk = Desk(seed, sensitivity=3.0)
            desk.morph("pointer", "pointer", 0.8, 0.45, 0.5)
            for _ in range(2):
                desk.morph("pointer", "pinch", 0.12)
                desk.morph("pinch", "pointer", 0.12)
            desk.morph("pointer", "pointer", 0.3)
            self.assertEqual(desk.names(), ["down", "up", "down", "up"])
            self.assertEqual(len({position for _, position in desk.events}), 1)

    def test_right_click_and_window_grab_keep_the_aim(self):
        for pose, event in (("two", "right"), ("fist", "grab")):
            for seed in range(30):
                desk = Desk(seed)
                desk.morph("pointer", "pointer", 0.6, 0.45, 0.5)
                desk.morph("pointer", "pointer", 0.5)
                aim = desk.cursor
                desk.morph("pointer", pose, 0.15)
                desk.morph(pose, pose, 0.3)
                self.assertEqual(desk.names(), [event])
                self.assertLess(math.dist(desk.events[0][1], aim), 25)

    def test_pinch_drag_moves_with_button_held(self):
        desk = Desk(1)
        desk.morph("pointer", "pointer", 0.6)
        desk.morph("pointer", "pinch", 0.15)
        desk.morph("pinch", "pinch", 0.8, 0.5, 0.65)
        desk.morph("pinch", "pointer", 0.12, 0.65)
        desk.morph("pointer", "pointer", 0.2, 0.65)
        self.assertEqual(desk.names(), ["down", "up"])
        self.assertGreater(desk.events[1][1][0] - desk.events[0][1][0], 150)

    def test_moving_and_resting_never_clicks(self):
        for seed in range(15):
            desk = Desk(seed, noise=0.003)
            x = 0.5
            for _ in range(8):
                target = desk.rng.uniform(0.25, 0.75)
                desk.morph("pointer", "pointer", desk.rng.uniform(0.2, 0.9), x, target)
                x = target
            self.assertEqual(desk.names(), [])

    def test_resting_hand_keeps_cursor_still_at_high_sensitivity(self):
        desk = Desk(3, sensitivity=3.0)
        desk.morph("pointer", "pointer", 3.0)
        settled = desk.path[15:]
        self.assertLessEqual(max(math.dist(p, settled[0]) for p in settled), 6)

    def test_three_fingers_scroll_both_ways_without_clicking(self):
        for target, direction in ((0.38, 1), (0.62, -1)):
            for seed in range(20):
                desk = Desk(seed)
                desk.morph("pointer", "pointer", 0.6)
                aim = desk.cursor
                desk.morph("pointer", "three", 0.15)
                desk.morph("three", "three", 0.4)
                self.assertEqual(desk.wheel, [], "holding still must not scroll")
                desk.morph("three", "three", 0.8, y1=target)
                desk.morph("three", "pointer", 0.15, y0=target)
                desk.morph("pointer", "pointer", 0.3, y0=target)
                self.assertGreater(sum(desk.wheel) * direction, 240)
                self.assertTrue(all(step * direction > 0 for step in desk.wheel))
                self.assertEqual(desk.names(), [])
                self.assertLess(math.dist(desk.cursor, aim), 40)

    def test_scroll_switched_off_does_nothing(self):
        desk = Desk()
        desk.app._gesture_engine.scroll_enabled = False
        desk.morph("three", "three", 1.0, y1=0.3)
        self.assertEqual(desk.wheel, [])

    def test_disabled_left_click_never_presses(self):
        desk = Desk()
        desk.app.config.gestures_enabled["left_click"] = False
        desk.morph("pointer", "pinch", 0.2)
        desk.morph("pinch", "pinch", 0.3)
        self.assertEqual(desk.names(), [])

    def test_losing_the_hand_releases_the_button(self):
        desk = Desk()
        desk.morph("pointer", "pointer", 0.5)
        desk.morph("pointer", "pinch", 0.15)
        desk.morph("pinch", "pinch", 0.2)
        self.assertTrue(desk.app._left_down)
        with patch.object(CursorController, "end_drag") as end_drag:
            desk.app._release_drag()
        end_drag.assert_called_once()
        self.assertFalse(desk.app._left_down)

    def test_direct_mode_reaches_both_edges(self):
        pointer = PointerMotion(1920, 1080, 1.0, 0.2, "direct")
        for i in range(60):
            left = pointer.update(-50, 540, i / 30)
        for i in range(60, 120):
            right = pointer.update(2000, 540, i / 30)
        self.assertEqual((left[0], right[0]), (0, 1919))

    def test_slow_movement_is_finer_than_fast(self):
        def travel(seconds):
            pointer = PointerMotion(1920, 1080, 1.0, 0.2)
            frames = int(seconds * 30)
            pointer.update(500, 500, 0.0)
            for i in range(1, frames + 15):
                position = pointer.update(500 + 300 * min(i / frames, 1), 500, i / 30)
            return position[0] - 960

        self.assertGreater(travel(0.2), 1.8 * travel(3.0))


if __name__ == "__main__":
    unittest.main()
