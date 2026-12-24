"""Deterministic regression scenarios for cursor, click, and drag."""

from __future__ import annotations

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from core.cursor_controller import CursorController
from core.gesture_engine import Gesture, GestureEngine, GestureResult
from core.hand_tracker import HandData
from core.pointer_motion import PointerMotion
from core.window_mover import WindowMoveSession
from gui.app import HandCursorApp


def make_hand(pose: str, x: float = 0.5, y: float = 0.5) -> HandData:
    """Create predictable MediaPipe landmarks for a basic upright hand pose."""
    lm = [(x, y, 0.0)] * 21
    lm[0] = (x, y + 0.35, 0.0)
    lm[1] = (x - 0.08, y + 0.20, 0.0)
    lm[2] = (x - 0.07, y + 0.18, 0.0)
    lm[3] = (x - 0.05, y + 0.16, 0.0)
    lm[4] = (x - 0.03, y + 0.14, 0.0)

    for mcp, pip, dip, tip, dx in (
        (5, 6, 7, 8, -0.06),
        (9, 10, 11, 12, 0.00),
        (13, 14, 15, 16, 0.06),
        (17, 18, 19, 20, 0.12),
    ):
        lm[mcp] = (x + dx, y + 0.15, 0.0)
        extended = {"open": (8, 12, 16, 20), "pointer": (8,), "two": (8, 12), "three": (8, 12, 16), "ok": (12, 16, 20)}
        if tip in extended.get(pose, ()):
            lm[pip] = (x + dx, y - 0.02, 0.0)
            lm[dip] = (x + dx, y - 0.12, 0.0)
            lm[tip] = (x + dx, y - 0.22, 0.0)
        else:
            # Curled: the tip folds back toward the knuckle.
            lm[pip] = (x + dx, y + 0.10, 0.0)
            lm[dip] = (x + dx, y + 0.17, 0.0)
            lm[tip] = (x + dx, y + 0.20, 0.0)

    if pose in ("pinch", "ok"):  # Index bent forward to meet the thumb
        lm[6] = (x - 0.06, y + 0.05, 0.0)
        lm[7] = (x - 0.08, y + 0.00, 0.0)
        lm[8] = (x - 0.10, y + 0.03, 0.0)
    if pose == "open":
        lm[4] = (x - 0.24, y + 0.03, 0.0)
    elif pose in ("pinch", "ok"):
        lm[4] = lm[8]

    return HandData(
        landmarks=lm,
        handedness="Right",
        landmark_pixels=[(320, 240)] * 21,
    )


def make_engine() -> GestureEngine:
    return GestureEngine(screen_width=1920, screen_height=1080, margin=0.15)


class TestGestureScenarios(unittest.TestCase):
    def test_01_index_point_is_pointer(self):
        self.assertEqual(make_engine().update(make_hand("pointer")).gesture, Gesture.POINTER)

    def test_02_pointer_maps_to_left_edge(self):
        res = make_engine().update(make_hand("pointer", x=0.15))
        self.assertEqual(res.gesture, Gesture.POINTER)
        self.assertEqual(res.cursor_x, 0)

    def test_03_pointer_maps_to_right_edge(self):
        res = make_engine().update(make_hand("pointer", x=0.91))
        self.assertEqual(res.gesture, Gesture.POINTER)
        self.assertEqual(res.cursor_x, 1919)

    def test_04_pointer_moves_right_when_hand_moves_right(self):
        engine = make_engine()
        first = engine.update(make_hand("pointer", x=0.40))
        second = engine.update(make_hand("pointer", x=0.60))
        self.assertGreater(second.cursor_x, first.cursor_x)

    def test_05_pointer_moves_down_when_hand_moves_down(self):
        engine = make_engine()
        first = engine.update(make_hand("pointer", y=0.40))
        second = engine.update(make_hand("pointer", y=0.60))
        self.assertGreater(second.cursor_y, first.cursor_y)

    def test_06_closed_fingers_are_not_pointer(self):
        res = make_engine().update(make_hand("fist"))
        self.assertNotEqual(res.gesture, Gesture.POINTER)

    def test_07_closed_fist_starts_drag(self):
        engine = make_engine()
        self.assertEqual(engine.update(make_hand("fist")).gesture, Gesture.NONE)
        self.assertEqual(engine.update(make_hand("fist")).gesture, Gesture.DRAG)

    def test_08_drag_starts_at_last_pointed_target(self):
        engine = make_engine()
        pointer = engine.update(make_hand("pointer", x=0.42, y=0.43))
        engine.update(make_hand("fist", x=0.42, y=0.43))
        drag = engine.update(make_hand("fist", x=0.42, y=0.43))
        self.assertAlmostEqual(drag.cursor_x, pointer.cursor_x, delta=1)
        self.assertAlmostEqual(drag.cursor_y, pointer.cursor_y, delta=1)

    def test_09_fist_motion_moves_drag_right(self):
        engine = make_engine()
        engine.update(make_hand("pointer", x=0.40))
        engine.update(make_hand("fist", x=0.40))
        first = engine.update(make_hand("fist", x=0.40))
        second = engine.update(make_hand("fist", x=0.50))
        self.assertGreater(second.cursor_x, first.cursor_x)

    def test_10_fist_motion_moves_drag_down(self):
        engine = make_engine()
        engine.update(make_hand("pointer", y=0.40))
        engine.update(make_hand("fist", y=0.40))
        first = engine.update(make_hand("fist", y=0.40))
        second = engine.update(make_hand("fist", y=0.50))
        self.assertGreater(second.cursor_y, first.cursor_y)

    def test_11_open_hand_ends_drag_at_destination(self):
        engine = make_engine()
        engine.update(make_hand("pointer", x=0.40))
        engine.update(make_hand("fist", x=0.40))
        engine.update(make_hand("fist", x=0.40))
        moved = engine.update(make_hand("fist", x=0.55))
        engine.update(make_hand("open", x=0.55))
        release = engine.update(make_hand("open", x=0.55))
        self.assertEqual(release.gesture, Gesture.OPEN_HAND)
        self.assertAlmostEqual(release.cursor_x, moved.cursor_x, delta=1)

    def test_12_open_palm_without_drag_is_release_gesture(self):
        engine = make_engine()
        self.assertEqual(engine.update(make_hand("open")).gesture, Gesture.NONE)
        self.assertEqual(engine.update(make_hand("open")).gesture, Gesture.OPEN_HAND)
        minimize = engine.update(make_hand("open", y=0.72))
        self.assertEqual(minimize.gesture, Gesture.MINIMIZE)
        self.assertTrue(minimize.is_triggered)
        self.assertFalse(engine.update(make_hand("open", y=0.75)).is_triggered)

    # ── Clicks ───────────────────────────────────────────────────────────

    @staticmethod
    def play(engine, *poses, start=100.0, fps=30.0):
        """Feed (pose, frames[, x]) steps at a steady frame rate."""
        results, now = [], start
        for pose, frames, *where in poses:
            for _ in range(frames):
                now += 1.0 / fps
                results.append(engine.update(make_hand(pose, *where), now))
        return results

    def test_13_pinch_presses_left_once(self):
        results = self.play(make_engine(), ("pointer", 10), ("pinch", 10))
        pressed = [r for r in results if r.is_triggered]
        self.assertEqual([r.gesture for r in pressed], [Gesture.LEFT_CLICK])
        self.assertTrue(results[-1].left_down)
        self.assertTrue(results[-1].frozen)

    def test_14_pinch_release_lets_go_and_settles(self):
        results = self.play(make_engine(), ("pointer", 10), ("pinch", 4), ("pointer", 12))
        self.assertFalse(results[-1].left_down)
        released = next(i for i, r in enumerate(results) if i > 14 and not r.left_down)
        self.assertTrue(results[released].frozen)
        self.assertFalse(results[-1].frozen)

    def test_15_double_pinch_presses_twice(self):
        results = self.play(
            make_engine(), ("pointer", 10), ("pinch", 3), ("pointer", 3), ("pinch", 3), ("pointer", 5)
        )
        self.assertEqual(sum(r.is_triggered for r in results), 2)

    def test_16_pinch_with_other_fingers_open_also_clicks(self):
        for before, pinch in (("open", "ok"), ("pointer", "ok"), ("open", "pinch")):
            with self.subTest(before=before, pinch=pinch):
                results = self.play(make_engine(), (before, 10), (pinch, 4))
                self.assertEqual(sum(r.is_triggered for r in results), 1)

    def test_17_pinch_and_move_drags(self):
        results = self.play(
            make_engine(), ("pointer", 10), ("pinch", 5), ("pinch", 5, 0.6), ("pinch", 1, 0.65)
        )
        self.assertTrue(results[-1].left_down)
        self.assertFalse(results[-1].frozen)
        self.assertGreater(results[-1].motion_x, results[-2].motion_x)

    def test_18_hand_that_arrives_pinched_does_not_click(self):
        results = self.play(make_engine(), ("pinch", 20))
        self.assertFalse(any(r.left_down for r in results))

    def test_pinch_never_grabs_a_window_and_fist_never_clicks(self):
        pinched = self.play(make_engine(), ("pointer", 10), ("pinch", 10))
        self.assertNotIn(Gesture.DRAG, [r.gesture for r in pinched])
        fist = self.play(make_engine(), ("pointer", 10), ("fist", 10))
        self.assertFalse(any(r.left_down or r.is_triggered for r in fist))
        self.assertEqual(fist[-1].gesture, Gesture.DRAG)

    def test_two_fingers_right_click_once_until_lowered(self):
        results = self.play(
            make_engine(), ("pointer", 10), ("two", 15), ("pointer", 10), ("two", 5)
        )
        fired = [r.gesture for r in results if r.is_triggered]
        self.assertEqual(fired, [Gesture.RIGHT_CLICK] * 2)

    def test_closing_an_open_hand_through_two_fingers_does_not_right_click(self):
        results = self.play(make_engine(), ("open", 10), ("two", 4), ("pointer", 10))
        self.assertFalse(any(r.is_triggered for r in results))

    def test_pinch_distance_ignores_camera_distance(self):
        engine = make_engine()
        results = []
        for i, pose in enumerate(["pointer"] * 10 + ["pinch"] * 4):
            hand = make_hand(pose)
            hand.landmarks = [(0.5 + (x - 0.5) * 0.5, 0.5 + (y - 0.5) * 0.5, z) for x, y, z in hand.landmarks]
            results.append(engine.update(hand, 100.0 + i / 30))
        self.assertTrue(engine.is_pinching)

    def test_tips_apart_in_depth_are_not_a_pinch(self):
        engine = make_engine()
        for i, pose in enumerate(["pointer"] * 10 + ["pinch"] * 6):
            hand = make_hand(pose)
            hand.world = list(hand.landmarks)
            hand.world[4] = (hand.world[4][0], hand.world[4][1], 0.3)
            engine.update(hand, 100.0 + i / 30)
        self.assertFalse(engine.is_pinching)

    def test_tracking_dropout_keeps_drag_held_until_grace_expires(self):
        reset_tracking_state = Mock()
        reset_smoother = Mock()
        app = SimpleNamespace(
            _lost_counter=0,
            _tracking_lost_since=None,
            _tracking_loss_handled=False,
            _last_hand_data=object(),
            _drag_active=True,
            _left_down=False,
            _pointer=SimpleNamespace(reset=reset_smoother),
            _gesture_engine=SimpleNamespace(reset_tracking_state=reset_tracking_state),
        )
        release_drag = Mock()
        app._release_drag = release_drag
        app._handle_tracking_loss = MethodType(HandCursorApp._handle_tracking_loss, app)

        HandCursorApp._handle_tracking_loss(app, now=10.0)
        HandCursorApp._handle_tracking_loss(app, now=10.5)
        release_drag.assert_not_called()
        self.assertEqual(app._lost_counter, 2)

        HandCursorApp._handle_tracking_loss(app, now=11.0)
        release_drag.assert_called_once()
        reset_smoother.assert_called_once()
        reset_tracking_state.assert_called_once()
        self.assertIsNone(app._last_hand_data)

    def test_two_open_hands_trigger_task_view_once_until_rearmed(self):
        app = SimpleNamespace(
            config=SimpleNamespace(
                gestures_enabled={"show_task_view": True},
            ),
            _two_hand_open_frames=0,
            _two_hand_open_fired=False,
        )
        app._is_gesture_enabled = MethodType(HandCursorApp._is_gesture_enabled, app)
        app._update_two_hand_open = MethodType(HandCursorApp._update_two_hand_open, app)
        hands = [make_hand("open", x=0.30), make_hand("open", x=0.70)]

        self.assertFalse(app._update_two_hand_open(hands))
        self.assertFalse(app._update_two_hand_open(hands))
        self.assertFalse(app._update_two_hand_open(hands))
        self.assertTrue(app._update_two_hand_open(hands))
        self.assertFalse(app._update_two_hand_open(hands))
        self.assertFalse(app._update_two_hand_open(hands[:1]))

        self.assertFalse(app._update_two_hand_open(hands))
        self.assertFalse(app._update_two_hand_open(hands))
        self.assertFalse(app._update_two_hand_open(hands))
        self.assertTrue(app._update_two_hand_open(hands))

    def test_open_palm_classification_is_orientation_independent(self):
        hand = make_hand("open")
        self.assertTrue(GestureEngine.is_open_palm(hand))

        wrist_x, wrist_y, _ = hand.landmarks[0]
        rotated = []
        for x, y, z in hand.landmarks:
            dx, dy = x - wrist_x, y - wrist_y
            rotated.append((wrist_x - dy, wrist_y + dx, z))
        rotated_hand = HandData(rotated, hand.handedness, hand.landmark_pixels)
        self.assertTrue(GestureEngine.is_open_palm(rotated_hand))

    def test_19_drag_and_clicks_dispatch_mouse_operations(self):
        def set_virtual_rect(_hwnd, rect_pointer):
            rect = rect_pointer._obj
            rect.left, rect.top = 400, 200
            rect.right, rect.bottom = 900, 600
            return 1

        def set_virtual_class(_hwnd, name_buffer, _length):
            name_buffer.value = "VirtualWindow"
            return len(name_buffer.value)

        with (
            patch.object(CursorController, "get_cursor_position", return_value=(200, 100)),
            patch("core.cursor_controller._user32.WindowFromPoint", return_value=10),
            patch("core.cursor_controller._user32.GetAncestor", return_value=10),
            patch("core.cursor_controller._user32.IsWindowVisible", return_value=True),
            patch("core.cursor_controller._user32.GetClassNameW", side_effect=set_virtual_class),
            patch("core.cursor_controller._user32.GetWindowRect", side_effect=set_virtual_rect),
            patch("core.cursor_controller._user32.SetWindowPos", return_value=1) as set_window_pos,
        ):
            self.assertTrue(CursorController.start_window_move())
            self.assertTrue(CursorController.move_window_by(100, 50))
            CursorController.end_window_move()

        self.assertEqual(set_window_pos.call_args.args[2:4], (500, 250))
        self.assertEqual(set_window_pos.call_args.args[4:6], (0, 0))

        app = SimpleNamespace(
            config=SimpleNamespace(
                gestures_enabled={
                    "pointer": True,
                    "drag": True,
                    "left_click": True,
                    "right_click": True,
                    "show_task_view": True,
                },
                cursor_sensitivity=1.0,
                click_sound=False,
            ),
            _drag_active=False,
            _drag_blocked=False,
            _window_move_active=False,
            _drag_result_anchor=None,
            _drag_cursor_anchor=None,
            _gesture_engine=SimpleNamespace(
                screen_width=1920,
                screen_height=1080,
                reset_drag=lambda: None,
            ),
            _left_down=False,
            _last_press=(float("-inf"), 0, 0),
            _pointer=PointerMotion(1920, 1080),
            _flicker_logger=Mock(),
        )
        app._is_gesture_enabled = MethodType(HandCursorApp._is_gesture_enabled, app)
        for name in ("_press_left_button", "_release_left_button", "_rewind_cursor", "_move_cursor", "_play_click"):
            setattr(app, name, MethodType(getattr(HandCursorApp, name), app))
        app._move_drag_cursor = MethodType(HandCursorApp._move_drag_cursor, app)
        app._release_drag = MethodType(HandCursorApp._release_drag, app)

        with (
            patch.object(CursorController, "get_cursor_position", return_value=(200, 100)),
            patch.object(CursorController, "start_window_move", return_value=True) as start_window_move,
            patch.object(CursorController, "end_window_move") as end_window_move,
            patch.object(CursorController, "move_window_by") as move_window_by,
            patch.object(CursorController, "move_cursor") as move_cursor,
            patch.object(CursorController, "start_drag") as left_press,
            patch.object(CursorController, "end_drag") as left_release,
            patch.object(CursorController, "right_click") as right_click,
            patch.object(CursorController, "minimize_window") as minimize_window,
        ):
            HandCursorApp._execute_gesture_action(
                app, Gesture.DRAG,
                GestureResult(gesture=Gesture.DRAG, cursor_x=500, cursor_y=300),
            )
            HandCursorApp._execute_gesture_action(
                app, Gesture.DRAG,
                GestureResult(gesture=Gesture.DRAG, cursor_x=600, cursor_y=350),
            )
            HandCursorApp._execute_gesture_action(
                app, Gesture.LEFT_CLICK,
                GestureResult(gesture=Gesture.LEFT_CLICK, is_triggered=True, left_down=True),
            )
            HandCursorApp._execute_gesture_action(
                app, Gesture.MINIMIZE,
                GestureResult(gesture=Gesture.MINIMIZE, is_triggered=True),
            )
            left_press.assert_not_called()
            HandCursorApp._execute_gesture_action(
                app, Gesture.NONE,
                GestureResult(gesture=Gesture.NONE),
            )
            HandCursorApp._execute_gesture_action(
                app, Gesture.OPEN_HAND,
                GestureResult(gesture=Gesture.OPEN_HAND, cursor_x=600, cursor_y=350),
            )
            HandCursorApp._execute_gesture_action(
                app, Gesture.LEFT_CLICK,
                GestureResult(gesture=Gesture.LEFT_CLICK, is_triggered=True, left_down=True),
            )
            HandCursorApp._execute_gesture_action(
                app, Gesture.RIGHT_CLICK,
                GestureResult(gesture=Gesture.RIGHT_CLICK, is_triggered=True),
            )
            HandCursorApp._execute_gesture_action(
                app, Gesture.MINIMIZE,
                GestureResult(gesture=Gesture.MINIMIZE, is_triggered=True),
            )

        start_window_move.assert_called_once()
        end_window_move.assert_called_once()
        move_cursor.assert_not_called()
        self.assertEqual(
            [call.args for call in move_window_by.call_args_list],
            [(0, 0), (72, 36), (92, 46)],
        )
        virtual_window = WindowMoveSession(200, 100, 400, 200, 900, 600)
        self.assertEqual(virtual_window.position_for(300, 150), (500, 250))
        left_press.assert_called_once()
        left_release.assert_called_once()
        right_click.assert_called_once()
        minimize_window.assert_called_once()


if __name__ == "__main__":
    unittest.main()
