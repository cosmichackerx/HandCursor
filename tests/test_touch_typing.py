"""Scenarios for two-hand fingertip typing, driven by the virtual world."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from core.hand_tracker import HandData
from core.touch_typing import TouchParams, TouchTracker, frame_to_touch
from core.virtual_keyboard import VirtualKeyboard
from tests.virtual_world.hand_world import SimHand, World, edit_distance, score, type_phrase

FRAME = 1 / 12
PARAMS = TouchParams.load()


def hand_data(side: str, x: float, y: float, flex=(0.0, 0.0, 0.0, 0.0), pinch: float = 0.0) -> HandData:
    sim = SimHand(side, 0.18, (x, y), __import__("random").Random(1))
    sim.tilt = 0.0
    return HandData(
        landmarks=sim.landmarks(x, y, list(flex), pinch),
        handedness="Right",
        landmark_pixels=[(0, 0)] * 21,
    )


class Touch:
    """Drive a touch-mode keyboard one camera frame at a time."""

    def __init__(self) -> None:
        self.keyboard = VirtualKeyboard(mode="touch", touch_params=PARAMS)
        self.now = 1.0
        self.keyboard.open(self.now)
        self.typed = ""
        self.last = None

    def step(self, hands, frames: int = 1):
        for _ in range(frames):
            self.now += FRAME
            first = hands[0] if hands else None
            self.last = self.keyboard.update(first, self.now, hands=list(hands))
            self.typed += "".join(event.text for event in self.last.events)
        return self.last

    def settle(self, hands):
        self.step(hands, 10)


class TestTapDetection(unittest.TestCase):
    def test_bending_one_finger_presses_once(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        touch.step([hand_data("right", 0.6, 0.62, flex=(0.4, 0, 0, 0))], 2)
        touch.step([hand_data("right", 0.6, 0.62)], 5)
        self.assertEqual(len(touch.typed), 1)

    def test_key_pressed_is_where_the_finger_was_before_bending(self):
        touch = Touch()
        rest = hand_data("right", 0.6, 0.62)
        touch.settle([rest])
        hover = touch.keyboard.snapshot().ghost_hands[0].points[8]
        expected = touch.keyboard._key_at_point(*hover)
        touch.step([hand_data("right", 0.6, 0.62, flex=(0.5, 0, 0, 0))])
        self.assertEqual(touch.typed, touch.keyboard.layout[expected[0]][expected[1]].value)

    def test_moving_the_whole_hand_types_nothing(self):
        touch = Touch()
        for i in range(60):
            touch.step([hand_data("right", 0.3 + 0.01 * i, 0.62)])
        self.assertEqual(touch.typed, "")

    def test_slow_curl_is_not_a_tap(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        for i in range(40):
            touch.step([hand_data("right", 0.6, 0.62, flex=(0.012 * i, 0, 0, 0))])
        self.assertEqual(touch.typed, "")

    def test_making_a_fist_is_not_a_tap(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        touch.step([hand_data("right", 0.6, 0.62, flex=(0.7, 0.7, 0.7, 0.7))], 4)
        self.assertEqual(touch.typed, "")

    def test_finger_can_tap_repeatedly(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        for _ in range(3):
            touch.step([hand_data("right", 0.6, 0.62, flex=(0.45, 0, 0, 0))])
            touch.step([hand_data("right", 0.6, 0.62)], 3)
        self.assertEqual(len(touch.typed), 3)

    def test_two_hands_tap_independently(self):
        touch = Touch()
        left, right = hand_data("left", 0.3, 0.62), hand_data("right", 0.7, 0.62)
        touch.settle([left, right])
        touch.step([hand_data("left", 0.3, 0.62, flex=(0.45, 0, 0, 0)), right])
        touch.step([left, right], 3)
        touch.step([left, hand_data("right", 0.7, 0.62, flex=(0.45, 0, 0, 0))])
        touch.step([left, right], 3)
        self.assertEqual(len(touch.typed), 2)
        self.assertNotEqual(touch.typed[0], touch.typed[1])

    def test_swapped_detection_order_is_harmless(self):
        touch = Touch()
        left, right = hand_data("left", 0.3, 0.62), hand_data("right", 0.7, 0.62)
        for i in range(30):
            touch.step([left, right] if i % 2 else [right, left])
        self.assertEqual(touch.typed, "")
        self.assertEqual(len(touch.keyboard.snapshot().ghost_hands), 2)

    def test_pinch_types_one_space(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        touch.step([hand_data("right", 0.6, 0.62, pinch=1.0)], 4)
        touch.step([hand_data("right", 0.6, 0.62)], 4)
        self.assertEqual(touch.typed, " ")

    def test_held_finger_repeats_backspace(self):
        touch = Touch()
        keyboard = touch.keyboard
        rest = hand_data("right", 0.6, 0.62)
        touch.settle([rest])
        target = None
        for x in (0.55 + i * 0.02 for i in range(20)):
            for y in (0.32 + j * 0.02 for j in range(30)):
                probe = hand_data("right", x, y)
                tip = frame_to_touch(*probe.landmarks[8][:2])
                key = keyboard._key_at_point(*tip)
                if key and keyboard.layout[key[0]][key[1]].label == "⌫":
                    target = (x, y)
                    break
            if target:
                break
        self.assertIsNotNone(target)
        touch.settle([hand_data("right", *target)])
        events = []
        for _ in range(16):
            touch.step([hand_data("right", *target, flex=(0.45, 0, 0, 0))])
            events.extend(touch.last.events)
        self.assertGreaterEqual(len(events), 2)

    def test_finger_off_the_keyboard_presses_nothing(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.98)])
        touch.step([hand_data("right", 0.6, 0.98, flex=(0.45, 0, 0, 0))], 2)
        self.assertEqual(touch.typed, "")

    def test_nothing_types_right_after_opening(self):
        touch = Touch()
        touch.step([hand_data("right", 0.6, 0.62, flex=(0.45, 0, 0, 0))])
        self.assertEqual(touch.typed, "")


class TestGhostHands(unittest.TestCase):
    def test_each_visible_hand_gets_a_ghost(self):
        touch = Touch()
        touch.settle([hand_data("left", 0.3, 0.62), hand_data("right", 0.7, 0.62)])
        snapshot = touch.keyboard.snapshot()
        self.assertTrue(snapshot.touch)
        self.assertEqual(len(snapshot.ghost_hands), 2)
        self.assertEqual(len(snapshot.ghost_hands[0].points), 21)
        self.assertLess(snapshot.ghost_hands[0].points[0][0], snapshot.ghost_hands[1].points[0][0])

    def test_pressure_rises_as_a_finger_bends(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        self.assertLess(touch.keyboard.snapshot().ghost_hands[0].pressures[0], 0.5)
        touch.step([hand_data("right", 0.6, 0.62, flex=(0.2, 0, 0, 0))])
        self.assertGreater(touch.keyboard.snapshot().ghost_hands[0].pressures[0], 0.5)

    def test_hovered_keys_are_published(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        self.assertGreaterEqual(len(touch.keyboard.snapshot().hover_keys), 2)

    def test_ghosts_clear_when_closed(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        touch.keyboard.hide(touch.now)
        self.assertEqual(touch.keyboard.snapshot().ghost_hands, ())


class TestClosing(unittest.TestCase):
    def test_lost_hands_close_the_keyboard(self):
        touch = Touch()
        touch.settle([hand_data("right", 0.6, 0.62)])
        touch.step([], 40)
        self.assertFalse(touch.keyboard.visible)

    def test_closing_keeps_the_hand_away_from_gestures_briefly(self):
        touch = Touch()
        rest = hand_data("right", 0.6, 0.62)
        touch.settle([rest])
        touch.keyboard.hide(touch.now)
        self.assertTrue(touch.step([rest]).capturing)
        self.assertFalse(touch.step([rest], 8).capturing)


class TestVirtualWorld(unittest.TestCase):
    """Learned settings must keep working on phrases they were not trained on."""

    def test_two_hands_at_webcam_speed_type_accurately(self):
        accuracy, _ = score(("sphinx of black quartz",), (World(fps=12), World(fps=15)), PARAMS, seed=77)
        self.assertGreaterEqual(accuracy, 0.8)

    def test_one_hand_also_types(self):
        accuracy, _ = score(("simple words work",), (World(fps=15, two_hands=False),), PARAMS, seed=78)
        self.assertGreaterEqual(accuracy, 0.75)

    def test_idle_hands_do_not_type(self):
        outcome = type_phrase("", World(fps=15), PARAMS, seed=5)
        self.assertEqual(outcome.typed, "")

    def test_learned_settings_beat_a_blind_guess(self):
        worlds = (World(fps=12),)
        learned, _ = score(("over the hills",), worlds, PARAMS, seed=3)
        blind, _ = score(("over the hills",), worlds, replace(PARAMS, tap_drop=0.3), seed=3)
        self.assertGreater(learned, blind)

    def test_edit_distance(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)


class TestLearnedSettings(unittest.TestCase):
    def test_shipped_tuning_file_is_loaded(self):
        self.assertTrue(Path("assets/touch_tuning.json").exists())
        self.assertNotEqual(PARAMS, TouchParams())

    def test_missing_file_falls_back_to_defaults(self):
        self.assertEqual(TouchParams.load(Path("does-not-exist.json")), TouchParams())

    def test_corrupt_file_falls_back_to_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            self.assertEqual(TouchParams.load(path), TouchParams())

    def test_unknown_settings_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.json"
            path.write_text(json.dumps({"params": {"tap_drop": 0.2, "retired": 1}}), encoding="utf-8")
            self.assertEqual(TouchParams.load(path).tap_drop, 0.2)

    def test_tracker_resets_cleanly(self):
        tracker = TouchTracker(PARAMS)
        tracker.update([hand_data("right", 0.6, 0.62)], 1.0, lambda u, v: None)
        tracker.reset()
        frame = tracker.update([], 1.1, lambda u, v: None)
        self.assertEqual(frame.ghosts, ())


if __name__ == "__main__":
    unittest.main()
