"""Scenarios for modifier keys and for keeping the keyboard off the text."""

from __future__ import annotations

import random
import time
import unittest
from unittest.mock import patch

from core import focus_locator
from core.cursor_controller import CursorController
from core.focus_locator import FocusWatcher, choose_keyboard_y
from core.hand_tracker import HandData
from core.touch_typing import TOUCH_BOTTOM, TOUCH_LEFT, TOUCH_RIGHT, TOUCH_TOP, TouchParams
from core.virtual_keyboard import (
    KEYBOARD_UNITS,
    LETTER_LAYER,
    ROW_COUNT,
    VK_LEFT,
    KeyEvent,
    VirtualKeyboard,
    key_spans,
)
from tests.test_virtual_keyboard import opened_driver
from tests.virtual_world.hand_world import SimHand

FRAME = 1 / 12
BOTTOM, TOP, HEIGHT = 570, 18, 450


def tip_target(label: str) -> tuple[float, float]:
    """Return the camera position of the centre of a key."""
    for row_index, row in enumerate(LETTER_LAYER):
        for key, (start, end) in zip(row, key_spans(row)):
            if key.label == label:
                return (
                    TOUCH_LEFT + (start + end) / 2 / KEYBOARD_UNITS * (TOUCH_RIGHT - TOUCH_LEFT),
                    TOUCH_TOP + (row_index + 0.5) / ROW_COUNT * (TOUCH_BOTTOM - TOUCH_TOP),
                )
    raise ValueError(label)


class TouchHand:
    """A hand with its index fingertip resting on a named key."""

    def __init__(self, side: str, label: str) -> None:
        self.sim = SimHand(side, 0.18, (0.5, 0.6), random.Random(1))
        self.sim.tilt = 0.0
        tip_x, tip_y = self.sim.rest_tip_offset(0)
        target_x, target_y = tip_target(label)
        self.wrist = (target_x - tip_x, target_y - tip_y)

    def data(self, bend: float = 0.0) -> HandData:
        points = self.sim.landmarks(*self.wrist, [bend, 0.0, 0.0, 0.0], 0.0)
        return HandData(landmarks=points, handedness="Right", landmark_pixels=[(0, 0)] * 21)


class Fingers:
    def __init__(self) -> None:
        self.keyboard = VirtualKeyboard(mode="touch", touch_params=TouchParams.load())
        self.now = 1.0
        self.keyboard.open(self.now)
        self.events: list[KeyEvent] = []

    def step(self, hands, frames: int = 1) -> None:
        for _ in range(frames):
            self.now += FRAME
            first = hands[0] if hands else None
            update = self.keyboard.update(first, self.now, hands=list(hands))
            self.events.extend(update.events)


class TestHeldModifiers(unittest.TestCase):
    def setUp(self):
        self.fingers = Fingers()
        self.left = TouchHand("left", "Ctrl")
        self.right = TouchHand("right", "k")
        self.fingers.step([self.left.data(), self.right.data()], 10)

    def press_right(self):
        self.fingers.step([self.held(), self.right.data(0.45)])
        self.fingers.step([self.held(), self.right.data()], 4)

    def held(self):
        return self.left.data(self.left_bend)

    def hold_ctrl(self):
        self.left_bend = 0.45
        self.fingers.step([self.held(), self.right.data()], 2)

    def test_key_pressed_while_holding_ctrl_is_a_shortcut(self):
        self.hold_ctrl()
        self.press_right()
        self.assertEqual(self.fingers.events, [KeyEvent(text="k", mods=("ctrl",))])

    def test_ctrl_stays_held_across_several_keys(self):
        self.hold_ctrl()
        self.press_right()
        self.press_right()
        self.assertEqual(self.fingers.events, [KeyEvent(text="k", mods=("ctrl",))] * 2)

    def test_lifting_the_finger_ends_the_hold(self):
        self.hold_ctrl()
        self.press_right()
        self.left_bend = 0.0
        self.fingers.step([self.held(), self.right.data()], 4)
        self.press_right()
        self.assertEqual(self.fingers.events[-1], KeyEvent(text="k"))

    def test_hold_survives_three_seconds_still(self):
        self.hold_ctrl()
        self.fingers.step([self.held(), self.right.data()], 36)
        self.press_right()
        self.assertEqual(self.fingers.events, [KeyEvent(text="k", mods=("ctrl",))])

    def test_losing_the_holding_hand_releases_ctrl(self):
        self.hold_ctrl()
        self.press_right()
        self.fingers.step([self.right.data()], 8)
        self.assertNotIn("ctrl", dict(self.fingers.keyboard.snapshot().modifiers))

    def test_active_modifier_is_published_for_display(self):
        self.hold_ctrl()
        self.press_right()
        self.assertEqual(dict(self.fingers.keyboard.snapshot().modifiers).get("ctrl"), "held")


class TestTappedModifiers(unittest.TestCase):
    def test_tap_then_letter_sends_shortcut_once(self):
        driver = opened_driver()
        driver.tap(4, "Ctrl")
        driver.tap(3, "c")
        driver.tap(3, "c")
        self.assertEqual(driver.events, [KeyEvent(text="c", mods=("ctrl",)), KeyEvent(text="c")])

    def test_two_modifiers_combine(self):
        driver = opened_driver()
        driver.tap(4, "Ctrl")
        driver.tap(3, "Shift")
        driver.tap(1, "t")
        self.assertEqual(driver.events, [KeyEvent(text="t", mods=("ctrl", "shift"))])

    def test_shift_arrow_extends_selection(self):
        driver = opened_driver()
        driver.tap(3, "Shift")
        driver.tap(4, "←")
        self.assertEqual(driver.events, [KeyEvent(vk=VK_LEFT, mods=("shift",))])

    def test_alt_tap_then_tab(self):
        driver = opened_driver()
        driver.tap(4, "Alt")
        driver.tap(1, "Tab")
        self.assertEqual(driver.events[0].mods, ("alt",))

    def test_slow_second_tap_turns_modifier_off(self):
        driver = opened_driver()
        driver.tap(4, "Ctrl")
        driver.now += 2.0
        driver.tap(4, "Ctrl")
        driver.tap(3, "c")
        self.assertEqual(driver.events, [KeyEvent(text="c")])

    def test_quick_double_tap_locks_until_tapped_again(self):
        keyboard = VirtualKeyboard()
        keyboard._tap_modifier("ctrl", 1.0)
        keyboard._tap_modifier("ctrl", 1.3)
        self.assertEqual(keyboard._modifiers["ctrl"], "locked")
        keyboard._use_modifiers()
        self.assertEqual(keyboard._modifiers["ctrl"], "locked")
        keyboard._tap_modifier("ctrl", 5.0)
        self.assertNotIn("ctrl", keyboard._modifiers)

    def test_closing_clears_every_modifier(self):
        keyboard = VirtualKeyboard()
        keyboard.open(1.0)
        keyboard._tap_modifier("ctrl", 1.0)
        keyboard._tap_modifier("ctrl", 1.1)
        keyboard.hide(2.0)
        self.assertEqual(keyboard.snapshot().modifiers, ())

    def test_plain_shift_still_types_capitals(self):
        driver = opened_driver()
        driver.tap(3, "Shift")
        driver.tap(2, "a")
        self.assertEqual(driver.events, [KeyEvent(text="A")])


class TestShortcutSending(unittest.TestCase):
    def sent(self, *args, **kwargs):
        captured = []
        with patch.object(
            CursorController,
            "_send_key_inputs",
            side_effect=lambda inputs: captured.extend(inputs) or True,
        ):
            result = CursorController.press_shortcut(*args, **kwargs)
        self.assertTrue(result)
        return [(event.union.ki.wVk, bool(event.union.ki.dwFlags & 2)) for event in captured]

    def test_order_is_modifier_key_key_modifier(self):
        self.assertEqual(
            self.sent(("ctrl",), text="c"),
            [(0x11, False), (0x43, False), (0x43, True), (0x11, True)],
        )

    def test_modifiers_release_in_reverse_order(self):
        keys = self.sent(("ctrl", "shift"), text="t")
        self.assertEqual(keys[-2:], [(0x10, True), (0x11, True)])

    def test_every_key_down_has_a_key_up(self):
        keys = self.sent(("ctrl", "alt", "shift"), vk_code=VK_LEFT)
        self.assertEqual(sorted(k for k, up in keys if up), sorted(k for k, up in keys if not up))

    def test_missing_key_sends_nothing(self):
        self.assertFalse(CursorController.press_shortcut(("ctrl",)))


class TestPlacement(unittest.TestCase):
    def choose(self, top, bottom, current=BOTTOM):
        return choose_keyboard_y((600, top, 640, bottom), HEIGHT, (BOTTOM, TOP), current)

    def test_text_at_the_bottom_moves_keyboard_to_top(self):
        self.assertEqual(self.choose(950, 975), TOP)

    def test_text_at_the_top_keeps_keyboard_at_bottom(self):
        self.assertEqual(self.choose(30, 50), BOTTOM)

    def test_stays_put_when_current_position_is_clear(self):
        self.assertEqual(self.choose(950, 975, current=TOP), TOP)

    def test_returns_to_bottom_when_text_moves_to_the_top(self):
        self.assertEqual(self.choose(30, 50, current=TOP), BOTTOM)

    def test_unknown_text_position_does_not_move_it(self):
        self.assertEqual(choose_keyboard_y(None, HEIGHT, (BOTTOM, TOP), TOP), TOP)

    def test_text_near_the_edge_of_a_slot_counts_as_covered(self):
        self.assertEqual(self.choose(540, 560), TOP)

    def test_text_in_the_middle_uses_the_slot_furthest_away(self):
        self.assertEqual(self.choose(505, 530), BOTTOM)
        self.assertEqual(self.choose(480, 500, current=TOP), BOTTOM)


class TestFocusWatcher(unittest.TestCase):
    def wait_for(self, condition):
        deadline = time.time() + 2.0
        while time.time() < deadline and not condition():
            time.sleep(0.01)

    def test_reports_position_only_while_active(self):
        with patch.object(focus_locator, "locate_text_position", return_value=(1, 2, 3, 4)):
            watcher = FocusWatcher()
            watcher.start()
            try:
                time.sleep(0.15)
                self.assertIsNone(watcher.rect)
                watcher.active = True
                self.wait_for(lambda: watcher.rect is not None)
                self.assertEqual(watcher.rect, (1, 2, 3, 4))
                watcher.active = False
                self.wait_for(lambda: watcher.rect is None)
                self.assertIsNone(watcher.rect)
            finally:
                watcher.stop()

    def test_failed_lookup_does_not_kill_the_watcher(self):
        with patch.object(focus_locator, "locate_text_position", side_effect=OSError("gone")):
            watcher = FocusWatcher()
            watcher.active = True
            watcher.start()
            try:
                time.sleep(0.15)
                self.assertTrue(watcher._thread.is_alive())
                self.assertIsNone(watcher.rect)
            finally:
                watcher.stop()


if __name__ == "__main__":
    unittest.main()
