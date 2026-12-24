"""Deterministic scenarios for the hand-driven virtual keyboard."""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

from core.cursor_controller import CursorController
from core.gesture_engine import GestureEngine
from core.hand_tracker import HandData
from core.virtual_keyboard import (
    KEYBOARD_UNITS,
    LAYERS,
    PAD_BOTTOM,
    PAD_LEFT,
    PAD_RIGHT,
    PAD_TOP,
    ROW_COUNT,
    VK_BACK,
    VK_RETURN,
    KeyEvent,
    KeyboardSnapshot,
    RaiseDetector,
    VirtualKeyboard,
    key_spans,
    palm_center,
)
from gui.app import HandCursorApp

FRAME = 1 / 30


def make_hand(pose: str, palm_x: float, palm_y: float) -> HandData:
    """Build an upright hand whose palm centre sits at the given position."""
    x, y = palm_x, palm_y - 0.09
    lm = [(x, y, 0.0)] * 21
    lm[0] = (x, y + 0.20, 0.0)
    lm[1] = (x - 0.05, y + 0.14, 0.0)
    lm[2] = (x - 0.09, y + 0.09, 0.0)
    lm[3] = (x - 0.13, y + 0.05, 0.0)
    lm[4] = (x - 0.16, y + 0.01, 0.0)
    for mcp, pip, dip, tip, dx in (
        (5, 6, 7, 8, -0.05),
        (9, 10, 11, 12, 0.00),
        (13, 14, 15, 16, 0.05),
        (17, 18, 19, 20, 0.10),
    ):
        lm[mcp] = (x + dx, y + 0.06, 0.0)
        if pose == "fist" or (pose == "pointer" and tip != 8):
            lm[pip] = (x + dx, y + 0.10, 0.0)
            lm[dip] = (x + dx, y + 0.13, 0.0)
            lm[tip] = (x + dx, y + 0.15, 0.0)
        else:
            lm[pip] = (x + dx, y - 0.02, 0.0)
            lm[dip] = (x + dx, y - 0.08, 0.0)
            lm[tip] = (x + dx, y - 0.14, 0.0)
    if pose == "pinch":
        lm[4] = lm[8]
    if pose == "fist":
        lm[4] = (x - 0.04, y + 0.09, 0.0)
    return HandData(landmarks=lm, handedness="Right", landmark_pixels=[(0, 0)] * 21)


def key_position(row: int, label: str, layer: int = 0) -> tuple[float, float]:
    """Return the palm position that lands in the middle of a key."""
    keys = LAYERS[layer][row]
    index = next(i for i, key in enumerate(keys) if key.label == label)
    start, end = key_spans(keys)[index]
    u = (start + end) / 2
    x = PAD_LEFT + u / KEYBOARD_UNITS * (PAD_RIGHT - PAD_LEFT)
    y = PAD_TOP + (row + 0.5) / ROW_COUNT * (PAD_BOTTOM - PAD_TOP)
    return x, y


class Driver:
    """Feed a keyboard frame by frame on a simulated clock."""

    def __init__(self, keyboard: VirtualKeyboard | None = None) -> None:
        self.keyboard = keyboard or VirtualKeyboard()
        self.now = 10.0
        self.events: list[KeyEvent] = []
        self.opened = 0
        self.closed = 0
        self.last = None

    def step(self, hand: HandData | None, frames: int = 1):
        for _ in range(frames):
            self.now += FRAME
            self.last = self.keyboard.update(hand, self.now)
            self.events.extend(self.last.events)
            self.opened += self.last.opened
            self.closed += self.last.closed
        return self.last

    def rise(self, x=0.5, start=0.82, end=0.45, frames=12, pose="open"):
        for i in range(frames + 1):
            self.step(make_hand(pose, x, start + (end - start) * i / frames))

    def go_to(self, row: int, label: str, layer: int = 0, frames: int = 15):
        x, y = key_position(row, label, layer)
        self.step(make_hand("open", x, y), frames)

    def tap(self, row: int, label: str, layer: int = 0):
        x, y = key_position(row, label, layer)
        self.go_to(row, label, layer)
        self.step(make_hand("pinch", x, y), 3)
        self.step(make_hand("open", x, y), 3)

    def text(self) -> str:
        return "".join(event.text for event in self.events)


def opened_driver() -> Driver:
    driver = Driver()
    driver.rise()
    assert driver.keyboard.visible
    return driver


class TestRaiseGesture(unittest.TestCase):
    def test_open_hand_rising_opens_keyboard(self):
        driver = Driver()
        driver.rise()
        self.assertEqual(driver.opened, 1)
        self.assertTrue(driver.keyboard.visible)

    def test_hand_held_still_does_not_open(self):
        driver = Driver()
        driver.step(make_hand("open", 0.5, 0.7), 60)
        self.assertFalse(driver.keyboard.visible)

    def test_rise_starting_high_in_frame_does_not_open(self):
        driver = Driver()
        driver.rise(start=0.45, end=0.2)
        self.assertFalse(driver.keyboard.visible)

    def test_small_rise_does_not_open(self):
        driver = Driver()
        driver.rise(start=0.8, end=0.68)
        self.assertFalse(driver.keyboard.visible)

    def test_very_slow_rise_does_not_open(self):
        driver = Driver()
        driver.rise(start=0.8, end=0.5, frames=120)
        self.assertFalse(driver.keyboard.visible)

    def test_sideways_sweep_does_not_open(self):
        detector = RaiseDetector()
        fired = False
        for i in range(16):
            t = i * FRAME
            fired |= detector.update(t, 0.2 + 0.05 * i, 0.8 - 0.02 * i, True)
        self.assertFalse(fired)

    def test_fist_rise_does_not_open(self):
        driver = Driver()
        driver.rise(pose="fist")
        self.assertFalse(driver.keyboard.visible)

    def test_pointer_moved_up_then_opened_does_not_open(self):
        driver = Driver()
        driver.rise(pose="pointer")
        driver.step(make_hand("open", 0.5, 0.45), 2)
        self.assertFalse(driver.keyboard.visible)

    def test_suppressed_rise_does_not_open(self):
        driver = Driver()
        driver.keyboard.suppress_raise(driver.now, 2.0)
        driver.rise()
        self.assertFalse(driver.keyboard.visible)

    def test_tracking_gap_breaks_the_rise(self):
        driver = Driver()
        driver.step(make_hand("open", 0.5, 0.82), 3)
        driver.step(None, 15)
        driver.step(make_hand("open", 0.5, 0.45), 3)
        self.assertFalse(driver.keyboard.visible)

    def test_is_rising_reports_climb_then_settles(self):
        driver = Driver()
        for i in range(5):
            driver.step(make_hand("open", 0.5, 0.82 - i * 0.02))
        self.assertTrue(driver.keyboard.is_rising)
        driver.keyboard.raise_detector.reset()
        driver.step(make_hand("open", 0.5, 0.6), 12)
        self.assertFalse(driver.keyboard.is_rising)


class TestNavigation(unittest.TestCase):
    def test_moving_right_moves_to_later_column(self):
        driver = opened_driver()
        driver.go_to(2, "f")
        first = driver.keyboard.index
        driver.go_to(2, "k")
        self.assertGreater(driver.keyboard.index, first)
        self.assertEqual(driver.keyboard.selected_key.label, "k")

    def test_moving_left_moves_to_earlier_column(self):
        driver = opened_driver()
        driver.go_to(2, "k")
        driver.go_to(2, "a")
        self.assertEqual(driver.keyboard.selected_key.label, "a")

    def test_moving_up_and_down_changes_row(self):
        driver = opened_driver()
        driver.go_to(1, "t")
        self.assertEqual(driver.keyboard.row, 1)
        driver.go_to(3, "v")
        self.assertEqual(driver.keyboard.row, 3)

    def test_every_key_on_every_layer_is_reachable(self):
        driver = opened_driver()
        for layer, rows in enumerate(LAYERS):
            driver.keyboard.symbols = bool(layer)
            for row, keys in enumerate(rows):
                for key in keys:
                    driver.go_to(row, key.label, layer)
                    self.assertEqual(driver.keyboard.selected_key.label, key.label)

    def test_hand_beyond_the_pad_clamps_to_edges(self):
        driver = opened_driver()
        driver.step(make_hand("open", 0.02, 0.05), 20)
        self.assertEqual((driver.keyboard.row, driver.keyboard.index), (0, 0))
        driver.step(make_hand("open", 0.98, 0.98), 20)
        self.assertEqual(driver.keyboard.row, ROW_COUNT - 1)
        self.assertEqual(driver.keyboard.index, len(LAYERS[0][-1]) - 1)

    def test_jitter_on_a_key_edge_does_not_flicker(self):
        driver = opened_driver()
        x, y = key_position(2, "f")
        x += (PAD_RIGHT - PAD_LEFT) / KEYBOARD_UNITS / 2  # f/g boundary
        driver.step(make_hand("open", x, y), 20)
        chosen = driver.keyboard.index
        for i in range(60):
            offset = 0.003 if i % 2 else -0.003
            driver.step(make_hand("open", x + offset, y))
            self.assertEqual(driver.keyboard.index, chosen)

    def test_navigation_types_nothing(self):
        driver = opened_driver()
        driver.go_to(1, "t")
        driver.go_to(3, "v")
        self.assertEqual(driver.events, [])


class TestKeyPress(unittest.TestCase):
    def test_pinch_types_the_selected_key_once(self):
        driver = opened_driver()
        driver.tap(2, "g")
        self.assertEqual(driver.text(), "g")

    def test_typing_a_word(self):
        driver = opened_driver()
        for row, label in ((2, "h"), (1, "e"), (2, "l"), (2, "l"), (1, "o")):
            driver.tap(row, label)
        self.assertEqual(driver.text(), "hello")

    def test_palm_slip_during_pinch_keeps_original_key(self):
        driver = opened_driver()
        x, y = key_position(2, "g")
        driver.go_to(2, "g")
        slip = (PAD_RIGHT - PAD_LEFT) / KEYBOARD_UNITS * 1.5
        driver.step(make_hand("open", x + slip, y), 1)
        driver.step(make_hand("pinch", x + slip, y), 4)
        self.assertEqual(driver.text(), "g")

    def test_selection_is_frozen_while_pinching(self):
        driver = opened_driver()
        x, y = key_position(2, "g")
        driver.tap(2, "g")
        driver.step(make_hand("pinch", x, y), 3)
        selected = driver.keyboard.index
        driver.step(make_hand("pinch", x + 0.2, y), 10)
        self.assertEqual(driver.keyboard.index, selected)

    def test_held_pinch_repeats_backspace(self):
        driver = opened_driver()
        driver.go_to(0, "⌫")
        x, y = key_position(0, "⌫")
        driver.step(make_hand("pinch", x, y), 45)
        self.assertGreaterEqual(len(driver.events), 3)
        self.assertTrue(all(event.vk == VK_BACK for event in driver.events))

    def test_held_pinch_does_not_repeat_letters(self):
        driver = opened_driver()
        driver.go_to(2, "g")
        x, y = key_position(2, "g")
        driver.step(make_hand("pinch", x, y), 60)
        self.assertEqual(driver.text(), "g")

    def test_enter_sends_virtual_key(self):
        driver = opened_driver()
        driver.tap(2, "Enter")
        self.assertEqual(driver.events, [KeyEvent(vk=VK_RETURN)])

    def test_shift_applies_to_one_letter(self):
        driver = opened_driver()
        driver.tap(3, "Shift")
        driver.tap(2, "a")
        driver.tap(2, "a")
        self.assertEqual(driver.text(), "Aa")

    def test_shift_gives_digit_symbols(self):
        driver = opened_driver()
        driver.tap(3, "Shift")
        driver.tap(0, "1")
        self.assertEqual(driver.text(), "!")

    def test_caps_stays_on_until_toggled(self):
        driver = opened_driver()
        driver.tap(2, "Caps")
        driver.tap(2, "a")
        driver.tap(2, "a")
        driver.tap(2, "Caps")
        driver.tap(2, "a")
        self.assertEqual(driver.text(), "AAa")

    def test_symbol_layer_types_symbols_and_returns(self):
        driver = opened_driver()
        driver.tap(4, "?123")
        driver.tap(1, "@", layer=1)
        driver.tap(4, "?123", layer=1)
        driver.tap(1, "q")
        self.assertEqual(driver.text(), "@q")

    def test_rising_with_pinch_does_not_press_until_reopened(self):
        driver = Driver()
        driver.rise()
        keyboard = driver.keyboard
        keyboard._pinch_armed = False
        x, y = key_position(2, "g")
        driver.step(make_hand("pinch", x, y), 10)
        self.assertEqual(driver.events, [])
        driver.step(make_hand("open", x, y), 3)
        driver.step(make_hand("pinch", x, y), 3)
        self.assertEqual(driver.text(), "g")


class TestRealWorldHands(unittest.TestCase):
    """Cases that clean poses miss but a real camera produces constantly."""

    def test_curling_hand_does_not_press(self):
        # Fingers curled with the thumb resting on the index is a loose fist,
        # which is what a hand looks like while being lowered or relaxed.
        driver = opened_driver()
        driver.go_to(2, "g")
        x, y = key_position(2, "g")
        hand = make_hand("fist", x, y)
        hand.landmarks[4] = hand.landmarks[8]
        driver.step(hand, 10)
        self.assertEqual(driver.events, [])

    def test_pinch_with_loosely_curled_fingers_still_presses(self):
        driver = opened_driver()
        driver.go_to(2, "g")
        x, y = key_position(2, "g")
        hand = make_hand("pinch", x, y)
        middle = list(hand.landmarks)
        for tip, pip in ((16, 14), (20, 18)):
            middle[tip] = (middle[pip][0], middle[pip][1] + 0.05, 0.0)
        driver.step(replace(hand, landmarks=middle), 3)
        self.assertEqual(driver.text(), "g")

    def test_tracker_swapping_hands_is_not_a_rise(self):
        # Two open hands, one held low and one high, directly above each other.
        driver = Driver()
        driver.step(make_hand("open", 0.5, 0.82), 10)
        driver.step(make_hand("open", 0.5, 0.40), 5)
        self.assertFalse(driver.keyboard.visible)

    def test_fast_real_rise_still_opens(self):
        driver = Driver()
        driver.rise(start=0.84, end=0.5, frames=5)
        self.assertTrue(driver.keyboard.visible)

    def test_hand_leaving_through_the_bottom_closes_quickly(self):
        driver = opened_driver()
        driver.step(make_hand("open", 0.5, 0.78), 10)
        driver.step(None, 40)
        self.assertFalse(driver.keyboard.visible)

    def test_dropout_at_the_bottom_row_survives(self):
        driver = opened_driver()
        driver.go_to(4, "Space")
        driver.step(None, 15)
        driver.step(make_hand("open", 0.5, 0.76), 3)
        self.assertTrue(driver.keyboard.visible)


def reshape(hand: HandData, scale: float = 1.0, degrees: float = 0.0) -> HandData:
    """Resize and tilt a hand around its palm, like distance or a turned wrist."""
    cx, cy = palm_center(hand)
    cos_a, sin_a = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    points = []
    for x, y, z in hand.landmarks:
        dx, dy = (x - cx) * scale, (y - cy) * scale
        points.append((cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a, z))
    return replace(hand, landmarks=points)


class TestHandVariety(unittest.TestCase):
    """Press and raise must work at any distance and with a tilted wrist."""

    VARIANTS = ((0.6, 0.0), (1.3, 0.0), (1.0, 20.0), (1.0, -20.0), (0.6, 20.0))

    def test_raise_opens_for_every_hand_shape(self):
        for scale, degrees in self.VARIANTS:
            with self.subTest(scale=scale, degrees=degrees):
                driver = Driver()
                for i in range(13):
                    driver.step(reshape(make_hand("open", 0.5, 0.82 - 0.03 * i), scale, degrees))
                self.assertTrue(driver.keyboard.visible)

    def test_pinch_presses_once_for_every_hand_shape(self):
        for scale, degrees in self.VARIANTS:
            with self.subTest(scale=scale, degrees=degrees):
                driver = opened_driver()
                x, y = key_position(2, "g")
                driver.step(reshape(make_hand("open", x, y), scale, degrees), 15)
                driver.step(reshape(make_hand("pinch", x, y), scale, degrees), 4)
                driver.step(reshape(make_hand("open", x, y), scale, degrees), 4)
                self.assertEqual(driver.text(), "g")

    def test_open_hand_never_presses_for_any_hand_shape(self):
        for scale, degrees in self.VARIANTS:
            with self.subTest(scale=scale, degrees=degrees):
                driver = opened_driver()
                driver.step(reshape(make_hand("open", 0.5, 0.6), scale, degrees), 40)
                self.assertEqual(driver.events, [])


class TestTimingEdges(unittest.TestCase):
    def test_slow_webcam_registers_a_quick_tap_once(self):
        driver = opened_driver()
        x, y = key_position(2, "g")
        driver.go_to(2, "g")
        for pose in ("open", "pinch", "open", "open"):
            driver.now += 0.1  # 10 FPS
            update = driver.keyboard.update(make_hand(pose, x, y), driver.now)
            driver.events.extend(update.events)
        self.assertEqual(driver.text(), "g")

    def test_single_noisy_frame_at_full_speed_does_not_press(self):
        driver = opened_driver()
        driver.go_to(2, "g")
        x, y = key_position(2, "g")
        driver.step(make_hand("pinch", x, y), 1)
        driver.step(make_hand("open", x, y), 5)
        self.assertEqual(driver.events, [])

    def test_dropout_mid_pinch_does_not_double_press(self):
        driver = opened_driver()
        driver.go_to(2, "g")
        x, y = key_position(2, "g")
        driver.step(make_hand("pinch", x, y), 3)
        driver.step(None, 2)
        driver.step(make_hand("pinch", x, y), 3)
        driver.step(make_hand("open", x, y), 3)
        self.assertEqual(driver.text(), "g")

    def test_closing_during_a_pinch_then_losing_the_hand_releases_capture(self):
        driver = opened_driver()
        driver.go_to(2, "g")
        x, y = key_position(2, "g")
        driver.step(make_hand("pinch", x, y), 3)
        driver.keyboard.hide(driver.now)  # Pause or stop while pinching
        update = driver.step(None, 15)
        self.assertFalse(update.capturing)


class TestClosing(unittest.TestCase):
    def test_close_key_closes(self):
        driver = opened_driver()
        driver.tap(4, "✕")
        self.assertFalse(driver.keyboard.visible)
        self.assertEqual(driver.closed, 1)

    def test_lowering_hand_out_of_view_closes_after_delay(self):
        driver = opened_driver()
        driver.step(None, 30)
        self.assertTrue(driver.keyboard.visible)
        driver.step(None, 50)
        self.assertFalse(driver.keyboard.visible)

    def test_brief_tracking_dropout_keeps_keyboard_open(self):
        driver = opened_driver()
        for _ in range(5):
            driver.step(None, 20)
            driver.step(make_hand("open", 0.5, 0.5), 3)
        self.assertTrue(driver.keyboard.visible)

    def test_pinch_held_past_close_stays_captured_until_released(self):
        driver = opened_driver()
        driver.go_to(4, "✕")
        x, y = key_position(4, "✕")
        update = driver.step(make_hand("pinch", x, y), 3)
        self.assertFalse(driver.keyboard.visible)
        self.assertTrue(update.capturing)
        update = driver.step(make_hand("pinch", x, y), 20)
        self.assertTrue(update.capturing)
        update = driver.step(make_hand("open", x, y), 3)
        self.assertFalse(update.capturing)

    def test_cannot_reopen_immediately_after_closing(self):
        driver = opened_driver()
        driver.step(None, 80)
        driver.rise(frames=6)
        self.assertFalse(driver.keyboard.visible)
        driver.step(None, 30)
        driver.rise()
        self.assertTrue(driver.keyboard.visible)

    def test_disabling_gesture_closes_keyboard(self):
        driver = opened_driver()
        driver.now += FRAME
        update = driver.keyboard.update(make_hand("open", 0.5, 0.5), driver.now, enabled=False)
        self.assertFalse(driver.keyboard.visible)
        self.assertTrue(update.closed)
        self.assertFalse(update.capturing)

    def test_shift_and_symbols_reset_on_close_but_caps_persists(self):
        driver = opened_driver()
        driver.tap(2, "Caps")
        driver.tap(3, "Shift")
        driver.tap(4, "?123")
        driver.keyboard.hide(driver.now)
        self.assertFalse(driver.keyboard.shift)
        self.assertFalse(driver.keyboard.symbols)
        self.assertTrue(driver.keyboard.caps)


class TestLayout(unittest.TestCase):
    def test_all_rows_fill_the_keyboard_width(self):
        for layer in LAYERS:
            for row in layer:
                self.assertAlmostEqual(sum(key.width for key in row), KEYBOARD_UNITS)

    def test_layers_share_key_geometry(self):
        for letters, symbols in zip(*LAYERS):
            self.assertEqual(
                [key.width for key in letters], [key.width for key in symbols]
            )

    def test_every_printable_ascii_character_can_be_typed(self):
        typed = set()
        for layer in LAYERS:
            for row in layer:
                typed.update(key.value for key in row if key.kind == "char")
        letters = "abcdefghijklmnopqrstuvwxyz"
        missing = set(map(chr, range(32, 127))) - typed - set(letters.upper())
        self.assertEqual(missing, set())

    def test_snapshot_is_comparable_and_hashable(self):
        driver = opened_driver()
        self.assertEqual(driver.keyboard.snapshot(), driver.keyboard.snapshot())
        self.assertIsInstance(hash(driver.keyboard.snapshot()), int)

    def test_labels_follow_shift(self):
        driver = opened_driver()
        driver.tap(3, "Shift")
        snapshot = driver.keyboard.snapshot()
        self.assertEqual(snapshot.labels[2][1], "A")
        self.assertEqual(snapshot.labels[0][1], "!")
        self.assertIsInstance(replace(snapshot, visible=False), KeyboardSnapshot)

    def test_palm_center_ignores_finger_pose(self):
        self.assertEqual(
            palm_center(make_hand("open", 0.4, 0.6)),
            palm_center(make_hand("pinch", 0.4, 0.6)),
        )

    def test_open_pose_counts_as_open_palm(self):
        self.assertTrue(GestureEngine.is_open_palm(make_hand("open", 0.5, 0.5)))
        self.assertFalse(GestureEngine.is_open_palm(make_hand("fist", 0.5, 0.5)))


class TestAppIntegration(unittest.TestCase):
    def make_app(self, enabled: bool = True):
        app = SimpleNamespace(
            _keyboard=VirtualKeyboard(),
            _keyboard_snapshot=KeyboardSnapshot(),
            _pointer=Mock(),
            _gesture_engine=Mock(),
            _release_drag=Mock(),
            config=SimpleNamespace(
                gestures_enabled={"virtual_keyboard": enabled},
                keyboard_click_sound=False,
            ),
        )
        app._is_gesture_enabled = MethodType(HandCursorApp._is_gesture_enabled, app)
        app._keyboard_enabled = MethodType(HandCursorApp._keyboard_enabled, app)
        app._update_keyboard = MethodType(HandCursorApp._update_keyboard, app)
        return app

    def drive_rise(self, app):
        now = 10.0
        capturing = False
        for i in range(13):
            now += FRAME
            capturing = app._update_keyboard(make_hand("open", 0.5, 0.82 - 0.03 * i), now)
        return capturing, now

    def test_opening_releases_drag_and_clears_gesture_state(self):
        app = self.make_app()
        capturing, _ = self.drive_rise(app)
        self.assertTrue(capturing)
        app._release_drag.assert_called_once()
        app._gesture_engine.reset_tracking_state.assert_called_once()
        self.assertTrue(app._keyboard_snapshot.visible)

    def test_key_events_reach_the_os_layer(self):
        app = self.make_app()
        _, now = self.drive_rise(app)
        x, y = key_position(2, "g")
        for _ in range(15):
            now += FRAME
            app._update_keyboard(make_hand("open", x, y), now)
        with patch.object(CursorController, "type_text") as type_text:
            for _ in range(3):
                now += FRAME
                app._update_keyboard(make_hand("pinch", x, y), now)
        type_text.assert_called_once_with("g")

    def test_disabled_gesture_never_captures(self):
        app = self.make_app(enabled=False)
        capturing, _ = self.drive_rise(app)
        self.assertFalse(capturing)
        self.assertFalse(app._keyboard_snapshot.visible)


if __name__ == "__main__":
    unittest.main()
