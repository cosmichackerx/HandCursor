"""
Hand-driven virtual keyboard logic for HandCursor.

This module has no GUI or OS dependencies, so every behaviour can be tested
with synthetic landmarks:

* :class:`RaiseDetector` recognises an open hand rising from low in the frame.
* :class:`VirtualKeyboard` maps the palm onto the key grid (left/right picks the
  column, up/down picks the row), turns a thumb-to-index pinch into a key press,
  and publishes an immutable :class:`KeyboardSnapshot` for the overlay.

The palm centre drives navigation rather than the fingertip: pinching moves the
fingers but barely moves the knuckles, so the selection stays on target.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from core.gesture_engine import (
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
    GestureEngine,
)
from core.hand_tracker import HandData
from core.touch_typing import GhostHand, TouchParams, TouchTracker

# ---------------------------------------------------------------------------
# Windows virtual-key codes
# ---------------------------------------------------------------------------
VK_BACK = 0x08
VK_TAB = 0x09
VK_RETURN = 0x0D
VK_ESCAPE = 0x1B
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28
VK_DELETE = 0x2E

# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------
# The palm travels inside this region of the camera frame. It is kept clear of
# the frame edges because the tracker drops a hand whose fingers leave the view.
PAD_LEFT = 0.22
PAD_RIGHT = 0.78
PAD_TOP = 0.36
PAD_BOTTOM = 0.80

_POINTER_SMOOTHING = 0.6
_MAX_SMOOTHING_GAP_SECONDS = 0.5
_SELECTION_HYSTERESIS = 0.15  # Fraction of a cell the palm must cross to leave it

_PINCH_CLOSE_RATIO = 0.30
_PINCH_OPEN_RATIO = 0.45
_PINCH_CONFIRM_FRAMES = 2
_PINCH_MIN_EXTENDED_FINGERS = 1  # Of middle, ring and pinky; rules out a fist
_PINCH_DROPOUT_GRACE_SECONDS = 0.25
_SLOW_FRAME_SECONDS = 0.05
# Forming a pinch can nudge the palm, so a press uses the key selected as the
# pinch began. This spans only the confirmation delay: reaching further back
# would pick the previous key when the user presses right after arriving.
_PRESS_LOOKBACK_SECONDS = 0.08

_REPEAT_DELAY_SECONDS = 0.55
_REPEAT_INTERVAL_SECONDS = 0.12
_FLASH_SECONDS = 0.14

_LOCK_DOUBLE_TAP_SECONDS = 0.6

_REOPEN_COOLDOWN_SECONDS = 1.0
_TOUCH_CAPTURE_SECONDS = 0.5  # Keeps a closing tap away from the gesture engine
_BOTTOM_EXIT_Y = 0.72  # A hand last seen this low has left through the bottom
_BOTTOM_EXIT_HIDE_SECONDS = 1.0

_RAISE_WINDOW_SECONDS = 0.7
_RAISE_START_MIN_Y = 0.50
_RAISE_MAX_SIDEWAYS_RATIO = 0.5  # A raise goes straight up; cursor drift wanders
_RAISE_MIN_OPEN_FRAMES = 2
_RAISE_MIN_OPEN_SHARE = 0.4
_RAISE_SAMPLE_GAP_SECONDS = 0.4
_RAISE_MAX_FRAME_JUMP = 0.2  # Larger leaps mean the tracker changed hands
_RISING_WINDOW_SECONDS = 0.25
_RISING_MIN_DISTANCE = 0.05


# ---------------------------------------------------------------------------
# Keyboard layout
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class KeyDef:
    """One key. ``kind`` is char, vk, modifier, caps, layer or close."""
    kind: str
    label: str
    value: str = ""
    vk: int = 0
    width: float = 1.0
    repeat: bool = False


def _chars(text: str) -> Tuple[KeyDef, ...]:
    return tuple(KeyDef("char", char, char) for char in text)


def _vk(label: str, vk: int, width: float = 1.0, repeat: bool = False) -> KeyDef:
    return KeyDef("vk", label, vk=vk, width=width, repeat=repeat)


_DIGIT_ROW: Tuple[KeyDef, ...] = (
    _vk("Esc", VK_ESCAPE),
    *_chars("1234567890"),
    _vk("⌫", VK_BACK, width=2.0, repeat=True),
)
_BOTTOM_ROW: Tuple[KeyDef, ...] = (
    KeyDef("close", "✕", width=1.0),
    KeyDef("modifier", "Ctrl", "ctrl", width=1.25),
    KeyDef("modifier", "Alt", "alt", width=1.25),
    KeyDef("layer", "?123", width=1.5),
    KeyDef("char", "Space", " ", width=4.0, repeat=True),
    _vk("←", VK_LEFT, repeat=True),
    _vk("↑", VK_UP, repeat=True),
    _vk("↓", VK_DOWN, repeat=True),
    _vk("→", VK_RIGHT, repeat=True),
)


def _letter_area(top: str, middle: str, bottom: str, last: str) -> Tuple[Tuple[KeyDef, ...], ...]:
    return (
        (_vk("Tab", VK_TAB, width=1.5), *_chars(top), _vk("Del", VK_DELETE, width=1.5, repeat=True)),
        (KeyDef("caps", "Caps", width=2.0), *_chars(middle), _vk("Enter", VK_RETURN, width=2.0)),
        (
            KeyDef("modifier", "Shift", "shift", width=2.5),
            *_chars(bottom),
            KeyDef("char", last, last, width=1.5),
        ),
    )


LETTER_LAYER: Tuple[Tuple[KeyDef, ...], ...] = (
    _DIGIT_ROW,
    *_letter_area("qwertyuiop", "asdfghjkl", "zxcvbnm,.", "?"),
    _BOTTOM_ROW,
)
SYMBOL_LAYER: Tuple[Tuple[KeyDef, ...], ...] = (
    _DIGIT_ROW,
    *_letter_area("!@#$%^&*()", "-_=+[]{};", ":\"'/\\|~`<", ">"),
    _BOTTOM_ROW,
)
LAYERS: Tuple[Tuple[Tuple[KeyDef, ...], ...], ...] = (LETTER_LAYER, SYMBOL_LAYER)

ROW_COUNT = len(LETTER_LAYER)
KEYBOARD_UNITS = sum(key.width for key in LETTER_LAYER[0])

_SHIFTED_CHARS = {
    "1": "!", "2": "@", "3": "#", "4": "$", "5": "%",
    "6": "^", "7": "&", "8": "*", "9": "(", "0": ")",
    ",": "<", ".": ">", "?": "/",
}


def key_spans(row: Tuple[KeyDef, ...]) -> List[Tuple[float, float]]:
    """Return each key's (start, end) position along a row, in key units."""
    spans: List[Tuple[float, float]] = []
    position = 0.0
    for key in row:
        spans.append((position, position + key.width))
        position += key.width
    return spans


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class KeyEvent:
    """A keystroke for the OS: ``text`` or a virtual key ``vk``, plus any modifiers."""
    text: str = ""
    vk: int = 0
    mods: Tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class KeyboardSnapshot:
    """Immutable view of the keyboard, safe to hand across threads."""
    visible: bool = False
    labels: Tuple[Tuple[str, ...], ...] = ()
    row: int = 0
    index: int = 0
    pointer_u: float = 0.0
    pointer_v: float = 0.0
    pinching: bool = False
    flash_keys: Tuple[Tuple[int, int], ...] = ()
    shift: bool = False
    caps: bool = False
    symbols: bool = False
    modifiers: Tuple[Tuple[str, str], ...] = ()  # (name, once / held / locked)
    touch: bool = False
    hover_keys: Tuple[Tuple[int, int], ...] = ()
    ghost_hands: Tuple[GhostHand, ...] = ()


@dataclass(slots=True)
class KeyboardUpdate:
    """What one frame of hand data changed."""
    capturing: bool = False
    opened: bool = False
    closed: bool = False
    pressed: bool = False
    events: List[KeyEvent] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def palm_center(hand: HandData) -> Tuple[float, float]:
    """Return a point on the palm that stays put while the fingers move."""
    points = [hand.landmarks[i] for i in (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP)]
    return (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )


def pinch_ratio(hand: HandData) -> float:
    """Return thumb-to-index tip distance relative to palm size."""
    landmarks = hand.landmarks
    thumb, index = landmarks[THUMB_TIP], landmarks[INDEX_TIP]
    wrist, middle = landmarks[WRIST], landmarks[MIDDLE_MCP]
    palm = max(math.hypot(wrist[0] - middle[0], wrist[1] - middle[1]), 0.05)
    return math.hypot(thumb[0] - index[0], thumb[1] - index[1]) / palm


def is_pinch_pose(hand: HandData) -> bool:
    """Return True when thumb meets index with the other fingers not curled in."""
    if pinch_ratio(hand) > _PINCH_CLOSE_RATIO:
        return False
    landmarks = hand.landmarks
    wrist = landmarks[WRIST]

    def reach(joint: int) -> float:
        return math.hypot(landmarks[joint][0] - wrist[0], landmarks[joint][1] - wrist[1])

    extended = sum(
        1
        for tip, pip in ((MIDDLE_TIP, MIDDLE_PIP), (RING_TIP, RING_PIP), (PINKY_TIP, PINKY_PIP))
        if reach(tip) > reach(pip)
    )
    return extended >= _PINCH_MIN_EXTENDED_FINGERS


def frame_to_pad(x: float, y: float) -> Tuple[float, float]:
    """Convert a palm position to continuous keyboard coordinates."""
    u = (x - PAD_LEFT) / (PAD_RIGHT - PAD_LEFT) * KEYBOARD_UNITS
    v = (y - PAD_TOP) / (PAD_BOTTOM - PAD_TOP) * ROW_COUNT
    return (
        max(0.0, min(KEYBOARD_UNITS - 1e-6, u)),
        max(0.0, min(ROW_COUNT - 1e-6, v)),
    )


# ---------------------------------------------------------------------------
# Raise detection
# ---------------------------------------------------------------------------

class RaiseDetector:
    """Detect an open hand moving upward from the lower part of the frame."""

    def __init__(self, rise_distance: float = 0.20) -> None:
        self.rise_distance = rise_distance
        self._samples: Deque[Tuple[float, float, float, bool]] = deque()
        self._open_streak = 0
        self._suppressed_until = 0.0

    def reset(self) -> None:
        """Forget the current motion."""
        self._samples.clear()
        self._open_streak = 0

    def suppress(self, until: float) -> None:
        """Ignore all motion until the given time."""
        self._suppressed_until = max(self._suppressed_until, until)
        self.reset()

    @property
    def is_rising(self) -> bool:
        """Return True while the tracked hand is climbing."""
        if len(self._samples) < 2:
            return False
        latest = self._samples[-1]
        recent = [s for s in self._samples if latest[0] - s[0] <= _RISING_WINDOW_SECONDS]
        return max(s[2] for s in recent) - latest[2] >= _RISING_MIN_DISTANCE

    def update(self, now: float, x: float, y: float, is_open: bool) -> bool:
        """Record one palm sample and return True when a raise completes."""
        if now < self._suppressed_until:
            self.reset()
            return False

        if self._samples:
            last_time, _, last_y, _ = self._samples[-1]
            if (
                now - last_time > _RAISE_SAMPLE_GAP_SECONDS
                or abs(last_y - y) > _RAISE_MAX_FRAME_JUMP
            ):
                self.reset()
        self._samples.append((now, x, y, is_open))
        while now - self._samples[0][0] > _RAISE_WINDOW_SECONDS:
            self._samples.popleft()
        self._open_streak = self._open_streak + 1 if is_open else 0

        if self._open_streak < _RAISE_MIN_OPEN_FRAMES:
            return False

        samples = list(self._samples)
        lowest_at = max(range(len(samples)), key=lambda i: samples[i][2])
        _, low_x, low_y, _ = samples[lowest_at]
        rise = low_y - y
        if rise < self.rise_distance or low_y < _RAISE_START_MIN_Y:
            return False
        if abs(x - low_x) > rise * _RAISE_MAX_SIDEWAYS_RATIO:
            return False

        # A hand that travelled up as a fist or pointer and only opened at the
        # top is finishing a drag or cursor move, not raising for the keyboard.
        climb = samples[lowest_at:]
        open_share = sum(1 for sample in climb if sample[3]) / len(climb)
        if open_share < _RAISE_MIN_OPEN_SHARE:
            return False

        self.reset()
        return True


# ---------------------------------------------------------------------------
# Keyboard state machine
# ---------------------------------------------------------------------------

class VirtualKeyboard:
    """Turn tracked hand positions into key selection and key presses."""

    def __init__(
        self,
        rise_distance: float = 0.20,
        auto_hide_seconds: float = 2.5,
        mode: str = "palm",
        touch_params: Optional[TouchParams] = None,
    ) -> None:
        self.auto_hide_seconds = auto_hide_seconds
        self.mode = mode
        self._touch = TouchTracker(touch_params)
        self._hover: Tuple[Tuple[int, int], ...] = ()
        self._ghosts: Tuple[GhostHand, ...] = ()
        self._capture_until = 0.0
        self.raise_detector = RaiseDetector(rise_distance)

        self.visible = False
        self.symbols = False
        self.caps = False
        self._modifiers: Dict[str, str] = {}
        self._modifier_tapped_at: Dict[str, float] = {}
        self._held_keys: Tuple[Tuple[int, int], ...] = ()
        self.row = 2
        self.index = 0
        self._u = 0.0
        self._v = 0.0

        self._lost_since: Optional[float] = None
        self._last_palm_y = 0.0
        self._last_hand_time = 0.0
        self._frame_gap = 0.0
        self._pinching = False
        self._pinch_armed = False
        self._pinch_on_frames = 0
        self._pinch_off_frames = 0
        self._pressed_key: Optional[Tuple[int, int]] = None
        self._next_repeat = 0.0
        self._capturing_after_hide = False
        self._history: Deque[Tuple[float, int, int]] = deque()
        self._flash_until: Dict[Tuple[int, int], float] = {}
        self._now = 0.0

    # ── Public state ─────────────────────────────────────────────────────

    @property
    def is_rising(self) -> bool:
        """Return True while a hand is climbing toward a possible raise."""
        return self.raise_detector.is_rising

    @property
    def shift(self) -> bool:
        """Return True while Shift applies to the next key."""
        return "shift" in self._modifiers

    @property
    def layout(self) -> Tuple[Tuple[KeyDef, ...], ...]:
        """Return the active key layer."""
        return SYMBOL_LAYER if self.symbols else LETTER_LAYER

    @property
    def selected_key(self) -> KeyDef:
        """Return the key currently under the palm."""
        return self.layout[self.row][self.index]

    def status_text(self) -> str:
        """Return a short ASCII description for the camera preview badge."""
        if not self.visible:
            return "Keyboard closed"
        if self.mode == "touch":
            return f"Keyboard: {len(self._ghosts)} hand touch"
        return f"Keyboard: {self._display_label(self.selected_key)}"

    def snapshot(self) -> KeyboardSnapshot:
        """Return the current state for rendering."""
        flash = tuple(key for key, until in self._flash_until.items() if self._now < until)
        return KeyboardSnapshot(
            visible=self.visible,
            labels=tuple(
                tuple(self._display_label(key) for key in row) for row in self.layout
            ),
            row=self.row,
            index=self.index,
            pointer_u=self._u,
            pointer_v=self._v,
            pinching=self._pinching,
            flash_keys=flash,
            shift=self.shift,
            caps=self.caps,
            symbols=self.symbols,
            modifiers=tuple(self._modifiers.items()),
            touch=self.mode == "touch",
            hover_keys=self._hover,
            ghost_hands=self._ghosts,
        )

    # ── Control ──────────────────────────────────────────────────────────

    def suppress_raise(self, now: float, seconds: float) -> None:
        """Stop other gestures that move an open hand from opening the keyboard."""
        self.raise_detector.suppress(now + seconds)

    def hide(self, now: float) -> bool:
        """Close the keyboard. Return True if it was open."""
        if not self.visible:
            return False
        self.visible = False
        self._modifiers.clear()
        self._held_keys = ()
        self.symbols = False
        self._flash_until.clear()
        self._pressed_key = None
        self._history.clear()
        self._touch.reset()
        self._hover = ()
        self._ghosts = ()
        if self.mode == "touch":
            self._capture_until = now + _TOUCH_CAPTURE_SECONDS
        # A pinch still held after closing must not reach the gesture engine,
        # or its release would fire a right-click on whatever is underneath.
        self._capturing_after_hide = self._pinching
        self.raise_detector.suppress(now + _REOPEN_COOLDOWN_SECONDS)
        return True

    def update(
        self,
        hand: Optional[HandData],
        now: float,
        enabled: bool = True,
        hands: Optional[Sequence[HandData]] = None,
    ) -> KeyboardUpdate:
        """Advance one frame. ``hand`` is None when no hand was found.

        ``hands`` lists every detected hand and is used by touch mode.
        """
        self._now = now
        result = KeyboardUpdate()

        if not enabled:
            self.raise_detector.reset()
            self._capturing_after_hide = False
            self._pinching = False
            result.closed = self.hide(now)
            self._capturing_after_hide = False
            return result

        if hand is None:
            self._handle_missing_hand(now, result)
            if self.visible and self.mode == "touch":
                self._type_by_touch((), now, result)
            return result

        self._lost_since = None
        self._last_palm_y = palm_center(hand)[1]
        if self.visible:
            if self.mode == "touch":
                self._type_by_touch(hands if hands is not None else (hand,), now, result)
            else:
                self._navigate(hand, now, result)
        elif self._capturing_after_hide:
            self._watch_pinch(hand, now)
            if not self._pinching:
                self._capturing_after_hide = False
        else:
            x, y = palm_center(hand)
            is_open = GestureEngine.is_open_palm(hand)
            if self.raise_detector.update(now, x, y, is_open):
                self.open(now, hand)
                result.opened = True

        result.capturing = (
            self.visible or self._capturing_after_hide or now < self._capture_until
        )
        return result

    # ── Internals ────────────────────────────────────────────────────────

    def _handle_missing_hand(self, now: float, result: KeyboardUpdate) -> None:
        if self._lost_since is None:
            self._lost_since = now
        lost_for = now - self._lost_since

        # A one-frame dropout must neither end a pinch, which would type the
        # key twice, nor discard the frames confirming one.
        if lost_for >= _PINCH_DROPOUT_GRACE_SECONDS:
            self._pinching = False
            self._pinch_on_frames = 0
            self._pinch_off_frames = 0
            self._pressed_key = None
            self._capturing_after_hide = False

        hide_after = self.auto_hide_seconds
        if self._last_palm_y >= _BOTTOM_EXIT_Y:
            hide_after = min(hide_after, _BOTTOM_EXIT_HIDE_SECONDS)
        if self.visible and lost_for >= hide_after:
            result.closed = self.hide(now)
            self._capturing_after_hide = False
        result.capturing = self.visible or self._capturing_after_hide

    def open(self, now: float, hand: Optional[HandData] = None) -> None:
        """Show the keyboard, optionally starting from a hand position."""
        self.visible = True
        self._now = now
        self._touch.reset()
        if hand is None:
            return
        self._u, self._v = frame_to_pad(*palm_center(hand))
        self.row = min(int(self._v), ROW_COUNT - 1)
        self.index = self._key_at(self.row, self._u)
        self._history.clear()
        self._pinching = False
        self._pinch_on_frames = 0
        self._pinch_off_frames = 0
        self._pressed_key = None
        self._last_hand_time = self._now
        # A hand that rises already pinched must open it once before pressing.
        self._pinch_armed = pinch_ratio(hand) >= _PINCH_OPEN_RATIO

    def _key_at_point(self, u: float, v: float) -> Optional[Tuple[int, int]]:
        """Return the key at a 0-1 keyboard position, or None off the keyboard."""
        if not (0.0 <= u < 1.0 and 0.0 <= v < 1.0):
            return None
        row = int(v * ROW_COUNT)
        return row, self._key_at(row, u * KEYBOARD_UNITS)

    def _is_repeatable(self, position: Tuple[int, int]) -> bool:
        return self.layout[position[0]][position[1]].repeat

    def _type_by_touch(
        self,
        hands: Sequence[HandData],
        now: float,
        result: KeyboardUpdate,
    ) -> None:
        frame = self._touch.update(hands, now, self._key_at_point, self._is_repeatable)
        self._hover = frame.hover
        self._ghosts = frame.ghosts
        self._held_keys = frame.held
        self._release_lifted_modifiers()
        for _ in range(frame.spaces):
            self._type_char(" ", result)
            result.pressed = True
        for position in frame.presses:
            self._press(position, now, result)
            if not self.visible:
                break

    def _key_at(self, row: int, u: float) -> int:
        spans = key_spans(self.layout[row])
        for index, (start, end) in enumerate(spans):
            if start <= u < end:
                return index
        return len(spans) - 1

    def _update_selection(self, u: float, v: float) -> None:
        row = self.row
        if not row - _SELECTION_HYSTERESIS <= v < row + 1 + _SELECTION_HYSTERESIS:
            row = min(int(v), ROW_COUNT - 1)
        if row != self.row:
            self.row = row
            self.index = self._key_at(row, u)
            return

        start, end = key_spans(self.layout[row])[self.index]
        if not start - _SELECTION_HYSTERESIS <= u < end + _SELECTION_HYSTERESIS:
            self.index = self._key_at(row, u)

    def _watch_pinch(self, hand: HandData, now: float) -> None:
        """Update the debounced pinch state from thumb and index distance."""
        # On a slow webcam or after a dropout, a single frame already spans as
        # much time as two normal ones, and a quick tap may only appear once.
        self._frame_gap = now - self._last_hand_time
        self._last_hand_time = now
        needed = 1 if self._frame_gap >= _SLOW_FRAME_SECONDS else _PINCH_CONFIRM_FRAMES

        if self._pinching:
            is_released = pinch_ratio(hand) >= _PINCH_OPEN_RATIO
            self._pinch_off_frames = self._pinch_off_frames + 1 if is_released else 0
            if self._pinch_off_frames >= needed:
                self._pinching = False
                self._pinch_off_frames = 0
        else:
            self._pinch_on_frames = self._pinch_on_frames + 1 if is_pinch_pose(hand) else 0
            if self._pinch_on_frames >= needed:
                self._pinching = True
                self._pinch_on_frames = 0

    def _advance_pointer(self, hand: HandData, now: float) -> None:
        # Smoothing is defined per 30 FPS frame and scaled by real elapsed time,
        # so the pointer keeps up just as well on a slower webcam.
        elapsed_frames = min(self._frame_gap, _MAX_SMOOTHING_GAP_SECONDS) * 30.0
        alpha = 1.0 - (1.0 - _POINTER_SMOOTHING) ** elapsed_frames
        target_u, target_v = frame_to_pad(*palm_center(hand))
        self._u += alpha * (target_u - self._u)
        self._v += alpha * (target_v - self._v)
        self._update_selection(self._u, self._v)
        self._history.append((now, self.row, self.index))
        while now - self._history[0][0] > _PRESS_LOOKBACK_SECONDS * 3:
            self._history.popleft()

    def _navigate(self, hand: HandData, now: float, result: KeyboardUpdate) -> None:
        was_pinching = self._pinching
        self._watch_pinch(hand, now)
        if not self._pinch_armed:
            self._pinch_armed = pinch_ratio(hand) >= _PINCH_OPEN_RATIO
            self._pinching = False

        # The selection stays frozen for the whole pinch.
        if not self._pinching:
            self._pressed_key = None
            self._advance_pointer(hand, now)
            return

        if not was_pinching:
            if self._frame_gap >= _SLOW_FRAME_SECONDS:
                # With one-frame confirmation this frame is the first sign of
                # the pinch, and the previous frame may still be mid-glide.
                self._advance_pointer(hand, now)
                self._pressed_key = (self.row, self.index)
            else:
                self._pressed_key = self._key_before_pinch(now)
            self.row, self.index = self._pressed_key
            self._press(self._pressed_key, now, result)
            self._next_repeat = now + _REPEAT_DELAY_SECONDS
        elif self._pressed_key is not None and now >= self._next_repeat:
            row, index = self._pressed_key
            if self.layout[row][index].repeat:
                self._press(self._pressed_key, now, result)
            self._next_repeat = now + _REPEAT_INTERVAL_SECONDS

    def _key_before_pinch(self, now: float) -> Tuple[int, int]:
        cutoff = now - _PRESS_LOOKBACK_SECONDS
        chosen = (self.row, self.index)
        for sample_time, row, index in reversed(self._history):
            chosen = (row, index)
            if sample_time <= cutoff:
                break
        return chosen

    def _press(self, position: Tuple[int, int], now: float, result: KeyboardUpdate) -> None:
        row, index = position
        key = self.layout[row][index]
        self._flash_until[position] = now + _FLASH_SECONDS
        result.pressed = True

        if key.kind == "char":
            self._type_char(key.value, result)
        elif key.kind == "vk":
            result.events.append(KeyEvent(vk=key.vk, mods=tuple(self._modifiers)))
            self._use_modifiers()
        elif key.kind == "modifier":
            self._tap_modifier(key.value, now)
        elif key.kind == "caps":
            self.caps = not self.caps
        elif key.kind == "layer":
            self.symbols = not self.symbols
            self._modifiers.pop("shift", None)
        elif key.kind == "close":
            result.closed = self.hide(now)

    def _type_char(self, value: str, result: KeyboardUpdate) -> None:
        if "ctrl" in self._modifiers or "alt" in self._modifiers:
            # A shortcut needs the key itself, not the character it would type.
            result.events.append(KeyEvent(text=value, mods=tuple(self._modifiers)))
        else:
            result.events.append(KeyEvent(text=self._resolve_value(value)))
        self._use_modifiers()

    def _tap_modifier(self, name: str, now: float) -> None:
        """Tap once for the next key, twice quickly to lock, again to turn off."""
        state = self._modifiers.get(name)
        if state is None:
            self._modifiers[name] = "once"
            self._modifier_tapped_at[name] = now
        elif (
            state == "once"
            and now - self._modifier_tapped_at.get(name, 0.0) <= _LOCK_DOUBLE_TAP_SECONDS
        ):
            self._modifiers[name] = "locked"
        else:
            del self._modifiers[name]

    def _modifier_key(self, name: str) -> Optional[Tuple[int, int]]:
        for row_index, row in enumerate(self.layout):
            for index, key in enumerate(row):
                if key.kind == "modifier" and key.value == name:
                    return row_index, index
        return None

    def _use_modifiers(self) -> None:
        """Spend one-shot modifiers, unless a finger is still holding the key."""
        for name, state in list(self._modifiers.items()):
            if state == "once":
                if self._modifier_key(name) in self._held_keys:
                    self._modifiers[name] = "held"
                else:
                    del self._modifiers[name]

    def _release_lifted_modifiers(self) -> None:
        """End a held modifier when its finger lifts or its hand is lost."""
        for name, state in list(self._modifiers.items()):
            if state == "held" and self._modifier_key(name) not in self._held_keys:
                del self._modifiers[name]

    def _resolve_char(self, key: KeyDef) -> str:
        return self._resolve_value(key.value)

    def _resolve_value(self, value: str) -> str:
        if self.symbols:
            return value
        if value.isalpha():
            return value.upper() if self.shift != self.caps else value
        return _SHIFTED_CHARS.get(value, value) if self.shift else value

    def _display_label(self, key: KeyDef) -> str:
        if key.kind == "layer":
            return "abc" if self.symbols else key.label
        if key.kind == "char" and key.value != " ":
            return self._resolve_char(key)
        return key.label
