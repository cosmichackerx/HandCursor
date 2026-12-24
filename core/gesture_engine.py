"""
Gesture Recognition Engine for HandCursor.

Mappings:
* Index up (☝️) → Move cursor
* Thumb to index pinch (🤏) → Left button: tap to click, hold and move to drag
* Two fingers up (✌️) → Right click
* Three fingers up, move up or down → Scroll
* Closed fist (✊) → Grab and move the window
* Open hand (🖐️) → Release the window
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Deque, List, Optional, Tuple

from core.hand_tracker import HandData

# ---------------------------------------------------------------------------
# Landmark indices (MediaPipe 21-point hand model)
# ---------------------------------------------------------------------------
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


# ---------------------------------------------------------------------------
# Gesture enum
# ---------------------------------------------------------------------------

class Gesture(Enum):
    """Supported cursor, click, and drag gesture types."""
    NONE = auto()
    POINTER = auto()        # Index finger up → Move Cursor
    DRAG = auto()           # Closed fist → Hold left mouse button and move
    OPEN_HAND = auto()      # Open palm → Release an active drag
    MINIMIZE = auto()       # Open palm moved down → Minimize foreground window
    LEFT_CLICK = auto()     # Thumb to index pinch → Left button held down
    RIGHT_CLICK = auto()    # Index and middle up → Right Click
    SCROLL = auto()         # Three fingers up → Scroll by hand height


# ---------------------------------------------------------------------------
# Result data
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class GestureResult:
    """Output produced by :meth:`GestureEngine.update` each frame."""
    gesture: Gesture = Gesture.NONE
    cursor_x: float = 0.0
    cursor_y: float = 0.0
    scroll_delta: float = 0.0   # Scroll speed: palm lengths from the start height
    confidence: float = 0.0
    is_triggered: bool = False
    left_down: bool = False     # The left button should be held this frame
    frozen: bool = False        # A click is forming or settling: keep the cursor still
    motion_x: float = 0.0       # Unclamped hand position in screen pixels
    motion_y: float = 0.0
    rewind: float = 0.0         # Seconds back to where the user was still aiming


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

_ACTION_COOLDOWN: float = 0.25
_GESTURE_CONFIRM_FRAMES: int = 2
_OPEN_HAND_MINIMIZE_DELTA: float = 0.18

# Pinch distances are thumb tip to index tip, in palm lengths.
_PINCH_CLOSE_RANGE = (0.18, 0.32)       # Across the 10-80 "Pinch" slider
_PINCH_HYSTERESIS: float = 0.12
_PINCH_WORLD_LIMIT: float = 0.60        # Rejects tips that only overlap on camera
_INDEX_TUCKED: float = 0.52             # Index reach / length: below is a fist
_QUICK_TAP_DEPTH: float = 0.75          # Of the closing distance
_SLOW_FRAME_SECONDS: float = 0.06       # One frame confirms a pinch below ~16 FPS

# The fingertip moves while a pinch forms, so the cursor stops as soon as the
# thumb and index are clearly closing in on each other.
_CLOSING_WINDOW_SECONDS: float = 0.30
_CLOSING_MARGIN: float = 0.30
_CLOSING_DROP: float = 0.10
_CLOSING_HOLD_SECONDS: float = 0.15
_SETTLE_SECONDS: float = 0.15           # Finger springs back after a click
_DRAG_START_PALMS: float = 0.12         # Hand travel that turns a click into a drag

_TWO_FINGER_FRAMES: int = 3
_TWO_FINGER_SECONDS: float = 0.08
_AFTER_OPEN_HAND_SECONDS: float = 0.35  # Closing an open hand can pass through ✌️
_GRAB_REWIND_SECONDS: float = 0.20

_SCROLL_DEAD_ZONE: float = 0.15         # Palm lengths around the starting height
_SCROLL_MAX: float = 1.2


# ---------------------------------------------------------------------------
# GestureEngine
# ---------------------------------------------------------------------------

class GestureEngine:
    """Turns hand landmarks into cursor, click and window gestures."""

    def __init__(
        self,
        screen_width: int,
        screen_height: int,
        margin: float = 0.15,
        cursor_only: bool = False,
    ) -> None:
        self.screen_width: int = screen_width
        self.screen_height: int = screen_height
        self.margin: float = margin
        self.cursor_only: bool = cursor_only

        self._prev_gesture: Gesture = Gesture.NONE
        self._last_action_time: float = 0.0

        # Last known pointer position (anchors clicks to where user was pointing)
        self._last_pointer_x: float = screen_width / 2.0
        self._last_pointer_y: float = screen_height / 2.0
        self._drag_start_hand: Optional[Tuple[float, float]] = None
        self._drag_start_cursor: Optional[Tuple[float, float]] = None
        self._drag_candidate_frames = 0
        self._open_hand_candidate_frames = 0
        self._open_hand_start_y: Optional[float] = None
        self._open_hand_minimize_fired = False

        # Left button (thumb-to-index pinch)
        self._pinch_close = 0.0
        self.set_pinch_sensitivity(40.0)
        self._is_pinching: bool = False
        self._pinch_armed: bool = False
        self._pinch_candidate_frames = 0
        self._pinch_release_frames = 0
        self._pinch_dragging: bool = False
        self._pinch_origin: Tuple[float, float] = (0.0, 0.0)
        self._pinch_history: Deque[Tuple[float, float]] = deque()
        self._closing_until: float = 0.0
        self._settle_until: float = 0.0

        # Right click (index and middle up)
        self._two_finger_frames = 0
        self._two_finger_since: float = 0.0
        self._two_finger_fired: bool = False
        self._last_open_hand_time: float = float("-inf")

        # Scroll (index, middle and ring up)
        self.scroll_enabled: bool = True
        self._scroll_frames = 0
        self._scroll_origin_y: float = 0.0

        self.last_pinch_ratio: float = 1.0
        self._last_update: float = 0.0

    def set_pinch_sensitivity(self, value: float) -> None:
        """Set how close a pinch must be, from 10 (touching) to 80 (nearly touching)."""
        low, high = _PINCH_CLOSE_RANGE
        amount = max(0.0, min(1.0, (float(value) - 10.0) / 70.0))
        self._pinch_close = low + (high - low) * amount

    @property
    def pinch_closeness(self) -> float:
        """How near the fingers are to a click, from 0 to 1."""
        return min(1.0, self._pinch_close / max(self.last_pinch_ratio, 1e-3))

    @property
    def is_pinching(self) -> bool:
        """Return True while the thumb and index finger are pinched."""
        return self._is_pinching

    @classmethod
    def is_open_palm(cls, hand_data: HandData) -> bool:
        """Check finger extension relative to the palm, independent of image orientation."""
        landmarks = hand_data.landmarks
        if len(landmarks) != 21:
            return False

        def distance(first: int, second: int) -> float:
            a, b = landmarks[first], landmarks[second]
            return math.hypot(a[0] - b[0], a[1] - b[1])

        palm_scale = max(distance(WRIST, MIDDLE_MCP), 0.05)
        for mcp, pip, tip in (
            (INDEX_MCP, INDEX_PIP, INDEX_TIP),
            (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
            (RING_MCP, RING_PIP, RING_TIP),
            (PINKY_MCP, PINKY_PIP, PINKY_TIP),
        ):
            if (
                distance(WRIST, tip) - distance(WRIST, pip) < 0.12 * palm_scale
                or distance(mcp, tip) - distance(mcp, pip) < 0.10 * palm_scale
            ):
                return False

        return (
            distance(WRIST, THUMB_TIP) - distance(WRIST, THUMB_IP) > 0.08 * palm_scale
            and distance(THUMB_TIP, INDEX_MCP) > 0.28 * palm_scale
        )

    def update(self, hand_data: HandData, now: Optional[float] = None) -> GestureResult:
        """Process hand landmarks and return the active gesture."""
        now = time.perf_counter() if now is None else now
        lm = hand_data.landmarks
        result = self._recognize(hand_data, now)
        self._last_update = now

        if self._is_pinching:
            # The fingertip is busy pinching, so a drag follows the knuckle.
            source = lm[INDEX_MCP][:2]
        else:
            source = self._pointer_point(lm)
            if now < self._closing_until or now < self._settle_until:
                result.frozen = True
        result.motion_x, result.motion_y = self._map_unclamped(*source)
        return result

    def _recognize(self, hand_data: HandData, now: float) -> GestureResult:
        lm = hand_data.landmarks
        thumb, index, middle, ring, pinky = self._get_finger_states(lm, hand_data.handedness)
        palm_s = self._palm_scale(lm)
        cx, cy = self._map_to_screen(*self._pointer_point(lm))

        # A pinch comes first and holds until released, so no other pose can
        # interrupt a click or drop something mid-drag.
        if self._drag_start_hand is None:
            pressed = self._update_pinch(hand_data, now)
            if self._is_pinching:
                return self._pinch_result(hand_data, now, pressed)

        # An open palm releases windows and pauses the cursor.
        if all((thumb, index, middle, ring, pinky)):
            self._open_hand_candidate_frames += 1
            if self._open_hand_candidate_frames < _GESTURE_CONFIRM_FRAMES:
                return GestureResult(cursor_x=cx, cursor_y=cy)
            hand_y = lm[MIDDLE_MCP][1]
            if self._open_hand_start_y is None:
                self._open_hand_start_y = hand_y
            elif (
                not self._open_hand_minimize_fired
                and hand_y - self._open_hand_start_y >= _OPEN_HAND_MINIMIZE_DELTA
            ):
                self._open_hand_minimize_fired = True
                self._prev_gesture = Gesture.MINIMIZE
                return GestureResult(
                    gesture=Gesture.MINIMIZE,
                    cursor_x=cx,
                    cursor_y=cy,
                    confidence=0.95,
                    is_triggered=True,
                )
            self._last_open_hand_time = now
            hand_x, hand_y = self._map_to_screen(lm[MIDDLE_MCP][0], lm[MIDDLE_MCP][1])
            if self._drag_start_hand is not None and self._drag_start_cursor is not None:
                cursor_x = self._drag_start_cursor[0] + hand_x - self._drag_start_hand[0]
                cursor_y = self._drag_start_cursor[1] + hand_y - self._drag_start_hand[1]
            else:
                cursor_x, cursor_y = cx, cy
            self.reset_drag()
            self._prev_gesture = Gesture.OPEN_HAND
            return GestureResult(
                gesture=Gesture.OPEN_HAND,
                cursor_x=cursor_x,
                cursor_y=cursor_y,
                confidence=0.95,
            )
        self._open_hand_candidate_frames = 0
        self._open_hand_start_y = None
        self._open_hand_minimize_fired = False

        if self._check_closed_fist(lm, palm_s) and self._index_reach(hand_data) < _INDEX_TUCKED:
            self._drag_candidate_frames += 1
            if self._drag_candidate_frames < _GESTURE_CONFIRM_FRAMES:
                return GestureResult(cursor_x=self._last_pointer_x, cursor_y=self._last_pointer_y)
            hand_x, hand_y = self._map_to_screen(lm[MIDDLE_MCP][0], lm[MIDDLE_MCP][1])
            rewind = 0.0
            if self._drag_start_hand is None:
                rewind = _GRAB_REWIND_SECONDS
                self._disarm_pinch()
                self._drag_start_hand = (hand_x, hand_y)
                self._drag_start_cursor = (self._last_pointer_x, self._last_pointer_y)
            drag_x = self._drag_start_cursor[0] + hand_x - self._drag_start_hand[0]
            drag_y = self._drag_start_cursor[1] + hand_y - self._drag_start_hand[1]
            self._prev_gesture = Gesture.DRAG
            return GestureResult(
                gesture=Gesture.DRAG,
                cursor_x=drag_x,
                cursor_y=drag_y,
                confidence=0.95,
                rewind=rewind,
            )
        self._drag_candidate_frames = 0

        scroll = self._update_scroll(hand_data, now)
        if scroll is not None:
            return scroll

        two_fingers = self._update_two_fingers(hand_data, now)
        if two_fingers is not None:
            return two_fingers

        if index:
            self._last_pointer_x = cx
            self._last_pointer_y = cy
            self._prev_gesture = Gesture.POINTER
            return GestureResult(
                gesture=Gesture.POINTER, cursor_x=cx, cursor_y=cy, confidence=0.95
            )

        self._prev_gesture = Gesture.NONE
        return GestureResult(cursor_x=cx, cursor_y=cy)

    # -----------------------------------------------------------------------
    # Left button: thumb-to-index pinch
    # -----------------------------------------------------------------------

    def _update_pinch(self, hand: HandData, now: float) -> bool:
        """Advance the pinch state and return True on the frame it closes."""
        ratio = self.last_pinch_ratio = self.pinch_ratio(hand)
        opened = ratio > self._pinch_close + _PINCH_HYSTERESIS

        history = self._pinch_history
        history.append((now, ratio))
        while now - history[0][0] > _CLOSING_WINDOW_SECONDS:
            history.popleft()

        if self._is_pinching:
            self._pinch_release_frames = self._pinch_release_frames + 1 if opened else 0
            if self._pinch_release_frames >= self._frames_needed(now):
                self._is_pinching = False
                self._pinch_dragging = False
                self._pinch_release_frames = 0
                self._settle_until = now + _SETTLE_SECONDS
                history.clear()
            return False

        # A hand that arrives already pinched must open before it can click.
        if opened:
            self._pinch_armed = True
        if (
            self._pinch_armed
            and ratio < self._pinch_close + _CLOSING_MARGIN
            and max(value for _, value in history) - ratio > _CLOSING_DROP
        ):
            self._closing_until = now + _CLOSING_HOLD_SECONDS

        is_pinch = (
            self._pinch_armed
            and ratio < self._pinch_close
            and self._is_pinch_shape(hand)
        )
        self._pinch_candidate_frames = self._pinch_candidate_frames + 1 if is_pinch else 0
        # A quick tap may touch for a single frame. Trust it if the fingers were
        # already closing the frame before; a tracking glitch jumps straight there.
        is_quick_tap = (
            is_pinch
            and ratio < _QUICK_TAP_DEPTH * self._pinch_close
            and len(history) >= 2
            and history[-2][1] < self._pinch_close + _CLOSING_MARGIN
        )
        if not is_quick_tap and self._pinch_candidate_frames < self._frames_needed(now):
            return False

        self._is_pinching = True
        self._pinch_candidate_frames = 0
        self._pinch_release_frames = 0
        self._pinch_dragging = False
        self._pinch_origin = hand.landmarks[INDEX_MCP][:2]
        self._reset_two_fingers()
        self._open_hand_candidate_frames = 0
        self._open_hand_start_y = None
        return True

    def _pinch_result(self, hand: HandData, now: float, pressed: bool) -> GestureResult:
        """Hold the button; the cursor moves only once the hand clearly drags."""
        lm = hand.landmarks
        if not self._pinch_dragging:
            travel = math.hypot(
                lm[INDEX_MCP][0] - self._pinch_origin[0],
                (lm[INDEX_MCP][1] - self._pinch_origin[1]) * hand.aspect,
            )
            self._pinch_dragging = travel > _DRAG_START_PALMS * self._palm_size(hand)

        rewind = 0.0
        if pressed and self._pinch_history:
            # The fingers were furthest apart when the pinch began.
            rewind = now - max(self._pinch_history, key=lambda item: item[1])[0]
        self._prev_gesture = Gesture.LEFT_CLICK
        return GestureResult(
            gesture=Gesture.LEFT_CLICK,
            cursor_x=self._last_pointer_x,
            cursor_y=self._last_pointer_y,
            confidence=0.95,
            is_triggered=pressed,
            left_down=True,
            frozen=not self._pinch_dragging,
            rewind=rewind,
        )

    def _frames_needed(self, now: float) -> int:
        is_slow = _SLOW_FRAME_SECONDS <= now - self._last_update < 0.5
        return 1 if is_slow else _GESTURE_CONFIRM_FRAMES

    def _disarm_pinch(self) -> None:
        """Drop any pinch and require an open one before the next click."""
        self._is_pinching = False
        self._pinch_armed = False
        self._pinch_dragging = False
        self._pinch_candidate_frames = 0
        self._pinch_release_frames = 0
        self._pinch_history.clear()
        self._closing_until = 0.0

    # -----------------------------------------------------------------------
    # Right click: index and middle finger up
    # -----------------------------------------------------------------------

    def _update_two_fingers(self, hand: HandData, now: float) -> Optional[GestureResult]:
        """Fire one right click per ✌️, or return None if the pose is absent."""
        if not self.is_two_fingers(hand):
            if self._two_finger_fired:
                self._settle_until = now + _SETTLE_SECONDS
            self._reset_two_fingers()
            return None

        if self._two_finger_frames == 0:
            self._two_finger_since = now
        self._two_finger_frames += 1
        result = GestureResult(
            gesture=Gesture.POINTER,
            cursor_x=self._last_pointer_x,
            cursor_y=self._last_pointer_y,
            confidence=0.85,
            frozen=True,
        )
        held_for = now - self._two_finger_since
        ready = self._two_finger_frames >= _TWO_FINGER_FRAMES or (
            self._two_finger_frames >= 2 and held_for >= _TWO_FINGER_SECONDS
        )
        if self._two_finger_fired:
            result.gesture = Gesture.RIGHT_CLICK
        elif (
            ready
            and now - self._last_open_hand_time >= _AFTER_OPEN_HAND_SECONDS
            and self._can_act(now)
        ):
            self._two_finger_fired = True
            self._emit_action(now)
            result.gesture = Gesture.RIGHT_CLICK
            result.confidence = 0.95
            result.is_triggered = True
            result.rewind = held_for + 0.10
        self._prev_gesture = result.gesture
        return result

    # -----------------------------------------------------------------------
    # Scroll: three fingers up
    # -----------------------------------------------------------------------

    def _update_scroll(self, hand: HandData, now: float) -> Optional[GestureResult]:
        """Scroll at a speed set by how far the hand is above or below its start."""
        if not self.scroll_enabled or not self.is_three_fingers(hand):
            if self._scroll_frames >= _TWO_FINGER_FRAMES:
                self._settle_until = now + _SETTLE_SECONDS
            self._scroll_frames = 0
            return None

        self._scroll_frames += 1
        self._reset_two_fingers()
        result = GestureResult(
            gesture=Gesture.POINTER,
            cursor_x=self._last_pointer_x,
            cursor_y=self._last_pointer_y,
            confidence=0.85,
            frozen=True,
        )
        height = hand.landmarks[MIDDLE_MCP][1] * hand.aspect
        if self._scroll_frames < _TWO_FINGER_FRAMES:
            return result
        if self._scroll_frames == _TWO_FINGER_FRAMES:
            self._scroll_origin_y = height
        # Lowering the fingers passes through ✌️, which must not right-click.
        self._last_open_hand_time = now

        offset = (self._scroll_origin_y - height) / self._palm_size(hand)
        speed = min(max(abs(offset) - _SCROLL_DEAD_ZONE, 0.0), _SCROLL_MAX)
        result.gesture = Gesture.SCROLL
        result.confidence = 0.95
        result.scroll_delta = math.copysign(speed, offset)
        self._prev_gesture = Gesture.SCROLL
        return result

    def _reset_two_fingers(self) -> None:
        self._two_finger_frames = 0
        self._two_finger_fired = False

    # -----------------------------------------------------------------------
    # Cooldown helpers
    # -----------------------------------------------------------------------

    def _can_act(self, now: float) -> bool:
        return (now - self._last_action_time) >= _ACTION_COOLDOWN

    def _emit_action(self, now: float) -> None:
        self._last_action_time = now

    def reset_drag(self) -> None:
        """Forget the current drag's hand and cursor anchors."""
        self._drag_start_hand = None
        self._drag_start_cursor = None
        self._drag_candidate_frames = 0

    def reset_tracking_state(self) -> None:
        """Clear gesture latches after the tracked hand has been lost."""
        self.reset_drag()
        self._open_hand_candidate_frames = 0
        self._open_hand_start_y = None
        self._open_hand_minimize_fired = False
        self._disarm_pinch()
        self._reset_two_fingers()
        self._scroll_frames = 0
        self._settle_until = 0.0

    # -----------------------------------------------------------------------
    # Pinch and two-finger shape
    # -----------------------------------------------------------------------

    @staticmethod
    def _distance(hand: HandData, a: int, b: int) -> float:
        """On-camera distance, corrected for the frame not being square."""
        p, q = hand.landmarks[a], hand.landmarks[b]
        return math.hypot(p[0] - q[0], (p[1] - q[1]) * hand.aspect)

    @classmethod
    def _palm_size(cls, hand: HandData) -> float:
        """Palm length, using its width when the hand tips toward the camera."""
        return max(
            cls._distance(hand, WRIST, MIDDLE_MCP),
            1.2 * cls._distance(hand, INDEX_MCP, PINKY_MCP),
            0.03,
        )

    @classmethod
    def pinch_ratio(cls, hand: HandData) -> float:
        """Thumb tip to index tip distance in palm lengths."""
        return cls._distance(hand, THUMB_TIP, INDEX_TIP) / cls._palm_size(hand)

    @staticmethod
    def _index_reach(hand: HandData) -> float:
        """How straight the index is: 1 is straight, about 0.4 is a fist."""
        points = hand.world or hand.landmarks
        length = sum(
            math.dist(points[a], points[b])
            for a, b in ((INDEX_MCP, INDEX_PIP), (INDEX_PIP, INDEX_DIP), (INDEX_DIP, INDEX_TIP))
        )
        return math.dist(points[INDEX_MCP], points[INDEX_TIP]) / max(length, 1e-6)

    @classmethod
    def _is_pinch_shape(cls, hand: HandData) -> bool:
        """Reject a fist, and tips that overlap on camera but are apart in depth."""
        if cls._index_reach(hand) < _INDEX_TUCKED:
            return False
        if hand.world:
            points = hand.world
            palm = max(math.dist(points[WRIST], points[MIDDLE_MCP]), 1e-6)
            return math.dist(points[THUMB_TIP], points[INDEX_TIP]) < _PINCH_WORLD_LIMIT * palm
        return True

    @classmethod
    def _finger_reach(cls, hand: HandData) -> Tuple[float, ...]:
        """How far index to pinky extend past their middle joints, at any tilt."""
        palm = cls._palm_size(hand)
        return tuple(
            (cls._distance(hand, WRIST, tip) - cls._distance(hand, WRIST, pip)) / palm
            for pip, tip in (
                (INDEX_PIP, INDEX_TIP), (MIDDLE_PIP, MIDDLE_TIP),
                (RING_PIP, RING_TIP), (PINKY_PIP, PINKY_TIP),
            )
        )

    @classmethod
    def is_two_fingers(cls, hand: HandData) -> bool:
        """Return True for index and middle up with ring and pinky folded."""
        index, middle, ring, pinky = cls._finger_reach(hand)
        return index > 0.15 and middle > 0.15 and ring < 0.05 and pinky < 0.05

    @classmethod
    def is_three_fingers(cls, hand: HandData) -> bool:
        """Return True for all but the pinky up; it tends to lift a little too."""
        index, middle, ring, pinky = cls._finger_reach(hand)
        return min(index, middle, ring) > 0.15 and pinky < 0.12

    @classmethod
    def _is_finger_folded(
        cls,
        landmarks: List[Tuple[float, float, float]],
        tip_idx: int,
        pip_idx: int,
        mcp_idx: int,
        palm_scale: float,
    ) -> bool:
        # Upright or tilted orientation check
        if landmarks[tip_idx][1] >= landmarks[pip_idx][1] - 0.02:
            return True
        # Coordinate distance checks relative to wrist and MCP
        d_tip_w = math.sqrt(
            (landmarks[tip_idx][0] - landmarks[WRIST][0]) ** 2 +
            (landmarks[tip_idx][1] - landmarks[WRIST][1]) ** 2
        )
        d_pip_w = math.sqrt(
            (landmarks[pip_idx][0] - landmarks[WRIST][0]) ** 2 +
            (landmarks[pip_idx][1] - landmarks[WRIST][1]) ** 2
        )
        d_tip_mcp = math.sqrt(
            (landmarks[tip_idx][0] - landmarks[mcp_idx][0]) ** 2 +
            (landmarks[tip_idx][1] - landmarks[mcp_idx][1]) ** 2
        )
        # A fingertip can be close to its MCP even when the finger is extended
        # (notably thumb/index pinches). Only use the MCP distance when the tip
        # is also near the PIP's distance from the wrist.
        return (
            d_tip_w <= d_pip_w
            or (
                d_tip_mcp < 0.65 * palm_scale
                and d_tip_w <= d_pip_w + 0.04 * palm_scale
            )
        )

    @classmethod
    def _check_closed_fist(
        cls,
        landmarks: List[Tuple[float, float, float]],
        palm_scale: float,
    ) -> bool:
        """Return True when all four fingers are folded and the thumb is tucked."""
        fingers_closed = all(
            cls._is_finger_folded(landmarks, tip, pip, mcp, palm_scale)
            for tip, pip, mcp in (
                (INDEX_TIP, INDEX_PIP, INDEX_MCP),
                (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
                (RING_TIP, RING_PIP, RING_MCP),
                (PINKY_TIP, PINKY_PIP, PINKY_MCP),
            )
        )
        if not fingers_closed:
            return False

        dx = landmarks[THUMB_TIP][0] - landmarks[INDEX_MCP][0]
        dy = landmarks[THUMB_TIP][1] - landmarks[INDEX_MCP][1]
        thumb_to_palm = math.sqrt(dx * dx + dy * dy)
        return thumb_to_palm <= 0.65 * palm_scale

    @staticmethod
    def _is_finger_up(
        landmarks: List[Tuple[float, float, float]],
        finger: str,
        handedness: str = "Right",
    ) -> bool:
        if finger == "thumb":
            is_up = landmarks[THUMB_TIP][1] < landmarks[THUMB_MCP][1] - 0.04
            if handedness == "Right":
                is_out = landmarks[THUMB_TIP][0] < landmarks[THUMB_IP][0]
            else:
                is_out = landmarks[THUMB_TIP][0] > landmarks[THUMB_IP][0]
            return is_up or is_out

        tip, pip = {
            "index": (INDEX_TIP, INDEX_PIP),
            "middle": (MIDDLE_TIP, MIDDLE_PIP),
            "ring": (RING_TIP, RING_PIP),
            "pinky": (PINKY_TIP, PINKY_PIP),
        }[finger]
        return landmarks[tip][1] < landmarks[pip][1]

    @classmethod
    def _get_finger_states(
        cls,
        landmarks: List[Tuple[float, float, float]],
        handedness: str = "Right",
    ) -> Tuple[bool, bool, bool, bool, bool]:
        return (
            cls._is_finger_up(landmarks, "thumb", handedness),
            cls._is_finger_up(landmarks, "index", handedness),
            cls._is_finger_up(landmarks, "middle", handedness),
            cls._is_finger_up(landmarks, "ring", handedness),
            cls._is_finger_up(landmarks, "pinky", handedness),
        )

    @staticmethod
    def _palm_scale(landmarks: List[Tuple[float, float, float]]) -> float:
        wx, wy, wz = landmarks[WRIST]
        mx, my, mz = landmarks[MIDDLE_MCP]
        return max(math.sqrt((wx - mx) ** 2 + (wy - my) ** 2 + (wz - mz) ** 2), 0.05)

    # -----------------------------------------------------------------------
    # Screen mapping
    # -----------------------------------------------------------------------

    @staticmethod
    def _pointer_point(landmarks: List[Tuple[float, float, float]]) -> Tuple[float, float]:
        """Return the aiming point: mostly the index tip, steadied by its last joint."""
        tip, dip = landmarks[INDEX_TIP], landmarks[INDEX_DIP]
        return tip[0] * 0.80 + dip[0] * 0.20, tip[1] * 0.80 + dip[1] * 0.20

    def _map_unclamped(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Map a camera position to screen pixels, continuing past the edges."""
        denom = max(1.0 - 2.0 * self.margin, 0.1)
        return (
            (norm_x - self.margin) / denom * (self.screen_width - 1),
            (norm_y - self.margin) / denom * (self.screen_height - 1),
        )

    def _map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        margin = self.margin
        denom = max(1.0 - 2.0 * margin, 0.1)
        sx = (norm_x - margin) / denom
        sy = (norm_y - margin) / denom

        sx = max(0.0, min(1.0, sx))
        sy = max(0.0, min(1.0, sy))

        return sx * (self.screen_width - 1), sy * (self.screen_height - 1)
