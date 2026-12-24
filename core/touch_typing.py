"""
Two-hand fingertip typing for the virtual keyboard.

Every fingertip is projected onto the keyboard. A press is a quick bend of one
finger, measured as that finger shortening relative to the palm, so moving the
whole hand never types. The thresholds are learned in the simulated typing world
(``scripts/learn_touch_typing.py``) and stored in ``assets/touch_tuning.json``.
"""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Deque, List, Optional, Sequence, Tuple

from core.hand_tracker import HandData

logger = logging.getLogger(__name__)

TUNING_PATH = Path(__file__).resolve().parent.parent / "assets" / "touch_tuning.json"

_WRIST = 0
_THUMB_TIP = 4
_MIDDLE_MCP = 9
_FINGERS: Tuple[Tuple[int, int], ...] = ((8, 7), (12, 11), (16, 15), (20, 19))  # (tip, dip)
_PALM_POINTS = (0, 5, 9, 13, 17)
_INDEX_FINGER = 0
_INDEX_TIP = 8

# Fingertips move inside this part of the camera frame. The right hand stays
# right of the left because the preview is mirrored. The lower limit leaves the
# wrist inside the frame, since the tracker rejects a partly visible hand.
TOUCH_LEFT = 0.10
TOUCH_RIGHT = 0.90
TOUCH_TOP = 0.10
TOUCH_BOTTOM = 0.55

_MATCH_DISTANCE = 0.30
_HAND_LOST_SECONDS = 0.30
_READY_DELAY_SECONDS = 0.25
_REPEAT_DELAY_SECONDS = 0.55
_REPEAT_INTERVAL_SECONDS = 0.12
_PINCH_CLOSE_RATIO = 0.30
_PINCH_OPEN_RATIO = 0.45
_THUMB_NEAR_RATIO = 0.65  # Index bends during a pinch; that is not a key tap
_BENT_REST_SECONDS = 0.8  # A finger staying bent this long has a new rest length
_FRESH_SHARE = 0.8  # Share of tap_drop that must be recent, so slow curls never tap
_PALM_SIZE_RATE = 0.2
# Below about 25 FPS a quick tap often shows in one frame, so a second frame of
# confirmation would reject real taps (measured in the virtual world).
_SLOW_GAP_SECONDS = 0.04

KeyPosition = Tuple[int, int]
KeyLookup = Callable[[float, float], Optional[KeyPosition]]
RepeatCheck = Callable[[KeyPosition], bool]


@dataclass(frozen=True, slots=True)
class TouchParams:
    """Tap-detection settings, learned in the virtual world."""
    tap_drop: float = 0.18         # Palm widths a fingertip must drop to count as a tap
    confirm_ratio: float = 0.5     # Share of tap_drop the frame before must have reached
    onset_seconds: float = 0.30    # A bend taking longer than this is not a tap
    settle_fraction: float = 0.40  # Within this share of tap_drop the finger is at rest
    rest_rate: float = 0.15        # How fast rest length follows, per 30 FPS frame
    rearm_fraction: float = 0.50   # Below this share of tap_drop it can tap again
    near_miss_ratio: float = 0.65  # Other fingers this close to tapping are coupling
    whole_hand_fingers: int = 3    # This many bending together is a fist, not a tap
    tip_smoothing: float = 0.75

    @classmethod
    def load(cls, path: Path = TUNING_PATH) -> "TouchParams":
        """Return the learned settings, or the defaults if there are none."""
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))["params"]
            known = {item.name for item in fields(cls)}
            return cls(**{key: value for key, value in stored.items() if key in known})
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring touch tuning at %s (%s)", path, exc)
            return cls()

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GhostHand:
    """One hand as drawn on the keyboard, in key units."""
    points: Tuple[Tuple[float, float], ...]
    pressures: Tuple[float, ...]  # 0 at rest, 1 at the moment of a tap
    is_left: bool


@dataclass(slots=True)
class TouchFrame:
    """What the fingers did during one camera frame."""
    presses: List[KeyPosition] = field(default_factory=list)
    spaces: int = 0
    hover: Tuple[KeyPosition, ...] = ()
    held: Tuple[KeyPosition, ...] = ()  # Keys a finger is keeping pressed
    ghosts: Tuple[GhostHand, ...] = ()


def frame_to_touch(x: float, y: float) -> Tuple[float, float]:
    """Convert a camera position to a 0-1 keyboard position (unclamped)."""
    return (
        (x - TOUCH_LEFT) / (TOUCH_RIGHT - TOUCH_LEFT),
        (y - TOUCH_TOP) / (TOUCH_BOTTOM - TOUCH_TOP),
    )


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class _Finger:
    """Learn one finger's rest length and spot quick bends away from it."""

    __slots__ = (
        "rest", "armed", "bent_since", "hover", "held_key", "next_repeat", "last_drop", "recent",
    )

    def __init__(self) -> None:
        self.rest: Optional[float] = None
        self.armed = True
        self.bent_since: Optional[float] = None
        self.hover = (0.0, 0.0)  # Where the finger was last time it was at rest
        self.held_key: Optional[KeyPosition] = None
        self.next_repeat = 0.0
        self.last_drop = 0.0
        self.recent: Deque[Tuple[float, float]] = deque()

    def observe(
        self,
        now: float,
        length: float,
        position: Tuple[float, float],
        rate: float,
        params: "TouchParams",
    ) -> float:
        """Record one sample and return the drop from rest (0 = fully extended)."""
        if self.rest is None:
            self.rest = length
            self.hover = position
        drop = self.rest - length

        if drop < params.tap_drop * params.settle_fraction:
            self.rest += rate * (length - self.rest)
            self.bent_since = None
            self.hover = position
        elif self.bent_since is None:
            self.bent_since = now
        elif self.held_key is None and now - self.bent_since > _BENT_REST_SECONDS:
            # A slow curl, or a hand turning: this is simply the new rest.
            self.rest = length
            self.bent_since = None
            self.hover = position
            self.armed = True
            drop = 0.0
        self.last_drop = max(0.0, drop)
        self.recent.append((now, self.last_drop))
        while now - self.recent[0][0] > params.onset_seconds:
            self.recent.popleft()
        return self.last_drop

    def is_fresh_bend(self, params: "TouchParams") -> bool:
        """Return True if most of the drop happened within the onset window."""
        lowest = min(drop for _time, drop in self.recent)
        return self.last_drop - lowest >= params.tap_drop * _FRESH_SHARE

class _TrackedHand:
    """Per-hand state that survives between frames."""

    def __init__(self, now: float, palm: Tuple[float, float], is_left: bool) -> None:
        self.palm = palm
        self.is_left = is_left
        self.last_seen = now
        self.ready_at = now + _READY_DELAY_SECONDS
        self.points: Optional[List[Tuple[float, float]]] = None
        self.palm_size: Optional[float] = None
        self.fingers = [_Finger() for _ in _FINGERS]
        self.pinching = False
        self.pressures: Tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)


def _palm_of(hand: HandData) -> Tuple[float, float]:
    wrist, middle = hand.landmarks[_WRIST], hand.landmarks[_MIDDLE_MCP]
    return (wrist[0] + middle[0]) / 2, (wrist[1] + middle[1]) / 2


class TouchTracker:
    """Follow up to two hands and report taps, pinches and hovered keys."""

    def __init__(self, params: Optional[TouchParams] = None) -> None:
        self.params = params or TouchParams()
        self._hands: List[_TrackedHand] = []

    def reset(self) -> None:
        """Forget all hands."""
        self._hands.clear()

    def update(
        self,
        hands: Sequence[HandData],
        now: float,
        key_at: KeyLookup,
        is_repeatable: RepeatCheck = lambda _position: False,
    ) -> TouchFrame:
        """Process one camera frame."""
        frame = TouchFrame()
        self._hands = [h for h in self._hands if now - h.last_seen <= _HAND_LOST_SECONDS]
        for tracked, hand in self._match(hands, now):
            self._update_hand(tracked, hand, now, key_at, is_repeatable, frame)

        hover: List[KeyPosition] = []
        ghosts: List[GhostHand] = []
        for tracked in sorted(self._hands, key=lambda item: item.palm[0]):
            if tracked.points is None:
                continue
            ghosts.append(GhostHand(tuple(tracked.points), tracked.pressures, tracked.is_left))
            for tip, _dip in _FINGERS:
                key = key_at(*tracked.points[tip])
                if key is not None and key not in hover:
                    hover.append(key)
        frame.hover = tuple(hover)
        frame.held = tuple(
            finger.held_key
            for tracked in self._hands
            for finger in tracked.fingers
            if finger.held_key is not None
        )
        frame.ghosts = tuple(ghosts)
        return frame

    # ── Internals ────────────────────────────────────────────────────────

    def _match(
        self,
        hands: Sequence[HandData],
        now: float,
    ) -> List[Tuple[_TrackedHand, HandData]]:
        """Pair detections with known hands, since detection order can swap."""
        remaining = list(self._hands)
        pairs: List[Tuple[_TrackedHand, HandData]] = []
        for hand in hands[:2]:
            palm = _palm_of(hand)
            nearest = min(remaining, key=lambda h: _distance(h.palm, palm), default=None)
            if nearest is not None and _distance(nearest.palm, palm) <= _MATCH_DISTANCE:
                remaining.remove(nearest)
                pairs.append((nearest, hand))
            elif len(self._hands) < 2:
                tracked = _TrackedHand(now, palm, is_left=palm[0] < 0.5)
                self._hands.append(tracked)
                pairs.append((tracked, hand))
        return pairs

    def _update_hand(
        self,
        tracked: _TrackedHand,
        hand: HandData,
        now: float,
        key_at: KeyLookup,
        is_repeatable: RepeatCheck,
        frame: TouchFrame,
    ) -> None:
        params = self.params
        landmarks = hand.landmarks
        gap = now - tracked.last_seen
        tracked.last_seen = now
        tracked.palm = _palm_of(hand)

        # Smoothing is defined per 30 FPS frame so a slow webcam does not lag.
        alpha = 1.0 - (1.0 - params.tip_smoothing) ** (min(gap, 0.5) * 30.0)
        raw = [frame_to_touch(x, y) for x, y, _z in landmarks]
        if tracked.points is None:
            tracked.points = raw
        else:
            tracked.points = [
                (old[0] + alpha * (new[0] - old[0]), old[1] + alpha * (new[1] - old[1]))
                for old, new in zip(tracked.points, raw)
            ]

        palm_now = max(_distance(landmarks[_WRIST], landmarks[_MIDDLE_MCP]), 0.05)
        if tracked.palm_size is None:
            tracked.palm_size = palm_now
        tracked.palm_size += _PALM_SIZE_RATE * (palm_now - tracked.palm_size)
        palm_size = tracked.palm_size

        rate = 1.0 - (1.0 - params.rest_rate) ** (min(gap, 0.5) * 30.0)
        drops: List[float] = []
        # Measuring from the palm centre rather than one knuckle averages away
        # most of the reference point's noise.
        centre = (
            sum(landmarks[i][0] for i in _PALM_POINTS) / len(_PALM_POINTS),
            sum(landmarks[i][1] for i in _PALM_POINTS) / len(_PALM_POINTS),
        )
        previous = [finger.last_drop for finger in tracked.fingers]
        for finger, (tip, dip) in zip(tracked.fingers, _FINGERS):
            length = (
                _distance(landmarks[tip], centre) + _distance(landmarks[dip], centre)
            ) / (2.0 * palm_size)
            drops.append(finger.observe(now, length, tracked.points[tip], rate, params))
        tracked.pressures = tuple(min(1.0, drop / params.tap_drop) for drop in drops)
        pinch = _distance(landmarks[_THUMB_TIP], landmarks[_INDEX_TIP]) / palm_size
        if tracked.pinching:
            tracked.pinching = pinch < _PINCH_OPEN_RATIO
        elif pinch <= _PINCH_CLOSE_RATIO and now >= tracked.ready_at:
            tracked.pinching = True
            frame.spaces += 1

        self._rearm_fingers(tracked, drops, now, is_repeatable, frame)
        if now < tracked.ready_at:
            return

        # A finger holding a key is not part of a new tap or a closing fist.
        tapping = [
            i for i, drop in enumerate(drops)
            if drop >= params.tap_drop and tracked.fingers[i].held_key is None
        ]
        if len(tapping) >= params.whole_hand_fingers:
            for index in tapping:
                self._disarm(tracked.fingers[index])
            return

        candidates = [
            i for i in tapping
            if tracked.fingers[i].armed
            and tracked.fingers[i].is_fresh_bend(params)
            # A real bend builds over frames; a noise spike appears from nothing.
            and (gap >= _SLOW_GAP_SECONDS or previous[i] >= params.tap_drop * params.confirm_ratio)
        ]
        if pinch < _THUMB_NEAR_RATIO:
            candidates = [i for i in candidates if i != _INDEX_FINGER]
        if not candidates:
            return

        winner = max(candidates, key=lambda i: drops[i])
        near_miss = params.tap_drop * params.near_miss_ratio
        for index, drop in enumerate(drops):
            if index != winner and drop >= near_miss and tracked.fingers[index].armed:
                self._disarm(tracked.fingers[index])

        finger = tracked.fingers[winner]
        key = key_at(*finger.hover)  # Where it was before it bent
        self._disarm(finger)
        if key is not None:
            frame.presses.append(key)
            finger.held_key = key
            finger.next_repeat = now + _REPEAT_DELAY_SECONDS

    @staticmethod
    def _disarm(finger: _Finger) -> None:
        finger.armed = False
        finger.held_key = None

    def _rearm_fingers(
        self,
        tracked: _TrackedHand,
        drops: Sequence[float],
        now: float,
        is_repeatable: RepeatCheck,
        frame: TouchFrame,
    ) -> None:
        recovered = self.params.tap_drop * self.params.rearm_fraction
        for finger, drop in zip(tracked.fingers, drops):
            if finger.armed:
                continue
            if drop <= recovered:
                finger.armed = True
                finger.held_key = None
                continue
            key = finger.held_key
            if key is not None and now >= finger.next_repeat:
                finger.next_repeat = now + _REPEAT_INTERVAL_SECONDS
                if is_repeatable(key):
                    frame.presses.append(key)
