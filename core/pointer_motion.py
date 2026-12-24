"""Turns hand movement into cursor movement.

``trackpad`` mode works like a mouse: slow hand movement gives fine control,
fast movement crosses the screen, and the cursor stays exactly where it is while
a click freezes it. ``direct`` mode ties each hand position to a screen position.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Optional, Tuple

from core.smoothing import OneEuroFilter1D

# Gain rises from slow to fast as hand speed (screen pixels per second) grows.
_SLOW_GAIN, _FAST_GAIN = 0.45, 1.5
_SLOW_SPEED, _FAST_SPEED = 120.0, 1400.0
_HISTORY_SECONDS = 0.6
_MAX_STEP_SCREENS = 0.30  # A larger single-frame jump is a tracking error


class PointerMotion:
    """Smooths hand positions and integrates them into a cursor position."""

    def __init__(
        self,
        screen_width: int,
        screen_height: int,
        sensitivity: float = 1.0,
        smoothing: float = 0.6,
        mode: str = "trackpad",
    ) -> None:
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.sensitivity = sensitivity
        self.mode = mode
        self.is_still = True

        self._x = screen_width / 2.0
        self._y = screen_height / 2.0
        self._filter_x = OneEuroFilter1D()
        self._filter_y = OneEuroFilter1D()
        self._anchor: Optional[Tuple[float, float]] = None
        self._speed = 0.0
        self._last_time = 0.0
        self._history: Deque[Tuple[float, float, float]] = deque()
        self._slack = 0.0
        self.set_smoothing(smoothing)

    @property
    def engaged(self) -> bool:
        """True while following the hand; False after hold() or reset()."""
        return self._anchor is not None

    @property
    def position(self) -> Tuple[int, int]:
        return int(round(self._x)), int(round(self._y))

    def set_smoothing(self, amount: float) -> None:
        """Set smoothing from 0 (quickest) to 1 (steadiest)."""
        self._slack = 1.5 + 5.0 * amount
        for axis in (self._filter_x, self._filter_y):
            axis.set_parameters(min_cutoff=1.8 - 1.0 * amount, beta=0.006)

    def sync(self, x: float, y: float) -> None:
        """Adopt the real cursor position, which a physical mouse may have changed."""
        self._x, self._y = self._clamp(x, y)

    def hold(self) -> None:
        """Keep the cursor still; movement resumes from here with no jump."""
        self._anchor = None
        self._speed = 0.0
        self.is_still = True
        self._filter_x.reset()
        self._filter_y.reset()

    def reset(self) -> None:
        """Forget the hand entirely, for example after losing it."""
        self.hold()
        self._history.clear()

    def update(self, hand_x: float, hand_y: float, now: float) -> Tuple[int, int]:
        """Feed one hand position in screen pixels and return the cursor position."""
        if self._anchor is not None:
            step = math.dist((hand_x, hand_y), (self._filter_x.value, self._filter_y.value))
            if self.mode == "trackpad" and step > _MAX_STEP_SCREENS * self.screen_width:
                self.hold()

        x = self._filter_x.update(hand_x, now)
        y = self._filter_y.update(hand_y, now)

        if self._anchor is None:
            self._anchor = (x, y)
            if self.mode == "direct":
                self.is_still = False
                self._place_direct()
        else:
            self._follow(x, y, max(now - self._last_time, 1e-3))

        self._last_time = now
        self._history.append((now, self._x, self._y))
        while now - self._history[0][0] > _HISTORY_SECONDS:
            self._history.popleft()
        return self.position

    def rewind(self, seconds: float, now: float) -> Optional[Tuple[int, int]]:
        """Go back to before a click started to form; None if nothing moved since."""
        target = now - seconds
        self.hold()
        if not self._history or self._history[-1][0] <= target:
            return None
        _, self._x, self._y = self._history[0]
        for when, x, y in self._history:
            if when > target:
                break
            self._x, self._y = x, y
        return self.position

    def _follow(self, x: float, y: float, dt: float) -> None:
        # The anchor trails the hand on a short leash. Jitter inside the leash
        # moves nothing, and real movement starts without a jump.
        dx, dy = x - self._anchor[0], y - self._anchor[1]
        distance = math.hypot(dx, dy)
        pull = max(0.0, distance - self._slack)
        self.is_still = pull == 0.0
        self._speed += 0.5 * (pull / dt - self._speed)
        if pull == 0.0:
            return

        dx, dy = dx * pull / distance, dy * pull / distance
        self._anchor = (self._anchor[0] + dx, self._anchor[1] + dy)
        if self.mode == "direct":
            self._place_direct()
            return
        blend = max(0.0, min(1.0, (self._speed - _SLOW_SPEED) / (_FAST_SPEED - _SLOW_SPEED)))
        gain = self.sensitivity * (_SLOW_GAIN + (_FAST_GAIN - _SLOW_GAIN) * blend)
        self._x, self._y = self._clamp(self._x + dx * gain, self._y + dy * gain)

    def _place_direct(self) -> None:
        middle_x, middle_y = self.screen_width / 2.0, self.screen_height / 2.0
        self._x, self._y = self._clamp(
            middle_x + (self._anchor[0] - middle_x) * self.sensitivity,
            middle_y + (self._anchor[1] - middle_y) * self.sensitivity,
        )

    def _clamp(self, x: float, y: float) -> Tuple[float, float]:
        return (
            max(0.0, min(self.screen_width - 1.0, x)),
            max(0.0, min(self.screen_height - 1.0, y)),
        )
