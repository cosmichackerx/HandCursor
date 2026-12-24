"""
Cursor smoothing filters for reducing hand-tracking jitter.

Provides a 1D Kalman filter and a CursorSmoother that pairs two filters
(one per axis) to produce stable screen coordinates from noisy hand
landmark data.  An exponential moving average (EMA) fallback is also
included for environments where the Kalman filter is too costly.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# 1-D Kalman filter
# ---------------------------------------------------------------------------

class KalmanFilter1D:
    """Minimal one-dimensional Kalman filter for scalar position tracking.

    The state is modelled as a simple position with constant-velocity
    prediction.  Tuning knobs:

    * **process_noise** (*Q*) — how much we expect the true position to
      change between frames.  Higher → more responsive, noisier.
    * **measurement_noise** (*R*) — how much sensor noise we expect.
      Higher → smoother, but more lag.
    * **estimation_error** (*P*) — initial uncertainty.  Converges
      quickly regardless of starting value.

    Parameters
    ----------
    process_noise : float
        Variance of the process model (Q).  Default ``1.0``.
    measurement_noise : float
        Variance of the measurement model (R).  Default ``15.0``.
    estimation_error : float
        Initial estimation error covariance (P₀).  Default ``1.0``.
    initial_value : float
        Seed value for the state estimate.  Default ``0.0``.
    """

    __slots__ = ("_q", "_r", "_p", "_x", "_k")

    def __init__(
        self,
        process_noise: float = 1.0,
        measurement_noise: float = 15.0,
        estimation_error: float = 1.0,
        initial_value: float = 0.0,
    ) -> None:
        self._q: float = process_noise
        self._r: float = measurement_noise
        self._p: float = estimation_error
        self._x: float = initial_value
        self._k: float = 0.0  # Kalman gain (cached for inspection)

    # -- public interface ---------------------------------------------------

    def update(self, measurement: float) -> float:
        """Feed a new measurement and return the filtered estimate.

        Parameters
        ----------
        measurement : float
            Raw (noisy) observation.

        Returns
        -------
        float
            Smoothed estimate after incorporating the measurement.
        """
        # Predict step
        self._p += self._q

        # Update step
        self._k = self._p / (self._p + self._r)
        self._x += self._k * (measurement - self._x)
        self._p *= (1.0 - self._k)

        return self._x

    def reset(self, value: float = 0.0) -> None:
        """Reset the filter state.

        Parameters
        ----------
        value : float
            New initial estimate.  Default ``0.0``.
        """
        self._x = value
        self._p = 1.0
        self._k = 0.0

    @property
    def value(self) -> float:
        """Current state estimate."""
        return self._x

    @property
    def gain(self) -> float:
        """Most recent Kalman gain (useful for diagnostics)."""
        return self._k


# ---------------------------------------------------------------------------
# Exponential Moving Average (EMA) — lightweight fallback
# ---------------------------------------------------------------------------

class ExponentialMovingAverage:
    """Simple first-order EMA filter.

    Parameters
    ----------
    alpha : float
        Smoothing factor in ``(0, 1]``.  Smaller → smoother.
        A good default for 30 fps hand tracking is ``0.35``.
    """

    __slots__ = ("_alpha", "_value", "_initialised")

    def __init__(self, alpha: float = 0.35) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._alpha: float = alpha
        self._value: float = 0.0
        self._initialised: bool = False

    def update(self, measurement: float) -> float:
        """Return the smoothed value after incorporating *measurement*."""
        if not self._initialised:
            self._value = measurement
            self._initialised = True
        else:
            self._value += self._alpha * (measurement - self._value)
        return self._value

    def reset(self, value: float = 0.0) -> None:
        """Reset the filter."""
        self._value = value
        self._initialised = False

    @property
    def value(self) -> float:
        """Current smoothed value."""
        return self._value


# ---------------------------------------------------------------------------
# 1 Euro Filter — Gold standard for HCI cursor tracking
# ---------------------------------------------------------------------------

class OneEuroFilter1D:
    """1 Euro Filter for adaptive, jitter-free cursor tracking.

    Dynamically adjusts low-pass filtering based on speed:
    - Stationary/slow movements: high smoothing to eliminate muscle tremors.
    - Quick flicks: low smoothing for instant zero-lag response.
    """

    __slots__ = ("_min_cutoff", "_beta", "_d_cutoff", "_freq", "_x_prev", "_dx_prev", "_last_time")

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
        freq: float = 30.0,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._freq = freq
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._last_time: Optional[float] = None

    def _alpha(self, cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * 3.141592653589793 * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def set_parameters(self, min_cutoff: Optional[float] = None, beta: Optional[float] = None) -> None:
        """Update filter parameters without resetting state."""
        if min_cutoff is not None:
            self._min_cutoff = min_cutoff
        if beta is not None:
            self._beta = beta

    def update(self, x: float, timestamp: Optional[float] = None) -> float:
        now = timestamp if timestamp is not None else time.perf_counter()
        if self._x_prev is None:
            self._x_prev = x
            self._last_time = now
            return x

        dt = (now - self._last_time) if self._last_time is not None else (1.0 / self._freq)
        self._last_time = now
        if dt <= 1e-4 or dt > 1.0:
            dt = 1.0 / self._freq

        # Estimate velocity
        dx = (x - self._x_prev) / dt
        edx = self._dx_prev + self._alpha(self._d_cutoff, dt) * (dx - self._dx_prev)
        self._dx_prev = edx

        # Dynamic cutoff frequency based on velocity
        cutoff = self._min_cutoff + self._beta * abs(edx)
        alpha = self._alpha(cutoff, dt)
        x_filtered = self._x_prev + alpha * (x - self._x_prev)
        self._x_prev = x_filtered
        return x_filtered

    def reset(self, value: float = 0.0) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._last_time = None

    @property
    def value(self) -> float:
        return self._x_prev if self._x_prev is not None else 0.0


# ---------------------------------------------------------------------------
# 2-D Cursor Smoother
# ---------------------------------------------------------------------------

@dataclass
class SmoothedPosition:
    """Result of a 2-D smoothing pass."""
    x: float
    y: float
    raw_x: float
    raw_y: float


class CursorSmoother:
    """Pairs two 1-D filters with a dual-threshold hysteresis lock to eliminate stationary jitter.

    Architecture:
    1. Base Filter (1 Euro Filter): Dynamically removes high-frequency camera sensor noise.
    2. Hysteresis Stationary Lock: When the hand is held still, the cursor locks rock-solid
       to an exact pixel (0 pixel flicker).
    3. Breakout Glide: When the user makes an intentional movement exceeding the breakout
       threshold, the lock disengages and glides smoothly into responsive movement with zero lag.
    4. Auto Re-Lock: When movement slows down and settles for 2+ frames, stationary lock
       re-engages, freezing the cursor motionless.
    """

    def __init__(
        self,
        process_noise: float = 1.0,
        measurement_noise: float = 15.0,
        ema_alpha: float = 0.35,
        use_ema: bool = False,
        use_kalman: bool = False,
        deadzone_pixels: float = 12.0,
        breakout_multiplier: float = 1.6,
    ) -> None:
        self._use_ema = use_ema
        self._use_kalman = use_kalman
        self.deadzone_pixels = deadzone_pixels
        self.breakout_multiplier = breakout_multiplier

        self._cur_x: Optional[float] = None
        self._cur_y: Optional[float] = None
        self._locked_x: Optional[float] = None
        self._locked_y: Optional[float] = None
        self._is_locked: bool = True
        self._stationary_frames: int = 0

        if use_ema:
            self._fx = ExponentialMovingAverage(alpha=ema_alpha)
            self._fy = ExponentialMovingAverage(alpha=ema_alpha)
        elif use_kalman:
            self._fx = KalmanFilter1D(
                process_noise=process_noise,
                measurement_noise=measurement_noise,
            )
            self._fy = KalmanFilter1D(
                process_noise=process_noise,
                measurement_noise=measurement_noise,
            )
        else:
            # Default to 1 Euro Filter tuned for low-noise tracking
            self._fx = OneEuroFilter1D(min_cutoff=0.4, beta=0.004)
            self._fy = OneEuroFilter1D(min_cutoff=0.4, beta=0.004)

    def set_smoothing(self, deadzone: Optional[float] = None, min_cutoff: Optional[float] = None) -> None:
        """Dynamically tune deadzone and cutoff frequency without dropping tracking state."""
        if deadzone is not None:
            self.deadzone_pixels = max(3.0, float(deadzone))
        if min_cutoff is not None:
            if isinstance(self._fx, OneEuroFilter1D):
                self._fx.set_parameters(min_cutoff=min_cutoff)
            if isinstance(self._fy, OneEuroFilter1D):
                self._fy.set_parameters(min_cutoff=min_cutoff)

    @property
    def is_locked(self) -> bool:
        """True when the cursor is in stationary lock (zero flicker)."""
        return self._is_locked

    def update(self, raw_x: float, raw_y: float) -> SmoothedPosition:
        """Smooth raw coordinates and enforce rock-solid stationary lock."""
        sx = self._fx.update(raw_x)
        sy = self._fy.update(raw_y)

        # Initial seed
        if self._cur_x is None:
            self._cur_x = sx
            self._cur_y = sy
            self._locked_x = sx
            self._locked_y = sy
            self._is_locked = True
            return SmoothedPosition(x=sx, y=sy, raw_x=raw_x, raw_y=raw_y)

        breakout_radius = self.deadzone_pixels * self.breakout_multiplier

        if self._is_locked:
            anchor_x = self._locked_x if self._locked_x is not None else self._cur_x
            anchor_y = self._locked_y if self._locked_y is not None else self._cur_y
            dx = sx - anchor_x
            dy = sy - anchor_y
            dist = math.hypot(dx, dy)

            if dist < breakout_radius:
                # Hand is stationary / within sensor noise bubble: 100% frozen cursor, ZERO flicker
                return SmoothedPosition(x=anchor_x, y=anchor_y, raw_x=raw_x, raw_y=raw_y)

            # Breakout threshold exceeded: user intentionally moved!
            self._is_locked = False
            self._stationary_frames = 0
            # Smoothly glide out of lock rather than snapping
            ratio = (dist - self.deadzone_pixels) / dist
            self._cur_x = anchor_x + dx * ratio
            self._cur_y = anchor_y + dy * ratio
            return SmoothedPosition(x=self._cur_x, y=self._cur_y, raw_x=raw_x, raw_y=raw_y)

        # Unlocked / moving state
        step_dx = sx - self._cur_x
        step_dy = sy - self._cur_y
        step_dist = math.hypot(step_dx, step_dy)

        # Re-lock detection: if hand speed drops below deadzone settling threshold
        if step_dist < self.deadzone_pixels * 0.45:
            self._stationary_frames += 1
            if self._stationary_frames >= 2:
                # Stationary condition verified: engage rock-solid lock
                self._is_locked = True
                self._locked_x = self._cur_x
                self._locked_y = self._cur_y
                return SmoothedPosition(x=self._locked_x, y=self._locked_y, raw_x=raw_x, raw_y=raw_y)
        else:
            self._stationary_frames = 0

        self._cur_x = sx
        self._cur_y = sy
        return SmoothedPosition(x=self._cur_x, y=self._cur_y, raw_x=raw_x, raw_y=raw_y)

    def reset(self) -> None:
        """Reset filters and lock state."""
        self._fx.reset()
        self._fy.reset()
        self._cur_x = None
        self._cur_y = None
        self._locked_x = None
        self._locked_y = None
        self._is_locked = True
        self._stationary_frames = 0
