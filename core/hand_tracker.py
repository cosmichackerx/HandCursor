"""
MediaPipe hand-tracking wrapper using the modern MediaPipe Tasks API.

Provides structured HandData containing normalized (x, y, z) and pixel coordinates,
along with custom high-contrast landmark rendering.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import core as mp_core
from mediapipe.tasks.python import vision

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "assets" / "hand_landmarker.task"

# Tracking one hand in video mode skips palm detection and runs almost twice as
# fast. A full two-hand search every few frames still finds a second hand.
_SECOND_HAND_PROBE_FRAMES = 10
_TWO_HAND_HOLD_SECONDS = 1.0

# Hand landmark connection pairs for drawing
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (9, 10), (10, 11), (11, 12),
    # Ring
    (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm knuckles
    (5, 9), (9, 13), (13, 17),
]


@dataclass(slots=True)
class HandData:
    """Structured result for a single detected hand."""
    landmarks: List[Tuple[float, float, float]]
    handedness: str
    landmark_pixels: List[Tuple[int, int]]
    confidence: float = 0.0
    aspect: float = 1.0  # Frame height / width; landmarks are normalized per axis
    world: Optional[List[Tuple[float, float, float]]] = None  # Metres, true 3D shape


class HandTracker:
    """Efficient MediaPipe HandLandmarker wrapper for real-time tracking.

    Features:
    * Closest-hand depth isolation: filters out background people & distant false detections.
    * Sticky temporal hand tracking: maintains unbroken lock on the active user's hand.
    * Adaptive contrast lifting for low-light & backlit laptop webcam feeds.
    """

    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.80,
        tracking_confidence: float = 0.75,
        model_path: Optional[str | Path] = None,
    ) -> None:
        path = Path(model_path) if model_path else _DEFAULT_MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(f"MediaPipe hand model not found at {path}")

        # Higher confidence reduces false detections in cluttered scenes.
        safe_det = min(max(float(detection_confidence), 0.10), 0.95)
        safe_trk = min(max(float(tracking_confidence), 0.10), 0.95)

        opts = vision.HandLandmarkerOptions(
            base_options=mp_core.base_options.BaseOptions(model_asset_path=str(path)),
            num_hands=max(1, int(max_hands)),
            min_hand_detection_confidence=safe_det,
            min_hand_presence_confidence=safe_det,
            min_tracking_confidence=safe_trk,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        self._max_hands = max(1, int(max_hands))
        # Set while one hand is clicking or dragging: skips the slow search for
        # a second hand, which would stutter the movement.
        self.single_hand_only = False
        self._fast_landmarker = None
        self._frame_number = 0
        self._video_ms = 0
        self._two_hands_until = 0.0
        try:
            self._fast_landmarker = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp_core.base_options.BaseOptions(model_asset_path=str(path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=1,
                    min_hand_detection_confidence=safe_det,
                    min_hand_presence_confidence=safe_det,
                    min_tracking_confidence=safe_trk,
                )
            )
        except (RuntimeError, ValueError, OSError):
            logger.exception("Fast tracking is unavailable; using full detection.")
        # MediaPipe exposes handedness confidence per hand, not a separate
        # detection score, so use a conservative fixed cutoff for that signal.
        self._min_candidate_confidence = 0.60

        # Sticky tracking state
        self._tracked_centroid: Optional[Tuple[float, float]] = None
        self._tracked_area: float = 0.0
        self._tracked_palm_scale: float = 0.0
        self._last_tracked_time: float = 0.0
        self._pending_centroid: Optional[Tuple[float, float]] = None
        self._pending_frames = 0

    def process(self, frame: np.ndarray, auto_enhance: bool = True) -> List[HandData]:
        """Detect hands, isolate the closest/active hand, and discard background noise."""
        if not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)

        h, w, _ = frame.shape

        # Adaptive enhancement for backlit rooms and dim laptop webcams
        input_frame = frame
        if auto_enhance:
            mean_b = float(np.mean(frame[::8, ::8]))
            if mean_b < 75.0:
                # Avoid amplifying fabric texture and sensor noise in dim rooms.
                input_frame = cv2.convertScaleAbs(frame, alpha=1.15, beta=8)

        rgb = cv2.cvtColor(input_frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detect(mp_img)

        if not result.hand_landmarks:
            if time.perf_counter() - self._last_tracked_time > 0.6:
                self._tracked_centroid = None
            return []

        world_hands = getattr(result, "hand_world_landmarks", None) or []
        raw_candidates: List[HandData] = []
        for idx, lms in enumerate(result.hand_landmarks):
            landmarks = [(lm.x, lm.y, lm.z) for lm in lms]
            pixels = [(int(lm.x * w), int(lm.y * h)) for lm in lms]

            handedness = "Right"
            conf = 0.9
            if idx < len(result.handedness) and result.handedness[idx]:
                cat = result.handedness[idx][0]
                handedness = cat.category_name
                conf = cat.score

            raw_candidates.append(
                HandData(
                    landmarks=landmarks,
                    handedness=handedness,
                    landmark_pixels=pixels,
                    confidence=conf,
                    aspect=h / w,
                    world=(
                        [(p.x, p.y, p.z) for p in world_hands[idx]]
                        if idx < len(world_hands) else None
                    ),
                )
            )

        # ── Closest Hand & Sticky Isolation ─────────────────────────────
        now = time.perf_counter()
        has_recent_track = (
            self._tracked_centroid is not None
            and now - self._last_tracked_time < 0.6
        )
        valid_candidates = []
        for h_data in raw_candidates:
            # Pinching and closing the hand foreshorten fingers and confuse the
            # left/right score, so a hand already being followed is judged less
            # strictly. Otherwise it would vanish in the middle of a click.
            is_followed = has_recent_track and self._is_near_track(h_data.landmarks)
            if not is_followed and h_data.confidence < self._min_candidate_confidence:
                continue
            if not self._is_plausible_hand(h_data.landmarks, strict=not is_followed):
                continue
            xs = [lm[0] for lm in h_data.landmarks]
            ys = [lm[1] for lm in h_data.landmarks]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            bbox_area = (max_x - min_x) * (max_y - min_y)
            dx = h_data.landmarks[0][0] - h_data.landmarks[9][0]
            dy = h_data.landmarks[0][1] - h_data.landmarks[9][1]
            palm_scale = (dx * dx + dy * dy) ** 0.5
            centroid = (
                (h_data.landmarks[0][0] + h_data.landmarks[9][0]) / 2.0,
                (h_data.landmarks[0][1] + h_data.landmarks[9][1]) / 2.0,
            )

            # Reject tiny background clutter and hand-like fabric folds.
            leniency = 0.5 if is_followed else 1.0
            if palm_scale < 0.09 * leniency or bbox_area < 0.015 * leniency:
                continue

            valid_candidates.append({
                "data": h_data,
                "bbox_area": bbox_area,
                "palm_scale": palm_scale,
                "centroid": centroid,
            })

        if not valid_candidates:
            if time.perf_counter() - self._last_tracked_time > 0.6:
                self._tracked_centroid = None
                self._pending_centroid = None
                self._pending_frames = 0
            return []

        def score_candidate(cand) -> float:
            area = cand["bbox_area"]
            scale = cand["palm_scale"]
            cx, cy = cand["centroid"]

            # If user had an active hand tracked recently (< 0.6s), stick to it
            if has_recent_track:
                dist_to_last = ((cx - self._tracked_centroid[0]) ** 2 + (cy - self._tracked_centroid[1]) ** 2) ** 0.5
                return (area * 2.5) + (scale * 1.5) - (dist_to_last * 2.0)
            else:
                # Pick the closest human hand to the camera (largest scale/area in foreground)
                return (area * 2.5) + (scale * 2.0)

        valid_candidates.sort(key=score_candidate, reverse=True)
        best = valid_candidates[0]

        cx, cy = best["centroid"]
        if has_recent_track:
            max_jump = max(0.18, self._tracked_palm_scale * 1.5)
            jump = ((cx - self._tracked_centroid[0]) ** 2 + (cy - self._tracked_centroid[1]) ** 2) ** 0.5
            if jump > max_jump:
                pending = self._pending_centroid
                if pending is None:
                    self._pending_centroid = (cx, cy)
                    self._pending_frames = 1
                    return []
                pending_jump = ((cx - pending[0]) ** 2 + (cy - pending[1]) ** 2) ** 0.5
                if pending_jump > max(0.12, best["palm_scale"]):
                    self._pending_centroid = (cx, cy)
                    self._pending_frames = 1
                    return []
                self._pending_frames += 1
                if self._pending_frames < 2:
                    return []
                self._tracked_centroid = None
                has_recent_track = False
        else:
            if self._pending_centroid is None:
                self._pending_centroid = (cx, cy)
                self._pending_frames = 1
                return []
            pending_jump = ((cx - self._pending_centroid[0]) ** 2 + (cy - self._pending_centroid[1]) ** 2) ** 0.5
            if pending_jump > max(0.12, best["palm_scale"]):
                self._pending_centroid = (cx, cy)
                self._pending_frames = 1
                return []
            self._pending_frames += 1
            if self._pending_frames < 2:
                return []
        self._pending_centroid = None
        self._pending_frames = 0

        # Update sticky tracking
        self._tracked_centroid = best["centroid"]
        self._tracked_area = best["bbox_area"]
        self._tracked_palm_scale = best["palm_scale"]
        self._last_tracked_time = now

        selected = [best["data"]]
        selected.extend(
            candidate["data"]
            for candidate in valid_candidates
            if candidate is not best
        )
        return selected[:self._max_hands]

    def _detect(self, image: mp.Image):
        """Use the fast tracker unless a second hand is, or may be, in view."""
        fast = getattr(self, "_fast_landmarker", None)
        if fast is None or self._max_hands < 2:
            return self._landmarker.detect(image)

        self._frame_number += 1
        now = time.perf_counter()
        is_probe = self._frame_number % _SECOND_HAND_PROBE_FRAMES == 0
        if not self.single_hand_only and (is_probe or now < self._two_hands_until):
            result = self._landmarker.detect(image)
            if len(result.hand_landmarks) >= 2:
                self._two_hands_until = now + _TWO_HAND_HOLD_SECONDS
            return result

        self._video_ms = max(self._video_ms + 1, int(now * 1000))
        return fast.detect_for_video(image, self._video_ms)

    def _is_near_track(self, landmarks: List[Tuple[float, float, float]]) -> bool:
        x = (landmarks[0][0] + landmarks[9][0]) / 2.0 - self._tracked_centroid[0]
        y = (landmarks[0][1] + landmarks[9][1]) / 2.0 - self._tracked_centroid[1]
        return (x * x + y * y) ** 0.5 <= max(0.18, self._tracked_palm_scale * 1.5)

    @staticmethod
    def _is_plausible_hand(
        landmarks: List[Tuple[float, float, float]],
        strict: bool = True,
    ) -> bool:
        """Reject degenerate or anatomically implausible landmark predictions."""
        if len(landmarks) != 21:
            return False
        if any(
            not (-0.05 <= x <= 1.05 and -0.05 <= y <= 1.05)
            for x, y, _ in landmarks
        ):
            return False

        wrist, middle_mcp = landmarks[0], landmarks[9]
        palm_scale = ((wrist[0] - middle_mcp[0]) ** 2 + (wrist[1] - middle_mcp[1]) ** 2) ** 0.5
        if palm_scale < 0.04:
            return False

        for mcp, pip, dip, tip in (
            (5, 6, 7, 8),
            (9, 10, 11, 12),
            (13, 14, 15, 16),
            (17, 18, 19, 20),
        ):
            chain = (mcp, pip, dip, tip)
            for start, end in zip(chain, chain[1:]):
                a, b = landmarks[start], landmarks[end]
                segment = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
                shortest = 0.035 * palm_scale if strict else 0.0
                longest = (1.2 if strict else 1.8) * palm_scale
                if not shortest <= segment <= longest:
                    return False
        return True

    def draw_landmarks(
        self,
        frame: np.ndarray,
        hand_data: HandData,
        color: Tuple[int, int, int] = (0, 212, 170),
        thickness: int = 2,
        circle_radius: int = 4,
        is_pinching: bool = False,
    ) -> np.ndarray:
        """Draw hand skeletal connections and landmarks onto frame in-place."""
        pxs = hand_data.landmark_pixels
        if not pxs:
            return frame

        # Draw connection bones
        for start, end in HAND_CONNECTIONS:
            if start < len(pxs) and end < len(pxs):
                cv2.line(frame, pxs[start], pxs[end], (20, 180, 140), thickness, cv2.LINE_AA)

        # Draw dynamic pinch indicator line between thumb tip (4) and index tip (8)
        if len(pxs) > 8:
            pinch_col = (0, 255, 120) if is_pinching else (100, 180, 240)
            pinch_thk = 3 if is_pinching else 1
            cv2.line(frame, pxs[4], pxs[8], pinch_col, pinch_thk, cv2.LINE_AA)

        # Draw landmark joints
        for i, (px, py) in enumerate(pxs):
            if i == 8:  # Index tip (Primary cursor tracker)
                cv2.circle(frame, (px, py), circle_radius + 5, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(frame, (px, py), circle_radius + 2, (0, 220, 255), -1, cv2.LINE_AA)
            elif i in (4, 12, 16, 20):  # Other fingertips
                cv2.circle(frame, (px, py), circle_radius + 2, (0, 255, 200), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (px, py), circle_radius, color, -1, cv2.LINE_AA)

        return frame

    def close(self) -> None:
        """Release MediaPipe resources."""
        if hasattr(self, "_landmarker") and self._landmarker:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None
        fast = getattr(self, "_fast_landmarker", None)
        if fast is not None:
            try:
                fast.close()
            except Exception:
                pass
            self._fast_landmarker = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *args) -> None:
        self.close()
