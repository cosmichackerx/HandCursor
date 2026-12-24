"""
Flicker and Jitter Diagnostics Logger for HandCursor.

Tracks raw hand-landmark screen coordinates vs smoothed/locked cursor outputs,
measures micro-jitter, peak-to-peak amplitude, and standard deviation, and
exports detailed JSON reports to verify stationary stability.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional


@dataclass
class FrameSample:
    timestamp: float
    raw_x: float
    raw_y: float
    out_x: int
    out_y: int
    is_locked: bool


class FlickerLogger:
    """Diagnostic logger that records and verifies zero stationary cursor flicker."""

    def __init__(self, max_samples: int = 300, report_dir: Optional[Path] = None) -> None:
        self.max_samples = max_samples
        self.report_dir = report_dir or (Path(__file__).resolve().parent.parent / "diagnostics")
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.report_path = self.report_dir / "flicker_report.json"
        self._samples: Deque[FrameSample] = deque(maxlen=max_samples)

    def record(self, raw_x: float, raw_y: float, out_x: int, out_y: int, is_locked: bool) -> None:
        """Record a single frame sample."""
        now = time.time()
        self._samples.append(
            FrameSample(
                timestamp=round(now, 4),
                raw_x=round(raw_x, 2),
                raw_y=round(raw_y, 2),
                out_x=int(out_x),
                out_y=int(out_y),
                is_locked=bool(is_locked),
            )
        )

    def compute_metrics(self) -> Dict[str, Any]:
        """Compute statistical jitter reduction metrics over recent samples."""
        if not self._samples:
            return {
                "sample_count": 0,
                "status": "No samples recorded yet",
            }

        samples = list(self._samples)
        n = len(samples)

        raw_xs = [s.raw_x for s in samples]
        raw_ys = [s.raw_y for s in samples]
        out_xs = [s.out_x for s in samples]
        out_ys = [s.out_y for s in samples]
        locked_count = sum(1 for s in samples if s.is_locked)

        raw_mean_x = sum(raw_xs) / n
        raw_mean_y = sum(raw_ys) / n
        out_mean_x = sum(out_xs) / n
        out_mean_y = sum(out_ys) / n

        raw_var_x = sum((x - raw_mean_x) ** 2 for x in raw_xs) / n
        raw_var_y = sum((y - raw_mean_y) ** 2 for y in raw_ys) / n
        out_var_x = sum((x - out_mean_x) ** 2 for x in out_xs) / n
        out_var_y = sum((y - out_mean_y) ** 2 for y in out_ys) / n

        raw_std_x = math.sqrt(raw_var_x)
        raw_std_y = math.sqrt(raw_var_y)
        out_std_x = math.sqrt(out_var_x)
        out_std_y = math.sqrt(out_var_y)

        raw_ptp_x = max(raw_xs) - min(raw_xs)
        raw_ptp_y = max(raw_ys) - min(raw_ys)
        out_ptp_x = max(out_xs) - min(out_xs)
        out_ptp_y = max(out_ys) - min(out_ys)

        raw_ptp_total = math.hypot(raw_ptp_x, raw_ptp_y)
        out_ptp_total = math.hypot(out_ptp_x, out_ptp_y)

        jitter_reduction = (
            ((raw_ptp_total - out_ptp_total) / raw_ptp_total * 100.0)
            if raw_ptp_total > 0
            else 100.0
        )

        return {
            "sample_count": n,
            "locked_frames": locked_count,
            "locked_percentage": round((locked_count / n) * 100.0, 1),
            "raw_input_metrics": {
                "mean": [round(raw_mean_x, 1), round(raw_mean_y, 1)],
                "std_deviation_px": [round(raw_std_x, 2), round(raw_std_y, 2)],
                "peak_to_peak_jitter_px": [round(raw_ptp_x, 1), round(raw_ptp_y, 1)],
                "total_spatial_jitter_px": round(raw_ptp_total, 1),
            },
            "cursor_output_metrics": {
                "mean": [round(out_mean_x, 1), round(out_mean_y, 1)],
                "std_deviation_px": [round(out_std_x, 2), round(out_std_y, 2)],
                "peak_to_peak_jitter_px": [round(out_ptp_x, 1), round(out_ptp_y, 1)],
                "total_spatial_jitter_px": round(out_ptp_total, 1),
            },
            "jitter_suppression_efficiency": f"{max(0.0, jitter_reduction):.1f}%",
            "is_stationary_stable": bool(out_std_x < 1.0 and out_std_y < 1.0),
        }

    def save_report(self, filepath: Optional[Path] = None) -> Path:
        """Write current diagnostics and recent frames to JSON file."""
        target = filepath or self.report_path
        metrics = self.compute_metrics()
        recent = [asdict(s) for s in list(self._samples)[-50:]]

        report_data = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "description": "HandCursor Stationary Jitter & Flicker Analysis Report",
            "summary": metrics,
            "recent_samples": recent,
        }

        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        return target
