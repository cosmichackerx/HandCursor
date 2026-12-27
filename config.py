"""Configuration management for HandCursor application.

Provides a dataclass-based configuration with sensible defaults that can
be saved to / loaded from a JSON file in the application directory.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

# The packaged app keeps its files beside its exe: the single-file build unpacks
# its code into a temporary folder that is deleted on exit.
DATA_DIR = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
_DEFAULT_CONFIG_PATH = DATA_DIR / "settings.json"


def _default_gestures() -> Dict[str, bool]:
    """Return the default gesture enable/disable map."""
    return {
        "pointer": True,
        "left_click": True,
        "right_click": True,
        "scroll": True,
        "drag": True,
        "minimize": True,
        "show_task_view": True,
        "virtual_keyboard": True,
    }


@dataclass
class AppConfig:
    """Application-wide configuration with persistence support."""

    # ── Camera ───────────────────────────────────────────────────────────
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    fps_target: int = 30

    # ── Phone as the camera ──────────────────────────────────────────────
    camera_source: str = "webcam"  # "webcam" or "phone"
    phone_mode: str = "direct"  # "direct" (Android 12+) or "app" (IP Webcam)
    phone_facing: str = "front"  # "front" or "back"
    phone_rotation: int = 0  # Degrees clockwise: 0, 90, 180 or 270

    # ── Hand tracking ────────────────────────────────────────────────────
    detection_confidence: float = 0.70
    tracking_confidence: float = 0.65
    max_hands: int = 2

    # ── Cursor ───────────────────────────────────────────────────────────
    cursor_mode: str = "trackpad"  # "trackpad" (relative) or "direct" (absolute)
    cursor_sensitivity: float = 1.6
    smoothing_factor: float = 0.4
    pinch_threshold: float = 40.0
    scroll_sensitivity: float = 5.0
    interaction_margin: float = 0.15
    click_sound: bool = False

    # ── Virtual keyboard ─────────────────────────────────────────────────
    keyboard_opacity: float = 0.85
    keyboard_raise_distance: float = 0.20  # Fraction of camera frame height
    keyboard_auto_hide_seconds: float = 2.5
    keyboard_mode: str = "touch"  # "touch" (two-hand fingertips) or "palm" (pointer + pinch)
    keyboard_click_sound: bool = True

    # ── Gestures enable / disable ────────────────────────────────────────
    gestures_enabled: Dict[str, bool] = field(default_factory=_default_gestures)

    # ── The user's own signs (AI Lab) ────────────────────────────────────
    signs_enabled: bool = True
    sign_confidence: float = 0.85  # How sure the network must be

    # ── GUI ──────────────────────────────────────────────────────────────
    show_camera_preview: bool = True
    overlay_opacity: float = 0.8
    start_minimized: bool = False
    theme: str = "dark"  # "system", "light" or "dark"
    auto_start: bool = False  # Start tracking as soon as the app opens
    minimize_to_tray: bool = True
    hotkey_enabled: bool = True

    # ── Paths (excluded from serialisation) ──────────────────────────────
    config_path: str = field(default_factory=lambda: str(_DEFAULT_CONFIG_PATH))

    # ─────────────────────────────────────────────────────────────────────
    # Persistence helpers
    # ─────────────────────────────────────────────────────────────────────

    def _serialisable_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dict (excludes non-serialisable fields)."""
        data = asdict(self)
        data.pop("config_path", None)
        return data

    def save(self) -> None:
        """Persist current configuration to *config_path* as JSON."""
        path = Path(self.config_path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(self._serialisable_dict(), indent=2, default=str),
                encoding="utf-8",
            )
            logger.info("Configuration saved to %s", path)
        except (OSError, TypeError) as exc:
            logger.error("Failed to save configuration: %s", exc)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "AppConfig":
        """Load configuration from JSON, falling back to defaults.

        Parameters
        ----------
        path:
            Optional path override. When *None* the default location next
            to this module is used.

        Returns
        -------
        AppConfig
            A fully-populated configuration instance.
        """
        config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
        if config_path.exists():
            try:
                raw: Dict[str, Any] = json.loads(
                    config_path.read_text(encoding="utf-8")
                )
                # Merge loaded gestures with defaults so new gestures are
                # never missing after an upgrade.
                default_gestures = _default_gestures()
                loaded_gestures = raw.pop("gestures_enabled", {})
                merged_gestures = {**default_gestures, **loaded_gestures}

                # A setting from another version must not discard all the rest.
                known = {item.name for item in fields(cls)} - {"config_path"}
                raw = {key: value for key, value in raw.items() if key in known}

                cfg = cls(**raw, gestures_enabled=merged_gestures)
                cfg.config_path = str(config_path)
                logger.info("Configuration loaded from %s", config_path)
                return cfg
            except (json.JSONDecodeError, TypeError, KeyError) as exc:
                logger.warning(
                    "Corrupt config at %s (%s) — using defaults", config_path, exc
                )

        cfg = cls()
        cfg.config_path = str(config_path)
        return cfg
