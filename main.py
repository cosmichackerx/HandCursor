"""
HandCursor - Real-time Hand Gesture Cursor Control System
Entry point for launching the desktop application.
"""

from __future__ import annotations

import faulthandler
import logging
import sys
from pathlib import Path

# Add project root to sys.path so modules import reliably
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import DATA_DIR, AppConfig
from gui.app import HandCursorApp


def setup_logging() -> None:
    """Configure console logging."""
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            # The packaged app has no console to write to.
            logging.StreamHandler(sys.stdout) if sys.stdout else logging.NullHandler(),
        ],
    )


def check() -> int:
    """Run hand tracking once without a window or camera, to test a build."""
    import numpy as np

    from core.hand_tracker import HandTracker

    with HandTracker() as tracker:
        tracker.process(np.zeros((480, 640, 3), np.uint8))
    return 0


def main() -> int:
    """Launch the HandCursor application."""
    # Ensure Windows per-monitor DPI awareness for pixel-perfect cursor positioning
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    if sys.platform == "win32" and not getattr(sys, "frozen", False):
        # Otherwise the taskbar groups the app with Python and shows its icon.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("cosmichackerx.HandCursor")

    setup_logging()
    # Crashes inside native libraries skip Python's errors; note where they were.
    crash_log = DATA_DIR / "diagnostics" / "crash.log"
    crash_log.parent.mkdir(exist_ok=True)
    faulthandler.enable(crash_log.open("a", encoding="utf-8"))
    logger = logging.getLogger("HandCursor")
    logger.info("Starting HandCursor system...")

    # Load persistent configuration (falls back to defaults if missing)
    config = AppConfig.load()

    # Create and run the modern GUI application
    app = HandCursorApp(config=config)
    app.mainloop()

    logger.info("HandCursor shutdown successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(check() if "--check" in sys.argv else main())
