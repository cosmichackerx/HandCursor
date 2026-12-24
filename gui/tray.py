"""System tray integration for HandCursor.

Uses *pystray* to place a persistent icon in the Windows notification
area.  Provides quick-access menu items and desktop notifications for
key events such as gesture lock / unlock.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Callable, Optional

try:
    import pystray
    from pystray import MenuItem as Item

    _PYSTRAY_AVAILABLE = True
except ImportError:
    _PYSTRAY_AVAILABLE = False

from gui.theme import app_icon

if TYPE_CHECKING:
    from gui.app import HandCursorApp

logger = logging.getLogger(__name__)


class TrayManager:
    """Manages the system-tray icon and its context menu.

    Parameters
    ----------
    app_ref:
        Reference to the main :class:`HandCursorApp` so callbacks can
        drive the application.
    on_show:
        Callback to restore the main window.
    on_pnp:
        Callback to toggle PnP (overlay) mode.
    on_start_pause:
        Callback to start or pause tracking.
    on_restart:
        Callback to restart the application.
    on_quit:
        Callback to fully exit the application.
    """

    def __init__(
        self,
        app_ref: Optional["HandCursorApp"] = None,
        on_show: Optional[Callable[[], None]] = None,
        on_pnp: Optional[Callable[[], None]] = None,
        on_start_pause: Optional[Callable[[], None]] = None,
        on_restart: Optional[Callable[[], None]] = None,
        on_quit: Optional[Callable[[], None]] = None,
    ) -> None:
        if not _PYSTRAY_AVAILABLE:
            logger.warning(
                "pystray is not installed — system tray will be unavailable."
            )
            self._icon: Optional[pystray.Icon] = None  # type: ignore[assignment]
            return

        self._on_show = on_show
        self._on_pnp = on_pnp
        self._on_start_pause = on_start_pause
        self._on_restart = on_restart
        self._on_quit = on_quit
        self._app_ref = app_ref
        self._thread: Optional[threading.Thread] = None

        menu = pystray.Menu(
            Item("Show HandCursor", self._handle_show, default=True),
            Item("Mini view", self._handle_pnp),
            pystray.Menu.SEPARATOR,
            Item("Start or stop tracking", self._handle_start_pause),
            pystray.Menu.SEPARATOR,
            Item("Restart HandCursor", self._handle_restart),
            Item("Quit", self._handle_quit),
        )

        self._icon = pystray.Icon(
            name="HandCursor",
            icon=app_icon(64),
            title="HandCursor",
            menu=menu,
        )

    # ── Public API ───────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the tray icon in a background daemon thread."""
        if self._icon is None:
            return
        self._thread = threading.Thread(
            target=self._icon.run, daemon=True, name="TrayThread"
        )
        self._thread.start()
        logger.info("System tray icon started.")

    def stop(self) -> None:
        """Remove the tray icon and clean up."""
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
        logger.info("System tray icon stopped.")

    def notify(self, title: str, message: str) -> None:
        """Show a desktop notification balloon."""
        if self._icon is None:
            return
        try:
            self._icon.notify(message, title=title)
        except Exception as exc:
            logger.debug("Tray notification failed: %s", exc)

    # ── Menu handlers ────────────────────────────────────────────────────

    def _handle_show(self, icon: "pystray.Icon", item: "pystray.MenuItem") -> None:  # type: ignore[name-defined]
        if self._on_show:
            self._on_show()

    def _handle_pnp(self, icon: "pystray.Icon", item: "pystray.MenuItem") -> None:  # type: ignore[name-defined]
        if self._on_pnp:
            self._on_pnp()

    def _handle_start_pause(self, icon: "pystray.Icon", item: "pystray.MenuItem") -> None:  # type: ignore[name-defined]
        if self._on_start_pause:
            self._on_start_pause()

    def _handle_restart(self, icon: "pystray.Icon", item: "pystray.MenuItem") -> None:  # type: ignore[name-defined]
        if self._on_restart:
            self._on_restart()

    def _handle_quit(self, icon: "pystray.Icon", item: "pystray.MenuItem") -> None:  # type: ignore[name-defined]
        if self._on_quit:
            self._on_quit()
