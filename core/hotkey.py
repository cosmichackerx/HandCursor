"""A system-wide keyboard shortcut (Ctrl+Alt+H) that works from any app."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

HOTKEY_LABEL = "Ctrl + Alt + H"
_MODIFIERS = 0x0001 | 0x0002 | 0x4000  # Alt, Ctrl, no auto-repeat
_KEY = ord("H")
_WM_HOTKEY = 0x0312
_WM_QUIT = 0x0012


class GlobalHotkey:
    """Calls back from its own thread whenever the shortcut is pressed."""

    def __init__(self, on_press: Callable[[], None]) -> None:
        self._on_press = on_press
        self._thread: Optional[threading.Thread] = None
        self._thread_id = 0
        self._ready = threading.Event()

    def start(self) -> None:
        if self._thread is None:
            self._ready.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name="Hotkey")
            self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._ready.wait(1.0)
        ctypes.windll.user32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)
        self._thread.join(1.0)
        self._thread = None

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        message = ctypes.wintypes.MSG()
        self._thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        # Creates this thread's message queue, so stop() can always reach it.
        user32.PeekMessageW(ctypes.byref(message), None, 0, 0, 0)
        self._ready.set()
        if not user32.RegisterHotKey(None, 1, _MODIFIERS, _KEY):
            logger.warning("%s is already used by another app.", HOTKEY_LABEL)
            return
        try:
            while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == _WM_HOTKEY:
                    self._on_press()
        finally:
            user32.UnregisterHotKey(None, 1)
