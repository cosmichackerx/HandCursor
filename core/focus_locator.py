"""
Find where the user is typing, so the keyboard can avoid covering it.

Classic Win32 apps report their caret through ``GetGUIThreadInfo``. Chromium and
Electron apps do not, but they answer the accessibility caret query. When neither
is available the mouse position stands in, because the user usually clicks the
box they are about to type in.

Queries run on their own thread: asking a frozen app can block for seconds, and
that must never stall hand tracking or the interface.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import threading
from typing import Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

Rect = Tuple[int, int, int, int]  # left, top, right, bottom

_POLL_ACTIVE_SECONDS = 0.3
_POLL_IDLE_SECONDS = 0.1
_OBJID_CARET = -8
_VT_I4 = 3
_RELEASE = 2
_ACC_LOCATION = 22
_MOUSE_BOX = 30  # Half-size of the area assumed to surround the mouse position
_CLEARANCE = 40  # Pixels to keep between the keyboard and the text


class _GuiThreadInfo(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hwndActive", wintypes.HWND),
        ("hwndFocus", wintypes.HWND),
        ("hwndCapture", wintypes.HWND),
        ("hwndMenuOwner", wintypes.HWND),
        ("hwndMoveSize", wintypes.HWND),
        ("hwndCaret", wintypes.HWND),
        ("rcCaret", wintypes.RECT),
    ]


class _Guid(ctypes.Structure):
    _fields_ = [
        ("data1", ctypes.c_ulong),
        ("data2", ctypes.c_ushort),
        ("data3", ctypes.c_ushort),
        ("data4", ctypes.c_ubyte * 8),
    ]


class _Variant(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("reserved1", ctypes.c_ushort),
        ("reserved2", ctypes.c_ushort),
        ("reserved3", ctypes.c_ushort),
        ("value", ctypes.c_longlong),
        ("extra", ctypes.c_longlong),
    ]


_IID_IACCESSIBLE = _Guid(
    0x618736E0, 0x3C3D, 0x11CF,
    (ctypes.c_ubyte * 8)(0x81, 0x0C, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71),
)


def choose_keyboard_y(
    text_rect: Optional[Rect],
    keyboard_height: int,
    slots: Sequence[int],
    current_y: int,
) -> int:
    """Return the keyboard's top edge, preferring not to move it needlessly.

    ``slots`` lists candidate top edges in order of preference.
    """
    if text_rect is None:
        return current_y
    text_top, text_bottom = text_rect[1], text_rect[3]

    def is_clear(y: int) -> bool:
        return text_bottom + _CLEARANCE <= y or text_top - _CLEARANCE >= y + keyboard_height

    if is_clear(current_y):
        return current_y
    for slot in slots:
        if is_clear(slot):
            return slot

    # Text in the middle of the screen touches every slot: stay furthest from it.
    centre = (text_top + text_bottom) / 2
    return max(slots, key=lambda slot: abs(slot + keyboard_height / 2 - centre))


def _caret_from_thread(foreground: int, user32) -> Optional[Rect]:
    """Ask Windows for the caret of a classic Win32 app."""
    thread_id = user32.GetWindowThreadProcessId(wintypes.HWND(foreground), None)
    info = _GuiThreadInfo(cbSize=ctypes.sizeof(_GuiThreadInfo))
    if not user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)) or not info.hwndCaret:
        return None
    rect = info.rcCaret
    if rect.bottom <= rect.top:
        return None
    origin = wintypes.POINT(rect.left, rect.top)
    if not user32.ClientToScreen(info.hwndCaret, ctypes.byref(origin)):
        return None
    return (
        origin.x,
        origin.y,
        origin.x + rect.right - rect.left,
        origin.y + rect.bottom - rect.top,
    )


def _caret_from_accessibility(foreground: int) -> Optional[Rect]:
    """Ask an app's accessibility layer for its caret (Chromium and Electron)."""
    accessible = ctypes.c_void_p()
    result = ctypes.windll.oleacc.AccessibleObjectFromWindow(
        wintypes.HWND(foreground),
        ctypes.c_long(_OBJID_CARET),
        ctypes.byref(_IID_IACCESSIBLE),
        ctypes.byref(accessible),
    )
    if result != 0 or not accessible:
        return None

    table = ctypes.cast(accessible, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    try:
        locate = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, *[ctypes.POINTER(ctypes.c_long)] * 4, _Variant
        )(table[_ACC_LOCATION])
        left, top, width, height = (ctypes.c_long() for _ in range(4))
        result = locate(
            accessible,
            ctypes.byref(left),
            ctypes.byref(top),
            ctypes.byref(width),
            ctypes.byref(height),
            _Variant(vt=_VT_I4, value=0),
        )
    finally:
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(table[_RELEASE])(accessible)

    # Apps with no caret report success with an empty rectangle.
    if result < 0 or height.value <= 0:
        return None
    return left.value, top.value, left.value + width.value, top.value + height.value


def _mouse_box(user32) -> Optional[Rect]:
    point = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(point)):
        return None
    return (
        point.x - _MOUSE_BOX,
        point.y - _MOUSE_BOX,
        point.x + _MOUSE_BOX,
        point.y + _MOUSE_BOX,
    )


def locate_text_position() -> Optional[Rect]:
    """Return the on-screen area the user is typing in, or None if unknown."""
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    foreground = user32.GetForegroundWindow()
    if not foreground:
        return None
    return (
        _caret_from_thread(foreground, user32)
        or _caret_from_accessibility(foreground)
        or _mouse_box(user32)
    )


class FocusWatcher:
    """Keep the latest text position available without blocking anyone."""

    def __init__(self) -> None:
        self.active = False
        self.rect: Optional[Rect] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="FocusWatcher")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        try:
            ctypes.windll.ole32.CoInitialize(None)
        except (AttributeError, OSError):
            logger.exception("Text position lookup is unavailable.")
            return

        while not self._stop.is_set():
            if not self.active:
                self.rect = None
                self._stop.wait(_POLL_IDLE_SECONDS)
                continue
            try:
                self.rect = locate_text_position()
            except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
                logger.debug("Text position lookup failed.", exc_info=True)
                self.rect = None
            self._stop.wait(_POLL_ACTIVE_SECONDS)
