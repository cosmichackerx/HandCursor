"""
System-level cursor and keyboard controller.

Uses **ctypes / Win32 API** for mouse, window and keyboard actions.  All public methods are
guarded with ``try / except`` so that a single action failure never
crashes the application.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import ImageGrab
from core.window_mover import WindowMoveSession

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Win32 constants
# ---------------------------------------------------------------------------
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000

SW_MINIMIZE = 6
SW_MAXIMIZE = 3

VK_VOLUME_UP = 0xAF
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_MUTE = 0xAD
VK_MEDIA_PLAY_PAUSE = 0xB3
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

# Arrow keys and Delete share scan codes with the numeric keypad, so they must
# be flagged as extended or number-locked apps treat them as digits.
_EXTENDED_VKS = frozenset({0x25, 0x26, 0x27, 0x28, 0x2E})
_MODIFIER_VKS = {"shift": 0x10, "ctrl": 0x11, "alt": 0x12}

# Win32 handles
_user32 = ctypes.windll.user32  # type: ignore[attr-defined]
_kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# INPUT structure for SendInput (keyboard virtual-key presses)
# ---------------------------------------------------------------------------

class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.wintypes.WORD),
        ("wScan", ctypes.wintypes.WORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.wintypes.DWORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", _KEYBDINPUT),
        ("mi", _MOUSEINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


INPUT_KEYBOARD = 1
GA_ROOT = 2
SWP_NOSIZE = 0x0001
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010


# ---------------------------------------------------------------------------
# CursorController
# ---------------------------------------------------------------------------

_SM_SWAPBUTTON = 23
_SWAPPED_BUTTONS = {
    MOUSEEVENTF_LEFTDOWN: MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_LEFTUP: MOUSEEVENTF_RIGHTUP,
    MOUSEEVENTF_RIGHTDOWN: MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_RIGHTUP: MOUSEEVENTF_LEFTUP,
}


def _button(flag: int) -> int:
    """Return the physical button for a click.

    ``mouse_event`` presses physical buttons, so with the buttons swapped in
    Windows settings a "left" press would arrive as a right click.
    """
    return _SWAPPED_BUTTONS[flag] if _user32.GetSystemMetrics(_SM_SWAPBUTTON) else flag


class CursorController:
    """Provides low-level mouse, keyboard, and media control.

    Every public method is wrapped in a ``try / except`` block so that
    transient OS errors (e.g. permission denied, missing foreground
    window) never propagate up to the main loop.

    The class is designed to be used as a singleton — all heavy state
    lives in the OS, not in this object.

    Parameters
    ----------
    screenshot_dir : str or Path or None
        Directory for saving screenshots.  Defaults to
        ``~/Pictures/HandCursor``.
    """

    _window_move_handle = None
    _window_move_session: Optional[WindowMoveSession] = None
    _window_move_blocked = False

    def __init__(self, screenshot_dir: Optional[str | Path] = None) -> None:
        if screenshot_dir is None:
            self._ss_dir = Path.home() / "Pictures" / "HandCursor"
        else:
            self._ss_dir = Path(screenshot_dir)
        try:
            os.makedirs(str(self._ss_dir), exist_ok=True)
        except Exception:
            self._ss_dir = Path.cwd() / "screenshots"
            os.makedirs(str(self._ss_dir), exist_ok=True)

    # ===================================================================
    # Mouse — via Win32 ctypes (fastest path)
    # ===================================================================

    @staticmethod
    def move_cursor(x: int, y: int) -> None:
        """Move the system cursor to ``(x, y)`` screen coordinates.

        Uses ``SetCursorPos`` which is instantaneous and does not
        generate intermediate move events.
        """
        try:
            _user32.SetCursorPos(int(x), int(y))
        except Exception:
            pass

    @staticmethod
    def get_cursor_position() -> Optional[tuple[int, int]]:
        """Return the current system cursor position, or None if unavailable."""
        try:
            point = ctypes.wintypes.POINT()
            if _user32.GetCursorPos(ctypes.byref(point)):
                return int(point.x), int(point.y)
        except Exception:
            pass
        return None

    @staticmethod
    def left_click() -> None:
        """Perform a left mouse click (down + up)."""
        try:
            _user32.mouse_event(_button(MOUSEEVENTF_LEFTDOWN), 0, 0, 0, 0)
            _user32.mouse_event(_button(MOUSEEVENTF_LEFTUP), 0, 0, 0, 0)
        except Exception:
            pass

    @staticmethod
    def right_click() -> None:
        """Perform a right mouse click (down + up)."""
        try:
            _user32.mouse_event(_button(MOUSEEVENTF_RIGHTDOWN), 0, 0, 0, 0)
            _user32.mouse_event(_button(MOUSEEVENTF_RIGHTUP), 0, 0, 0, 0)
        except Exception:
            pass

    @staticmethod
    def middle_click() -> None:
        """Perform a middle mouse click (down + up)."""
        try:
            _user32.mouse_event(MOUSEEVENTF_MIDDLEDOWN, 0, 0, 0, 0)
            _user32.mouse_event(MOUSEEVENTF_MIDDLEUP, 0, 0, 0, 0)
        except Exception:
            pass

    @staticmethod
    def double_click() -> None:
        """Perform a double left-click with a short inter-click delay."""
        try:
            _user32.mouse_event(_button(MOUSEEVENTF_LEFTDOWN), 0, 0, 0, 0)
            _user32.mouse_event(_button(MOUSEEVENTF_LEFTUP), 0, 0, 0, 0)
            time.sleep(0.05)
            _user32.mouse_event(_button(MOUSEEVENTF_LEFTDOWN), 0, 0, 0, 0)
            _user32.mouse_event(_button(MOUSEEVENTF_LEFTUP), 0, 0, 0, 0)
        except Exception:
            pass

    @staticmethod
    def start_drag() -> None:
        """Press the left mouse button (begin drag)."""
        try:
            _user32.mouse_event(_button(MOUSEEVENTF_LEFTDOWN), 0, 0, 0, 0)
        except Exception:
            pass

    @staticmethod
    def end_drag() -> None:
        """Release the left mouse button (end drag)."""
        try:
            _user32.mouse_event(_button(MOUSEEVENTF_LEFTUP), 0, 0, 0, 0)
        except Exception:
            pass

    @staticmethod
    def start_window_move() -> bool:
        """Capture the top-level window under the cursor for gesture movement."""
        CursorController._window_move_blocked = False
        position = CursorController.get_cursor_position()
        if position is None:
            return False

        try:
            point = ctypes.wintypes.POINT(*position)
            _user32.WindowFromPoint.argtypes = [ctypes.wintypes.POINT]
            _user32.WindowFromPoint.restype = ctypes.wintypes.HWND
            _user32.GetAncestor.argtypes = [ctypes.wintypes.HWND, ctypes.wintypes.UINT]
            _user32.GetAncestor.restype = ctypes.wintypes.HWND
            _user32.IsWindowVisible.argtypes = [ctypes.wintypes.HWND]
            _user32.IsWindowVisible.restype = ctypes.wintypes.BOOL
            _user32.GetClassNameW.argtypes = [
                ctypes.wintypes.HWND,
                ctypes.wintypes.LPWSTR,
                ctypes.c_int,
            ]
            _user32.GetClassNameW.restype = ctypes.c_int
            _user32.GetWindowThreadProcessId.argtypes = [
                ctypes.wintypes.HWND,
                ctypes.POINTER(ctypes.wintypes.DWORD),
            ]
            _user32.GetWindowThreadProcessId.restype = ctypes.wintypes.DWORD
            _user32.GetWindowRect.argtypes = [
                ctypes.wintypes.HWND,
                ctypes.POINTER(ctypes.wintypes.RECT),
            ]
            _user32.GetWindowRect.restype = ctypes.wintypes.BOOL
            child = _user32.WindowFromPoint(point)
            if not child:
                return False

            child_class = ctypes.create_unicode_buffer(256)
            _user32.GetClassNameW(child, child_class, len(child_class))
            if child_class.value in {"#32768", "ComboLBox", "tooltips_class32"}:
                CursorController._window_move_blocked = True
                logger.info("Gesture move ignored over transient window: %s", child_class.value)
                return False

            hwnd = _user32.GetAncestor(child, GA_ROOT)
            if not hwnd or not _user32.IsWindowVisible(hwnd):
                return False

            class_name = ctypes.create_unicode_buffer(256)
            _user32.GetClassNameW(hwnd, class_name, len(class_name))
            if class_name.value in {
                "#32768", "ComboLBox", "tooltips_class32",
                "Progman", "WorkerW", "Shell_TrayWnd",
            }:
                CursorController._window_move_blocked = True
                logger.info("Gesture move ignored over protected window: %s", class_name.value)
                return False

            process_id = ctypes.wintypes.DWORD()
            _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))
            if process_id.value == _kernel32.GetCurrentProcessId():
                CursorController._window_move_blocked = True
                logger.info("Gesture move ignored over HandCursor's own window.")
                return False

            rect = ctypes.wintypes.RECT()
            if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return False

            CursorController._window_move_handle = hwnd
            CursorController._window_move_session = WindowMoveSession(
                cursor_x=position[0],
                cursor_y=position[1],
                left=rect.left,
                top=rect.top,
                right=rect.right,
                bottom=rect.bottom,
            )
            logger.info("Gesture window move started: %s", class_name.value)
            return True
        except (AttributeError, OSError, TypeError, ValueError):
            logger.exception("Could not start gesture window move.")
            CursorController.end_window_move()
            return False

    @staticmethod
    def move_window_by(delta_x: int, delta_y: int) -> bool:
        """Move the captured top-level window by the requested screen delta."""
        session = CursorController._window_move_session
        hwnd = CursorController._window_move_handle
        if session is None or not hwnd:
            return False

        left, top = session.position_for(
            session.cursor_x + int(delta_x),
            session.cursor_y + int(delta_y),
        )
        try:
            _user32.SetWindowPos.argtypes = [
                ctypes.wintypes.HWND,
                ctypes.wintypes.HWND,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.wintypes.UINT,
            ]
            _user32.SetWindowPos.restype = ctypes.wintypes.BOOL
            moved = _user32.SetWindowPos(
                hwnd,
                None,
                left,
                top,
                0,
                0,
                SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE,
            )
            if not moved:
                logger.warning("Windows rejected gesture move for handle %s.", hwnd)
                return False
            return True
        except (AttributeError, OSError, TypeError, ValueError):
            logger.exception("Could not move captured window.")
            return False

    @staticmethod
    def end_window_move() -> None:
        """Release the captured window-move target."""
        CursorController._window_move_handle = None
        CursorController._window_move_session = None
        CursorController._window_move_blocked = False

    @staticmethod
    def scroll(delta: int) -> None:
        """Scroll the mouse wheel.

        Parameters
        ----------
        delta : int
            Positive → scroll up, negative → scroll down.
            One "click" of a physical wheel is typically ``120``.
        """
        try:
            _user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, int(delta), 0)
        except Exception:
            pass

    # ===================================================================
    # Keyboard / Window management
    # ===================================================================

    @classmethod
    def alt_tab(cls) -> None:
        """Send Alt+Tab to switch windows."""
        try:
            _user32.keybd_event(0x12, 0, 0, 0)  # VK_MENU (Alt down)
            _user32.keybd_event(0x09, 0, 0, 0)  # VK_TAB (Tab down)
            time.sleep(0.05)
            _user32.keybd_event(0x09, 0, 2, 0)  # Tab up
            _user32.keybd_event(0x12, 0, 2, 0)  # Alt up
        except Exception:
            pass

    @staticmethod
    def minimize_window() -> None:
        """Minimize the current foreground window via Win32."""
        try:
            hwnd = _user32.GetForegroundWindow()
            if hwnd:
                _user32.ShowWindow(hwnd, SW_MINIMIZE)
        except Exception:
            pass

    @staticmethod
    def maximize_window() -> None:
        """Maximize the current foreground window via Win32."""
        try:
            hwnd = _user32.GetForegroundWindow()
            if hwnd:
                _user32.ShowWindow(hwnd, SW_MAXIMIZE)
        except Exception:
            pass

    @classmethod
    def show_desktop(cls) -> None:
        """Toggle show-desktop (Win+D)."""
        try:
            _user32.keybd_event(0x5B, 0, 0, 0)  # VK_LWIN (Win down)
            _user32.keybd_event(0x44, 0, 0, 0)  # 'D' down
            time.sleep(0.05)
            _user32.keybd_event(0x44, 0, 2, 0)  # 'D' up
            _user32.keybd_event(0x5B, 0, 2, 0)  # Win up
        except Exception:
            pass

    @classmethod
    def show_task_view(cls) -> None:
        """Open Windows Task View to show windows on the current desktop."""
        try:
            _user32.keybd_event(0x5B, 0, 0, 0)  # VK_LWIN down
            _user32.keybd_event(0x09, 0, 0, 0)  # VK_TAB down
            time.sleep(0.05)
            _user32.keybd_event(0x09, 0, 2, 0)  # VK_TAB up
            _user32.keybd_event(0x5B, 0, 2, 0)  # VK_LWIN up
        except Exception:
            pass

    # ===================================================================
    # Screenshot
    # ===================================================================

    def take_screenshot(self) -> Optional[str]:
        """Capture a full-screen screenshot and save it.

        Returns
        -------
        str or None
            Absolute path to the saved PNG, or ``None`` on failure.
        """
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = self._ss_dir / f"screenshot_{ts}.png"
            img = ImageGrab.grab()
            img.save(str(path))
            return str(path)
        except Exception:
            return None

    # ===================================================================
    # Media / Volume — via SendInput with virtual key codes
    # ===================================================================

    @staticmethod
    def _send_vk(vk_code: int) -> None:
        """Press and release a virtual key via ``SendInput``.

        Parameters
        ----------
        vk_code : int
            Windows virtual-key code (e.g. ``VK_VOLUME_UP``).
        """
        try:
            # Key down
            inp_down = _INPUT()
            inp_down.type = INPUT_KEYBOARD
            inp_down.union.ki.wVk = vk_code
            inp_down.union.ki.dwFlags = KEYEVENTF_EXTENDEDKEY

            # Key up
            inp_up = _INPUT()
            inp_up.type = INPUT_KEYBOARD
            inp_up.union.ki.wVk = vk_code
            inp_up.union.ki.dwFlags = KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP

            arr = (_INPUT * 2)(inp_down, inp_up)
            _user32.SendInput(2, ctypes.pointer(arr[0]), ctypes.sizeof(_INPUT))
        except Exception:
            pass

    @staticmethod
    def _send_key_inputs(inputs: list[_INPUT]) -> bool:
        """Send keyboard inputs and report whether Windows accepted all of them."""
        try:
            arr = (_INPUT * len(inputs))(*inputs)
            sent = _user32.SendInput(len(inputs), ctypes.pointer(arr[0]), ctypes.sizeof(_INPUT))
        except (AttributeError, OSError, TypeError, ValueError):
            logger.exception("Could not send keyboard input.")
            return False
        if sent != len(inputs):
            # Windows blocks input into windows running as administrator.
            logger.warning("Windows accepted %d of %d key events.", sent, len(inputs))
            return False
        return True

    @classmethod
    def type_text(cls, text: str) -> bool:
        """Type text into the focused window, independent of the keyboard layout."""
        inputs: list[_INPUT] = []
        encoded = text.encode("utf-16-le")
        for offset in range(0, len(encoded), 2):
            code_unit = int.from_bytes(encoded[offset:offset + 2], "little")
            for flags in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
                event = _INPUT()
                event.type = INPUT_KEYBOARD
                event.union.ki.wScan = code_unit
                event.union.ki.dwFlags = flags
                inputs.append(event)
        return cls._send_key_inputs(inputs) if inputs else False

    @classmethod
    def press_key(cls, vk_code: int) -> bool:
        """Press and release a non-text key such as Enter or an arrow."""
        base_flags = KEYEVENTF_EXTENDEDKEY if vk_code in _EXTENDED_VKS else 0
        inputs: list[_INPUT] = []
        for flags in (base_flags, base_flags | KEYEVENTF_KEYUP):
            event = _INPUT()
            event.type = INPUT_KEYBOARD
            event.union.ki.wVk = vk_code
            event.union.ki.dwFlags = flags
            inputs.append(event)
        return cls._send_key_inputs(inputs)

    @classmethod
    def press_shortcut(cls, mods: tuple[str, ...], vk_code: int = 0, text: str = "") -> bool:
        """Send modifiers, a key, and the releases as one unbroken sequence.

        Sending it all at once means a modifier can never be left stuck down,
        whatever happens to hand tracking afterwards.
        """
        if not vk_code and text:
            scan = _user32.VkKeyScanW(ord(text[0]))
            if scan == -1 or scan == 0xFFFF:
                logger.warning("No key produces %r on this keyboard layout.", text)
                return False
            vk_code = scan & 0xFF
        if not vk_code:
            return False

        def key_event(code: int, flags: int) -> _INPUT:
            event = _INPUT()
            event.type = INPUT_KEYBOARD
            event.union.ki.wVk = code
            event.union.ki.dwFlags = flags
            return event

        mod_codes = [_MODIFIER_VKS[name] for name in mods]
        extended = KEYEVENTF_EXTENDEDKEY if vk_code in _EXTENDED_VKS else 0
        inputs = [key_event(code, 0) for code in mod_codes]
        inputs.append(key_event(vk_code, extended))
        inputs.append(key_event(vk_code, extended | KEYEVENTF_KEYUP))
        inputs.extend(key_event(code, KEYEVENTF_KEYUP) for code in reversed(mod_codes))
        return cls._send_key_inputs(inputs)

    @classmethod
    def volume_up(cls) -> None:
        """Increase system volume by one step."""
        cls._send_vk(VK_VOLUME_UP)

    @classmethod
    def volume_down(cls) -> None:
        """Decrease system volume by one step."""
        cls._send_vk(VK_VOLUME_DOWN)

    @classmethod
    def volume_mute(cls) -> None:
        """Toggle system mute."""
        cls._send_vk(VK_VOLUME_MUTE)

    @classmethod
    def media_play_pause(cls) -> None:
        """Toggle media play / pause."""
        cls._send_vk(VK_MEDIA_PLAY_PAUSE)

    @classmethod
    def media_next(cls) -> None:
        """Skip to next media track."""
        cls._send_vk(VK_MEDIA_NEXT_TRACK)

    @classmethod
    def media_prev(cls) -> None:
        """Skip to previous media track."""
        cls._send_vk(VK_MEDIA_PREV_TRACK)

    @classmethod
    def zoom_in(cls) -> None:
        """Send Ctrl + Plus to zoom in."""
        try:
            _user32.keybd_event(0x11, 0, 0, 0)  # VK_CONTROL down
            _user32.keybd_event(0xBB, 0, 0, 0)  # VK_OEM_PLUS down
            time.sleep(0.04)
            _user32.keybd_event(0xBB, 0, 2, 0)  # VK_OEM_PLUS up
            _user32.keybd_event(0x11, 0, 2, 0)  # VK_CONTROL up
        except Exception:
            pass

    @classmethod
    def zoom_out(cls) -> None:
        """Send Ctrl + Minus to zoom out."""
        try:
            _user32.keybd_event(0x11, 0, 0, 0)  # VK_CONTROL down
            _user32.keybd_event(0xBD, 0, 0, 0)  # VK_OEM_MINUS down
            time.sleep(0.04)
            _user32.keybd_event(0xBD, 0, 2, 0)  # VK_OEM_MINUS up
            _user32.keybd_event(0x11, 0, 2, 0)  # VK_CONTROL up
        except Exception:
            pass
