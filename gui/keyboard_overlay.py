"""Semi-transparent virtual keyboard overlay for HandCursor.

The window never takes focus and ignores the mouse, so keystrokes keep going to
whichever app the user was already working in. It stays mapped at zero opacity
while closed because showing a Tk window through ``deiconify`` would pull focus.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import time
import tkinter as tk
from typing import List, Optional, Tuple

from core.focus_locator import Rect, choose_keyboard_y
from core.hand_tracker import HAND_CONNECTIONS
from core.touch_typing import GhostHand
from core.virtual_keyboard import (
    KEYBOARD_UNITS,
    LETTER_LAYER,
    ROW_COUNT,
    KeyboardSnapshot,
    key_spans,
)

logger = logging.getLogger(__name__)

_CHROMA = "#010203"  # Pixels of this colour are fully see-through
_PANEL = "#0d1424"
_PANEL_EDGE = "#00d4aa"
_KEY = "#1e2a47"
_KEY_ROW = "#2c3d66"
_KEY_HOVER = "#3d5a94"
_KEY_SELECTED = "#00d4aa"
_KEY_PRESSED = "#f1c40f"
_KEY_LATCHED = "#2f7f8f"
_KEY_LOCKED = "#0f9d86"
_TEXT = "#e8edf7"
_TEXT_DARK = "#07110f"
_HINT = "#8fb3c9"
_GHOST_LEFT = "#7fe7ff"
_GHOST_RIGHT = "#c6b4ff"

_PALM_HINT = "Move hand to choose a key  •  Pinch to press  •  Hold pinch to repeat  •  Lower hand to close"
_TOUCH_HINT = "Hover a fingertip  •  Bend finger to press  •  Hold Shift or Ctrl while tapping  •  Pinch for Space  •  Lower hands to close"
_GHOST_PALM = (0, 5, 9, 13, 17)
_GHOST_TIPS = (4, 8, 12, 16, 20)

_ANIMATION_SECONDS = 0.24
_SLIDE_RATE = 0.2  # Share of the remaining distance covered per render
_BOTTOM_GAP = 18

_GWL_EXSTYLE = -20
_GA_ROOT = 2
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_NOACTIVATE = 0x08000000
_SPI_GETWORKAREA = 0x0030
_HWND_TOPMOST = -1
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010


def _rounded_points(x1: float, y1: float, x2: float, y2: float, radius: float) -> List[float]:
    """Return polygon points that Tk's smoothing turns into a rounded rectangle."""
    return [
        x1 + radius, y1, x2 - radius, y1, x2, y1, x2, y1 + radius,
        x2, y2 - radius, x2, y2, x2 - radius, y2, x1 + radius, y2,
        x1, y2, x1, y2 - radius, x1, y1 + radius, x1, y1,
    ]


def _ease_out(progress: float) -> float:
    return 1.0 - (1.0 - progress) ** 3


class KeyboardOverlay:
    """Render :class:`KeyboardSnapshot` objects as a rising glass keyboard."""

    def __init__(self, master: tk.Misc, opacity: float = 0.85) -> None:
        # Tk rebuilds the native window when alpha reaches 1.0, which would drop
        # the no-focus and click-through styles.
        self._opacity = max(0.2, min(opacity, 0.98))
        self._progress = 0.0
        self._target = 0.0
        self._last_tick = time.perf_counter()
        self._last_snapshot: Optional[KeyboardSnapshot] = None
        self._key_shapes: List[List[int]] = []
        self._key_texts: List[List[int]] = []
        self._hwnd = 0
        self._key_state: dict = {}
        self._ghost_items: List[dict] = []

        screen_w = master.winfo_screenwidth()
        screen_h = master.winfo_screenheight()
        work_top, work_bottom = self._work_area(screen_h)

        self._width = min(int(screen_w * 0.66), 1280)
        pad = max(10, self._width // 90)
        self._unit = (self._width - 2 * pad) / KEYBOARD_UNITS
        # Short enough that the top and bottom positions leave a gap between
        # them, so text in the middle of the screen can always stay uncovered.
        self._key_height = min(self._unit, screen_h * 0.07)
        header = max(26, int(self._key_height * 0.48))
        self._pad = pad
        self._grid_top = pad + header
        self._height = int(self._grid_top + self._key_height * ROW_COUNT + pad)
        self._x = (screen_w - self._width) // 2
        self._bottom_y = work_bottom - self._height - _BOTTOM_GAP
        self._top_y = work_top + _BOTTOM_GAP
        self._shown_y = float(self._bottom_y)
        self._target_y = self._bottom_y
        self._rise_distance = self._height // 2

        previous_window = self._foreground_window()
        self._win = tk.Toplevel(master)
        self._win.overrideredirect(True)
        self._win.configure(bg=_CHROMA)
        self._win.wm_attributes("-alpha", 0.0)
        self._win.wm_attributes("-topmost", True)
        self._win.wm_attributes("-transparentcolor", _CHROMA)
        self._win.geometry(f"{self._width}x{self._height}+{self._x}+{self._bottom_y + self._rise_distance}")

        self._canvas = tk.Canvas(
            self._win,
            width=self._width,
            height=self._height,
            bg=_CHROMA,
            highlightthickness=0,
        )
        self._canvas.pack()
        self._draw_static()

        self._win.update_idletasks()
        self._make_passive()
        self._return_focus(previous_window)

    # ── Public API ───────────────────────────────────────────────────────

    def set_opacity(self, opacity: float) -> None:
        """Change how solid the keyboard looks; applies as it next opens or moves."""
        self._opacity = max(0.2, min(opacity, 0.98))

    def render(self, snapshot: KeyboardSnapshot, text_rect: Optional[Rect] = None) -> None:
        """Apply the newest snapshot and advance the animations."""
        self._target = 1.0 if snapshot.visible else 0.0
        if snapshot.visible:
            self._target_y = choose_keyboard_y(
                text_rect,
                self._height,
                (self._bottom_y, self._top_y),
                self._target_y,
            )
        if snapshot.visible and self._progress == 0.0:
            self._raise_above_others()
            self._shown_y = float(self._target_y)
        self._animate()

        if self._progress > 0.0 and snapshot.labels and snapshot != self._last_snapshot:
            self._paint(snapshot)
            self._last_snapshot = snapshot

    def close(self) -> None:
        """Destroy the overlay window."""
        try:
            self._win.destroy()
        except tk.TclError:
            pass

    @property
    def is_alive(self) -> bool:
        """Return True while the overlay window exists."""
        try:
            return bool(self._win.winfo_exists())
        except tk.TclError:
            return False

    # ── Window setup ─────────────────────────────────────────────────────

    @staticmethod
    def _work_area(screen_h: int) -> Tuple[int, int]:
        """Return the top and bottom of the screen area outside the taskbar."""
        try:
            rect = ctypes.wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(
                _SPI_GETWORKAREA, 0, ctypes.byref(rect), 0
            ):
                return int(rect.top), int(rect.bottom)
        except (AttributeError, OSError):
            pass
        return 0, screen_h - 48

    @staticmethod
    def _foreground_window() -> Optional[int]:
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = ctypes.wintypes.HWND
            return user32.GetForegroundWindow()
        except (AttributeError, OSError):
            return None

    def _return_focus(self, window: Optional[int]) -> None:
        """Hand focus back, because Tk activates a window as it first appears."""
        if not window or not self._hwnd or self._foreground_window() != self._hwnd:
            return
        try:
            ctypes.windll.user32.SetForegroundWindow(ctypes.wintypes.HWND(window))
        except (AttributeError, OSError, ctypes.ArgumentError):
            logger.debug("Could not return focus.", exc_info=True)

    def _make_passive(self) -> None:
        """Make the window click-through and unable to take keyboard focus."""
        try:
            user32 = ctypes.windll.user32
            user32.GetAncestor.argtypes = [ctypes.wintypes.HWND, ctypes.wintypes.UINT]
            user32.GetAncestor.restype = ctypes.wintypes.HWND
            user32.GetWindowLongW.argtypes = [ctypes.wintypes.HWND, ctypes.c_int]
            user32.GetWindowLongW.restype = ctypes.c_long
            user32.SetWindowLongW.argtypes = [
                ctypes.wintypes.HWND, ctypes.c_int, ctypes.c_long,
            ]
            user32.SetWindowLongW.restype = ctypes.c_long
            self._hwnd = user32.GetAncestor(self._win.winfo_id(), _GA_ROOT)
            style = user32.GetWindowLongW(self._hwnd, _GWL_EXSTYLE)
            passive = _WS_EX_TRANSPARENT | _WS_EX_TOOLWINDOW | _WS_EX_NOACTIVATE
            user32.SetWindowLongW(self._hwnd, _GWL_EXSTYLE, style | passive)
        except (AttributeError, OSError, ctypes.ArgumentError):
            logger.exception("Could not make the keyboard overlay click-through.")

    def _raise_above_others(self) -> None:
        if not self._hwnd:
            return
        try:
            ctypes.windll.user32.SetWindowPos(
                self._hwnd,
                ctypes.wintypes.HWND(_HWND_TOPMOST),
                0, 0, 0, 0,
                _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE,
            )
        except (AttributeError, OSError, ctypes.ArgumentError):
            logger.debug("Could not raise the keyboard overlay.", exc_info=True)

    # ── Drawing ──────────────────────────────────────────────────────────

    def _draw_static(self) -> None:
        self._canvas.create_polygon(
            _rounded_points(1, 1, self._width - 2, self._height - 2, 18),
            smooth=True,
            fill=_PANEL,
            outline=_PANEL_EDGE,
            width=1,
        )
        self._hint = self._canvas.create_text(
            self._pad + 4,
            self._pad + (self._grid_top - self._pad) // 2 - 2,
            anchor="w",
            text=_PALM_HINT,
            fill=_HINT,
            font=("Segoe UI", -max(12, int(self._key_height * 0.22))),
        )

        font_size = -max(13, int(self._key_height * 0.34))
        for row_index, row in enumerate(LETTER_LAYER):
            shapes: List[int] = []
            texts: List[int] = []
            top = self._grid_top + row_index * self._key_height
            bottom = top + self._key_height
            for start, end in key_spans(row):
                left = self._pad + start * self._unit
                right = self._pad + end * self._unit
                shapes.append(
                    self._canvas.create_polygon(
                        _rounded_points(left + 3, top + 3, right - 3, bottom - 3, 9),
                        smooth=True,
                        fill=_KEY,
                    )
                )
                texts.append(
                    self._canvas.create_text(
                        (left + right) / 2,
                        (top + bottom) / 2,
                        text="",
                        fill=_TEXT,
                        font=("Segoe UI Semibold", font_size),
                    )
                )
            self._key_shapes.append(shapes)
            self._key_texts.append(texts)

        # A hollow ring, so the pointer never covers the letter it is on.
        self._pointer = self._canvas.create_oval(
            0, 0, 0, 0, fill="", outline="#ffffff", width=2, state="hidden"
        )

        for colour in (_GHOST_LEFT, _GHOST_RIGHT):
            self._ghost_items.append({
                "palm": self._canvas.create_polygon(
                    0, 0, 0, 0, 0, 0, fill=colour, stipple="gray12", state="hidden"
                ),
                "bones": [
                    self._canvas.create_line(0, 0, 0, 0, fill=colour, width=2, state="hidden")
                    for _ in HAND_CONNECTIONS
                ],
                "rings": [
                    self._canvas.create_oval(
                        0, 0, 0, 0, outline=colour, width=2, state="hidden"
                    )
                    for _ in _GHOST_TIPS
                ],
                "fills": [
                    self._canvas.create_oval(
                        0, 0, 0, 0, fill=colour, outline="", state="hidden"
                    )
                    for _ in _GHOST_TIPS[1:]
                ],
                "colour": colour,
            })

    def _key_colours(
        self,
        snapshot: KeyboardSnapshot,
        row: int,
        index: int,
        latched: dict,
    ) -> Tuple[str, str]:
        position = (row, index)
        if position in snapshot.flash_keys:
            return _KEY_PRESSED, _TEXT_DARK
        if snapshot.touch:
            if position in snapshot.hover_keys:
                return _KEY_HOVER, _TEXT
        elif position == (snapshot.row, snapshot.index):
            return _KEY_SELECTED, _TEXT_DARK
        state = latched.get(snapshot.labels[row][index])
        if state is not None:
            return (_KEY_LOCKED if state == "locked" else _KEY_LATCHED), _TEXT
        if not snapshot.touch and row == snapshot.row:
            return _KEY_ROW, _TEXT
        return _KEY, _TEXT

    def _paint(self, snapshot: KeyboardSnapshot) -> None:
        latched = {name.capitalize(): state for name, state in snapshot.modifiers}
        if snapshot.caps:
            latched["Caps"] = "locked"
        for row, labels in enumerate(snapshot.labels):
            for index, label in enumerate(labels):
                fill, text_fill = self._key_colours(snapshot, row, index, latched)
                state = (fill, text_fill, label)
                if self._key_state.get((row, index)) == state:
                    continue
                self._key_state[(row, index)] = state
                self._canvas.itemconfigure(self._key_shapes[row][index], fill=fill)
                self._canvas.itemconfigure(
                    self._key_texts[row][index], text=label, fill=text_fill
                )

        self._canvas.itemconfigure(self._hint, text=_TOUCH_HINT if snapshot.touch else _PALM_HINT)
        self._paint_ghosts(snapshot.ghost_hands)
        if snapshot.touch:
            self._canvas.itemconfigure(self._pointer, state="hidden")
            return

        radius = max(8, int(self._key_height * 0.32))
        px = self._pad + snapshot.pointer_u * self._unit
        py = self._grid_top + snapshot.pointer_v * self._key_height
        self._canvas.coords(self._pointer, px - radius, py - radius, px + radius, py + radius)
        self._canvas.itemconfigure(
            self._pointer,
            state="normal",
            outline=_KEY_PRESSED if snapshot.pinching else "#ffffff",
        )

    def _to_canvas(self, point: Tuple[float, float]) -> Tuple[float, float]:
        return (
            self._pad + point[0] * KEYBOARD_UNITS * self._unit,
            self._grid_top + point[1] * ROW_COUNT * self._key_height,
        )

    def _paint_ghosts(self, ghosts: Tuple[GhostHand, ...]) -> None:
        """Draw see-through hands whose fingertips fill as they near a press."""
        ring = max(8.0, self._key_height * 0.24)
        for slot, items in enumerate(self._ghost_items):
            ghost = ghosts[slot] if slot < len(ghosts) else None
            state = "normal" if ghost is not None else "hidden"
            shapes = [items["palm"], *items["bones"], *items["rings"], *items["fills"]]
            if ghost is None:
                for item in shapes:
                    self._canvas.itemconfigure(item, state=state)
                continue

            points = [self._to_canvas(point) for point in ghost.points]
            palm = [value for index in _GHOST_PALM for value in points[index]]
            self._canvas.coords(items["palm"], *palm)
            for item, (start, end) in zip(items["bones"], HAND_CONNECTIONS):
                self._canvas.coords(item, *points[start], *points[end])
            for item, tip in zip(items["rings"], _GHOST_TIPS):
                x, y = points[tip]
                self._canvas.coords(item, x - ring, y - ring, x + ring, y + ring)
            for item, tip, pressure in zip(items["fills"], _GHOST_TIPS[1:], ghost.pressures):
                x, y = points[tip]
                inner = ring * pressure
                self._canvas.coords(item, x - inner, y - inner, x + inner, y + inner)
                self._canvas.itemconfigure(
                    item, fill=_KEY_PRESSED if pressure >= 0.75 else items["colour"]
                )
            for item in shapes:
                self._canvas.itemconfigure(item, state=state)

    def _animate(self) -> None:
        now = time.perf_counter()
        elapsed = now - self._last_tick
        self._last_tick = now
        is_sliding = abs(self._shown_y - self._target_y) >= 1.0
        if self._progress == self._target and not is_sliding:
            return

        step = elapsed / _ANIMATION_SECONDS
        if self._target > self._progress:
            self._progress = min(self._target, self._progress + step)
        else:
            self._progress = max(self._target, self._progress - step)
        if is_sliding:
            self._shown_y += (self._target_y - self._shown_y) * _SLIDE_RATE
        else:
            self._shown_y = float(self._target_y)

        eased = _ease_out(self._progress)
        y = round(self._shown_y + self._rise_distance * (1.0 - eased))
        try:
            self._win.geometry(f"+{self._x}+{y}")
            self._win.wm_attributes("-alpha", self._opacity * eased)
        except tk.TclError:
            pass
