"""PnP (Picture-in-Picture) overlay window for HandCursor.

A small, always-on-top, semi-transparent, borderless floating window
that shows a live camera thumbnail and the current gesture indicator.
Draggable by clicking and moving anywhere on the window.  Right-click
to close and return to the main window.
"""

from __future__ import annotations

import logging
import tkinter as tk
from typing import TYPE_CHECKING, Callable, Optional

from PIL import Image, ImageTk

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Overlay dimensions
OVERLAY_WIDTH = 200
OVERLAY_HEIGHT = 170  # 150 for preview + 20 for gesture text
PREVIEW_WIDTH = 200
PREVIEW_HEIGHT = 150


class OverlayWindow:
    """Borderless always-on-top floating preview window.

    Parameters
    ----------
    master:
        The root Tk (or CTk) instance that owns this overlay.
    opacity:
        Window opacity (0.0 fully transparent – 1.0 fully opaque).
    on_close:
        Callback invoked when the user right-clicks to close the
        overlay (typically restores the main window).
    """

    def __init__(
        self,
        master: tk.Tk,
        opacity: float = 0.85,
        on_close: Optional[Callable[[], None]] = None,
    ) -> None:
        self._master = master
        self._on_close = on_close
        self._drag_data = {"x": 0, "y": 0}

        # ── Toplevel setup ───────────────────────────────────────────────
        self._win = tk.Toplevel(master)
        self._win.overrideredirect(True)
        self._win.wm_attributes("-topmost", True)
        try:
            self._win.wm_attributes("-alpha", max(0.1, min(opacity, 1.0)))
        except tk.TclError:
            pass  # alpha unsupported on some Linux WMs

        self._win.configure(bg="#1a1a2e")
        self._win.geometry(f"{OVERLAY_WIDTH}x{OVERLAY_HEIGHT}")

        # Position in bottom-right corner of the screen
        screen_w = self._win.winfo_screenwidth()
        screen_h = self._win.winfo_screenheight()
        x = screen_w - OVERLAY_WIDTH - 20
        y = screen_h - OVERLAY_HEIGHT - 60
        self._win.geometry(f"+{x}+{y}")

        # ── Canvas for the preview image ─────────────────────────────────
        self._canvas = tk.Canvas(
            self._win,
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            bg="#1a1a2e",
            highlightthickness=0,
        )
        self._canvas.pack(side=tk.TOP)

        # Placeholder image reference kept alive
        self._photo: Optional[ImageTk.PhotoImage] = None
        self._image_id = self._canvas.create_image(
            PREVIEW_WIDTH // 2, PREVIEW_HEIGHT // 2, anchor=tk.CENTER
        )

        # ── Gesture label at the bottom ──────────────────────────────────
        self._gesture_label = tk.Label(
            self._win,
            text="Gesture: —",
            fg="#00d4aa",
            bg="#1a1a2e",
            font=("Segoe UI", 9),
            anchor="w",
        )
        self._gesture_label.pack(fill=tk.X, padx=6, pady=(0, 4))

        # ── Border accent ────────────────────────────────────────────────
        # A subtle 1 px coloured border using a frame trick
        self._win.configure(highlightbackground="#00d4aa", highlightthickness=1)

        # ── Drag bindings ────────────────────────────────────────────────
        for widget in (self._canvas, self._gesture_label, self._win):
            widget.bind("<ButtonPress-1>", self._on_drag_start)
            widget.bind("<B1-Motion>", self._on_drag_motion)
            widget.bind("<ButtonPress-3>", self._on_right_click)

    # ── Public API ───────────────────────────────────────────────────────

    def update_frame(self, pil_image: Image.Image) -> None:
        """Update the preview with a new PIL Image (resized internally)."""
        try:
            thumb = pil_image.resize(
                (PREVIEW_WIDTH, PREVIEW_HEIGHT), Image.LANCZOS
            )
            self._photo = ImageTk.PhotoImage(thumb)
            self._canvas.itemconfig(self._image_id, image=self._photo)
        except Exception:
            pass  # Silently skip if window is closing

    def update_gesture(self, gesture_name: str) -> None:
        """Update the current gesture indicator text with dynamic color feedback."""
        try:
            col = "#00d4aa"
            if "Click" in gesture_name:
                col = "#f1c40f"
            elif "Drag" in gesture_name:
                col = "#e67e22"
            elif "Fist" in gesture_name:
                col = "#e74c3c"
            elif "Swipe" in gesture_name:
                col = "#9b59b6"
            self._gesture_label.configure(text=f"🖐 {gesture_name}", fg=col)
        except tk.TclError:
            pass

    def close(self) -> None:
        """Destroy the overlay window."""
        try:
            self._win.destroy()
        except tk.TclError:
            pass
        logger.info("PnP overlay closed.")

    @property
    def is_alive(self) -> bool:
        """Return True if the overlay window still exists."""
        try:
            return self._win.winfo_exists()
        except tk.TclError:
            return False

    # ── Drag logic ───────────────────────────────────────────────────────

    def _on_drag_start(self, event: tk.Event) -> None:
        self._drag_data["x"] = event.x
        self._drag_data["y"] = event.y

    def _on_drag_motion(self, event: tk.Event) -> None:
        dx = event.x - self._drag_data["x"]
        dy = event.y - self._drag_data["y"]
        x = self._win.winfo_x() + dx
        y = self._win.winfo_y() + dy
        self._win.geometry(f"+{x}+{y}")

    def _on_right_click(self, event: tk.Event) -> None:
        self.close()
        if self._on_close:
            self._on_close()
