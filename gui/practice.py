"""A short guided practice for every mouse gesture."""

from __future__ import annotations

import math
import random
import tkinter as tk
from typing import List, Tuple

import customtkinter as ctk

from gui import theme
from gui.widgets import Card, Page, button

# (key, emoji, title, instruction)
STEPS: List[Tuple[str, str, str, str]] = [
    ("click", "\U0001F90F", "Left click", "Point at the circle, then touch your thumb to your index fingertip."),
    ("double", "\U0001F90F", "Double-click", "Pinch twice, quickly, on the circle."),
    ("right", "\u270c", "Right click", "Point at the circle, then raise your middle finger too."),
    ("drag", "\U0001F90F", "Drag", "Pinch the circle, keep holding, and carry it into the ring."),
    ("scroll", "", "Scroll", "Raise three fingers, then move your hand up or down."),
]
_RADIUS = 34
_SCROLL_GOAL = 12  # Wheel notches


class PracticePage(Page):
    """Walks through each gesture with something to aim at."""

    def __init__(self, master) -> None:
        super().__init__(master, "Practice", "Try each gesture here. A real mouse works too.")
        self._step = 0
        self._target = (0.0, 0.0)
        self._goal = (0.0, 0.0)
        self._grab = None
        self._scrolled = 0.0

        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=24, pady=(14, 8))
        self._picture = ctk.CTkLabel(head, text="", width=48)
        self._picture.pack(side="left", padx=(0, 12))
        words = ctk.CTkFrame(head, fg_color="transparent")
        words.pack(side="left", fill="x", expand=True)
        self._title = ctk.CTkLabel(
            words, text="", font=theme.font(16, bold=True), text_color=theme.TEXT, anchor="w", height=22
        )
        self._title.pack(fill="x")
        self._hint = ctk.CTkLabel(
            words, text="", font=theme.font(13), text_color=theme.MUTED, anchor="w", height=20
        )
        self._hint.pack(fill="x")
        self._skip = button(head, "Skip", self._next, width=80)
        self._skip.pack(side="right")

        board = Card(self)
        board.pack(fill="x", padx=24, pady=(4, 16))
        self._canvas = tk.Canvas(board, height=480, highlightthickness=0, bd=0)
        self._canvas.pack(fill="x", padx=12, pady=12)
        self._canvas.bind("<Configure>", lambda _e: self.restart_step())
        self._canvas.bind("<ButtonPress-1>", self._on_press)
        self._canvas.bind("<B1-Motion>", self._on_motion)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self._canvas.bind("<Double-Button-1>", lambda e: self._try("double", e))
        self._canvas.bind("<ButtonPress-3>", lambda e: self._try("right", e))
        self._canvas.bind("<MouseWheel>", self._on_wheel)

    @property
    def step(self) -> str:
        return STEPS[self._step][0] if self._step < len(STEPS) else "done"

    def on_show(self) -> None:
        self.restart_step()

    def restart_step(self) -> None:
        """Place a fresh target and redraw."""
        width = max(self._canvas.winfo_width(), 300)
        height = max(self._canvas.winfo_height(), 200)
        edge = _RADIUS + 30
        self._target = (random.uniform(edge, width * 0.4), random.uniform(edge, height - edge))
        self._goal = (random.uniform(width * 0.65, width - edge), random.uniform(edge, height - edge))
        if self.step in ("click", "double", "right") and random.random() < 0.5:
            self._target = self._goal
        self._grab = None
        self._scrolled = 0.0

        if self.step == "done":
            self._title.configure(text="All done")
            self._hint.configure(text="Every gesture works. Go again any time to build speed.")
            self._picture.configure(image=theme.emoji("\U0001F389", 40))
            self._skip.configure(text="Go again")
        else:
            _, picture, title, hint = STEPS[self._step]
            self._title.configure(text=f"{self._step + 1} of {len(STEPS)}: {title}")
            self._hint.configure(text=hint)
            image = theme.emoji(picture, 40) if picture else theme.glyph("scroll", 32, theme.ACCENT)
            self._picture.configure(image=image)
            self._skip.configure(text="Skip")
        self._draw()

    def _next(self) -> None:
        self._step = self._step + 1 if self._step < len(STEPS) else 0
        self.restart_step()

    # ── Input ────────────────────────────────────────────────────────────

    def _hits(self, event, reach: float = 1.0) -> bool:
        return math.dist((event.x, event.y), self._target) <= _RADIUS * reach

    def _try(self, step: str, event) -> None:
        if self.step == step and self._hits(event):
            self._next()

    def _on_press(self, event) -> None:
        if self.step == "drag" and self._hits(event):
            self._grab = (self._target[0] - event.x, self._target[1] - event.y)

    def _on_motion(self, event) -> None:
        if self._grab is not None:
            self._target = (event.x + self._grab[0], event.y + self._grab[1])
            self._draw()

    def _on_release(self, event) -> None:
        if self.step == "click":
            self._try("click", event)
        elif self._grab is not None:
            self._grab = None
            if math.dist(self._target, self._goal) <= _RADIUS * 0.8:
                self._next()

    def _on_wheel(self, event) -> str:
        if self.step == "scroll":
            self._scrolled += abs(event.delta) / 120.0
            if self._scrolled >= _SCROLL_GOAL:
                self._next()
            else:
                self._draw()
        return "break"

    # ── Drawing ──────────────────────────────────────────────────────────

    def _draw(self) -> None:
        canvas = self._canvas
        canvas.delete("all")
        canvas.configure(bg=theme.pick(theme.CARD))
        accent, quiet = theme.pick(theme.ACCENT), theme.pick(theme.RAISED_HOVER)
        width, height = canvas.winfo_width(), canvas.winfo_height()

        def disc(center, radius, **style) -> None:
            x, y = center
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius, **style)

        if self.step == "scroll":
            left, right, y = width * 0.2, width * 0.8, height / 2
            filled = left + (right - left) * min(self._scrolled / _SCROLL_GOAL, 1.0)
            canvas.create_line(left, y, right, y, width=14, fill=quiet, capstyle="round")
            if self._scrolled:
                canvas.create_line(left, y, filled, y, width=14, fill=accent, capstyle="round")
        elif self.step == "done":
            canvas.create_text(
                width / 2, height / 2, text="✓", fill=accent, font=("Segoe UI", 72, "bold")
            )
        else:
            if self.step == "drag":
                disc(self._goal, _RADIUS * 1.4, outline=accent, width=3, dash=(6, 5))
            disc(self._target, _RADIUS, fill=accent, outline="")
            if self.step == "double":
                disc(self._target, _RADIUS * 0.55, outline=theme.pick(theme.CARD), width=3)
