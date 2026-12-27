"""Reusable building blocks for the settings pages."""

from __future__ import annotations

from typing import Callable, Dict, Optional

import customtkinter as ctk

from gui import theme

_WHEEL_PIXELS = 0.6  # Per wheel unit; a notch is 120 units


class Page(ctk.CTkScrollableFrame):
    """A scrolling page with a heading."""

    def __init__(self, master, title: str, subtitle: str = "") -> None:
        super().__init__(
            master, fg_color="transparent", corner_radius=0,
            scrollbar_button_color=theme.RAISED_HOVER, scrollbar_button_hover_color=theme.MUTED,
        )
        self._scrollbar.configure(width=12)
        self._scroll_rest = 0.0
        for part in (self, self._parent_canvas):
            part.bind("<Configure>", lambda _e: self.after_idle(self._update_scrollbar), add="+")
        ctk.CTkLabel(
            self, text=title, font=theme.font(24, bold=True), text_color=theme.TEXT, anchor="w"
        ).pack(fill="x", padx=24, pady=(18, 0))
        if subtitle:
            ctk.CTkLabel(
                self, text=subtitle, font=theme.font(13), text_color=theme.MUTED,
                anchor="w", justify="left",
            ).pack(fill="x", padx=24, pady=(0, 2))

    def _update_scrollbar(self) -> None:
        """Show the scrollbar only when there is something to scroll."""
        if self._parent_canvas.yview() == (0.0, 1.0):
            self._scrollbar.grid_remove()
        else:
            self._scrollbar.grid()

    def _mouse_wheel_all(self, event) -> None:
        """Replaces customtkinter's handler, which is slow and drops small steps."""
        if not self._check_if_valid_scroll(event.widget) or self._parent_canvas.yview() == (0.0, 1.0):
            return
        self._scroll_rest -= event.delta * _WHEEL_PIXELS * self._get_widget_scaling()
        pixels = int(self._scroll_rest)
        self._scroll_rest -= pixels
        self._parent_canvas.yview("scroll", pixels, "units")

    def _check_if_valid_scroll(self, widget) -> bool:
        if isinstance(widget, str):  # A menu that Tk made itself
            return False
        if isinstance(widget, ctk.CTkSlider):
            widget = widget.master
        return super()._check_if_valid_scroll(widget)

    def on_show(self) -> None:
        """Called each time the page becomes visible."""


class Card(ctk.CTkFrame):
    """A titled group of settings."""

    def __init__(self, master, title: str = "") -> None:
        super().__init__(
            master, fg_color=theme.CARD, corner_radius=12, border_width=1,
            border_color=theme.BORDER,
        )
        if title:
            ctk.CTkLabel(
                self, text=title, font=theme.font(14, bold=True), text_color=theme.TEXT, anchor="w"
            ).pack(fill="x", padx=18, pady=(12, 2))

    def place_on(self, **options) -> "Card":
        self.pack(fill="x", padx=24, pady=(12, 0), **options)
        return self


class SettingRow(ctk.CTkFrame):
    """A name and explanation on the left, a control on the right."""

    def __init__(self, card: Card, title: str, hint: str = "") -> None:
        super().__init__(card, fg_color="transparent")
        self.pack(fill="x", padx=18, pady=(6, 10))
        self.grid_columnconfigure(0, weight=1)
        words = ctk.CTkFrame(self, fg_color="transparent")
        words.grid(row=0, column=0, sticky="ew", padx=(0, 16))
        ctk.CTkLabel(
            words, text=title, font=theme.font(13), text_color=theme.TEXT, anchor="w", height=20
        ).pack(fill="x")
        if hint:
            ctk.CTkLabel(
                words, text=hint, font=theme.font(12), text_color=theme.MUTED, anchor="w",
                justify="left", height=18, wraplength=350,
            ).pack(fill="x")

    def refresh(self, value) -> None:
        """Show a value that changed elsewhere, without reporting it back."""


class SwitchRow(SettingRow):
    def __init__(self, card, title, hint, value: bool, command: Callable[[bool], None]) -> None:
        super().__init__(card, title, hint)
        self._switch = ctk.CTkSwitch(
            self, text="", width=46, progress_color=theme.ACCENT,
            command=lambda: command(bool(self._switch.get())),
        )
        self._switch.grid(row=0, column=1, sticky="e")
        self.refresh(value)

    def refresh(self, value) -> None:
        (self._switch.select if value else self._switch.deselect)()


class SliderRow(SettingRow):
    def __init__(
        self, card, title, hint, value: float, low: float, high: float,
        command: Callable[[float], None], show: Callable[[float], str], step: float,
    ) -> None:
        super().__init__(card, title, hint)
        self._show = show
        self._value = ctk.CTkLabel(
            self, text="", width=58, font=theme.font(13, bold=True), text_color=theme.TEXT, anchor="e"
        )
        self._value.grid(row=0, column=2, sticky="e")

        def changed(raw: float) -> None:
            amount = round(round(raw / step) * step, 4)
            self._value.configure(text=show(amount))
            command(amount)

        self._slider = ctk.CTkSlider(
            self, from_=low, to=high, number_of_steps=round((high - low) / step), width=200,
            command=changed, progress_color=theme.ACCENT, button_color=theme.ACCENT,
            button_hover_color=theme.ACCENT_HOVER, fg_color=theme.RAISED,
        )
        # Scrolling the page must not change a setting the pointer passes over.
        self._slider._canvas.unbind("<MouseWheel>")
        self._slider.grid(row=0, column=1, sticky="e")
        self.refresh(value)

    def refresh(self, value) -> None:
        self._slider.set(value)
        self._value.configure(text=self._show(value))


class ChoiceRow(SettingRow):
    """Pick one of a few named options."""

    def __init__(self, card, title, hint, value, options: Dict, command: Callable) -> None:
        super().__init__(card, title, hint)
        self._options = options
        keys = {label: key for key, label in options.items()}
        width = sum(28 + 7 * len(label) for label in keys)
        self._buttons = segmented(self, list(keys), lambda label: command(keys[label]), width)
        self._buttons.grid(row=0, column=1, sticky="e")
        self.refresh(value)

    def refresh(self, value) -> None:
        self._buttons.set(self._options.get(value, ""))


def segmented(master, labels, command, width: int = 300) -> ctk.CTkSegmentedButton:
    return ctk.CTkSegmentedButton(
        master, values=labels, command=command, width=width, dynamic_resizing=False, font=theme.font(12), height=32,
        fg_color=theme.RAISED, unselected_color=theme.RAISED,
        unselected_hover_color=theme.RAISED_HOVER, selected_color=theme.SELECTED,
        selected_hover_color=theme.SELECTED, text_color=theme.TEXT,
    )


def button(
    master, text: str, command, icon: Optional[str] = None, primary: bool = False, width: int = 110
) -> ctk.CTkButton:
    ink = theme.ON_ACCENT if primary else theme.TEXT
    return ctk.CTkButton(
        master, text=text, command=command, width=width, height=36, corner_radius=8,
        font=theme.font(13, bold=primary), text_color=ink,
        image=theme.glyph(icon, 16, ink) if icon else None,
        fg_color=theme.ACCENT if primary else theme.RAISED,
        hover_color=theme.ACCENT_HOVER if primary else theme.RAISED_HOVER,
    )
