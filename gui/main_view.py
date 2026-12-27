"""The main window's contents: a sidebar of tabs and the page for each one."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

import customtkinter as ctk

from core.hotkey import HOTKEY_LABEL
from gui import theme
from gui.ai_lab import AiLabPage
from gui.alter_cam import AlterCamPage
from gui.practice import PracticePage
from gui.widgets import Card, ChoiceRow, Page, SliderRow, SwitchRow, button, segmented

if TYPE_CHECKING:
    from gui.app import HandCursorApp

PREVIEW_W, PREVIEW_H = 440, 330

# Cursor speed and steadiness that suit each other.
PRESETS = {"Precise": (1.0, 0.6), "Balanced": (1.6, 0.4), "Fast": (2.5, 0.2)}

# (key, emoji, name, how to do it)
GESTURES = [
    ("pointer", "\u261d", "Move cursor", "Point with your index finger. Slow is precise, fast crosses the screen."),
    ("left_click", "\U0001F90F", "Left click and drag", "Touch thumb to index fingertip and let go. Pinch twice to double-click. Hold and move to drag."),
    ("right_click", "\u270c", "Right click", "While pointing, raise your middle finger too."),
    ("scroll", "", "Scroll", "Raise three fingers, then move your hand up or down. Further is faster."),
    ("drag", "\u270a", "Move window", "Point at a window, close your fist, move it, then open your hand."),
    ("minimize", "\U0001F590", "Minimize window", "Hold your hand open, then swipe down."),
    ("show_task_view", "\U0001F450", "Show all windows", "Hold both hands open."),
    ("virtual_keyboard", "\u2328", "On-screen keyboard", "Start with an open hand low in view and raise it straight up."),
]

GESTURE_EMOJI = {
    "Moving cursor": "\u261d", "Left click": "\U0001F90F", "Right click": "\u270c",
    "Moving window": "\u270a", "Open hand": "\U0001F590", "Minimize window": "\U0001F590",
}

TABS = [
    ("home", "Home"), ("gestures", "Gestures"), ("practice", "Practice"), ("lab", "AI Lab"),
    ("cursor", "Cursor"),
    ("keyboard", "Keyboard"), ("camera", "Camera"),
    ("phone", "Alter Cam"), ("general", "General"),
]


def percent(value: float) -> str:
    return f"{value * 100:.0f}%"


class MainView(ctk.CTkFrame):
    """Draws app state and reports user choices through ``app.set_option``."""

    def __init__(self, app: "HandCursorApp") -> None:
        super().__init__(app, fg_color=theme.BACKGROUND, corner_radius=0)
        self._app = app
        self._rows: Dict[str, object] = {}
        self._gesture_rows: Dict[str, SwitchRow] = {}
        self._shown_gesture = ""
        self.current = "home"

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()

        self._pages: Dict[str, Page] = {
            "home": self._build_home(),
            "gestures": self._build_gestures(),
            "practice": PracticePage(self),
            "lab": self._build_lab(),
            "cursor": self._build_cursor(),
            "keyboard": self._build_keyboard(),
            "camera": self._build_camera(),
            "phone": self._build_phone(),
            "general": self._build_general(),
        }
        self.show_tab("home")
        self.show_state("stopped")

    # ── Sidebar ──────────────────────────────────────────────────────────

    def _build_sidebar(self) -> None:
        bar = ctk.CTkFrame(self, fg_color=theme.SIDEBAR, corner_radius=0, width=196)
        bar.grid(row=0, column=0, sticky="ns")
        bar.pack_propagate(False)

        icon = theme.app_icon(128)
        ctk.CTkLabel(
            bar, text="  HandCursor", compound="left", font=theme.font(16, bold=True),
            image=ctk.CTkImage(light_image=icon, dark_image=icon, size=(32, 32)),
            text_color=theme.TEXT, anchor="w",
        ).pack(fill="x", padx=16, pady=(18, 16))

        self._tabs: Dict[str, ctk.CTkButton] = {}
        for key, label in TABS:
            tab = ctk.CTkButton(
                bar, text=f"  {label}", image=theme.glyph(key, 18), anchor="w", height=38,
                corner_radius=8, fg_color="transparent", hover_color=theme.RAISED,
                text_color=theme.TEXT, font=theme.font(13),
                command=lambda name=key: self.show_tab(name),
            )
            tab.pack(fill="x", padx=10, pady=1)
            self._tabs[key] = tab

        self.start_button = button(bar, "Start", self._app._toggle_start_pause, "play", primary=True)
        self.start_button.pack(side="bottom", fill="x", padx=14, pady=(8, 16))
        self._state = ctk.CTkLabel(
            bar, text="", font=theme.font(13, bold=True), anchor="w", height=20
        )
        self._state.pack(side="bottom", fill="x", padx=18)

    def show_tab(self, name: str) -> None:
        self._pages[self.current].grid_forget()
        self._tabs[self.current].configure(fg_color="transparent", font=theme.font(13))
        self.current = name
        self._tabs[name].configure(fg_color=theme.ACTIVE_TAB, font=theme.font(13, bold=True))
        self._pages[name].grid(row=0, column=1, sticky="nsew")
        self._pages[name].on_show()

    # ── Home ─────────────────────────────────────────────────────────────

    def _build_home(self) -> Page:
        page = Page(self, "Home")
        self._notice = ctk.CTkLabel(
            page, text="", font=theme.font(13), text_color=theme.DANGER, anchor="w",
            justify="left", wraplength=700,
        )

        body = self._home_body = ctk.CTkFrame(page, fg_color="transparent")
        body.pack(fill="x", padx=24, pady=(12, 0))
        body.grid_columnconfigure(1, weight=1)

        video = ctk.CTkFrame(
            body, fg_color=theme.CARD, corner_radius=12, border_width=1, border_color=theme.BORDER
        )
        video.grid(row=0, column=0, sticky="n")
        self._preview = ctk.CTkLabel(
            video, text="", width=PREVIEW_W, height=PREVIEW_H, font=theme.font(14),
            text_color=theme.MUTED,
        )
        self._preview.pack(padx=8, pady=8)

        side = ctk.CTkFrame(body, fg_color="transparent")
        side.grid(row=0, column=1, sticky="nsew", padx=(14, 0))
        now = Card(side)
        now.pack(fill="x")
        self._gesture_picture = ctk.CTkLabel(now, text="", width=64, height=64)
        self._gesture_picture.pack(pady=(20, 6))
        self._gesture = ctk.CTkLabel(
            now, text="", font=theme.font(16, bold=True), text_color=theme.TEXT, wraplength=190
        )
        self._gesture.pack(padx=12)
        self._detail = ctk.CTkLabel(now, text="", font=theme.font(12), text_color=theme.MUTED)
        self._detail.pack(padx=12, pady=(0, 16))

        self.pause_button = button(side, "Pause", self._app._toggle_pause, "pause")
        self.pause_button.pack(fill="x", pady=(12, 0))
        self.mini_button = button(side, "Mini view", self._app._toggle_pnp, "mini")
        self.mini_button.pack(fill="x", pady=(8, 0))
        ctk.CTkLabel(
            side, text=f"{HOTKEY_LABEL} starts or\nstops tracking from any app.",
            font=theme.font(12), text_color=theme.MUTED, justify="left", anchor="w",
        ).pack(fill="x", pady=(14, 0))

        feel = Card(page, "Cursor feel").place_on()
        self._home_presets = self._add_presets(feel)
        ctk.CTkFrame(page, fg_color="transparent", height=16).pack()
        return page

    def _add_presets(self, card: Card) -> ctk.CTkSegmentedButton:
        buttons = segmented(card, list(PRESETS), self._apply_preset)
        buttons.pack(fill="x", padx=18, pady=(4, 14))
        return buttons

    def _apply_preset(self, name: str) -> None:
        speed, smoothing = PRESETS[name]
        self._app.set_option("cursor_sensitivity", speed)
        self._app.set_option("smoothing_factor", smoothing)
        self.refresh_options()

    # ── Gestures ─────────────────────────────────────────────────────────

    def _build_gestures(self) -> Page:
        page = Page(self, "Gestures", "Switch off any gesture you don't use.")
        card = Card(page).place_on()
        ctk.CTkFrame(card, fg_color="transparent", height=4).pack(pady=2)
        enabled = self._app.config.gestures_enabled
        for key, picture, name, how in GESTURES:
            line = ctk.CTkFrame(card, fg_color="transparent")
            line.pack(fill="x", padx=3)  # Clear of the card's rounded border
            image = theme.emoji(picture, 34) if picture else theme.glyph("scroll", 28, theme.ACCENT)
            ctk.CTkLabel(line, text="", image=image, width=44).pack(side="left", padx=(16, 0))
            row = SwitchRow(
                line, name, how, enabled.get(key, True),
                lambda on, gesture=key: self._app.set_gesture(gesture, on),
            )
            row.pack_configure(side="left", expand=True, padx=(10, 18))
            self._gesture_rows[key] = row
        ctk.CTkFrame(card, fg_color="transparent", height=4).pack(pady=2)
        ctk.CTkFrame(page, fg_color="transparent", height=16).pack()
        return page

    # ── Settings pages ───────────────────────────────────────────────────

    def _option(self, row_type, card, name: str, title: str, hint: str, *args, **kwargs) -> None:
        """Add a control tied to one setting."""
        def changed(value) -> None:
            self._app.set_option(name, value)
            self._refresh_presets()

        if row_type is SliderRow:
            low, high, show, step = args
            row = SliderRow(
                card, title, hint, getattr(self._app.config, name), low, high, changed, show, step
            )
        elif row_type is ChoiceRow:
            row = ChoiceRow(card, title, hint, getattr(self._app.config, name), args[0], changed)
        else:
            row = SwitchRow(card, title, hint, getattr(self._app.config, name), changed)
        self._rows[name] = row

    def _build_cursor(self) -> Page:
        page = Page(self, "Cursor", "Changes apply right away.")
        card = Card(page, "Movement").place_on()
        self._cursor_presets = self._add_presets(card)
        self._option(SliderRow, card, "cursor_sensitivity", "Speed", "", 0.5, 3.0, lambda v: f"{v:.1f}x", 0.1)
        self._option(SliderRow, card, "smoothing_factor", "Steadiness", "Higher hides hand shake but follows a little later.", 0.0, 1.0, percent, 0.05)
        self._option(ChoiceRow, card, "cursor_mode", "Style", "Trackpad moves relative to your hand. Direct ties each hand position to a spot on screen.", {"trackpad": "Trackpad", "direct": "Direct"})
        self._option(SliderRow, card, "interaction_margin", "Camera border", "Higher needs less hand travel to cross the screen.", 0.05, 0.30, percent, 0.01)

        card = Card(page, "Clicking").place_on()
        self._option(SliderRow, card, "pinch_threshold", "Pinch reach", "Lower it if clicks happen by accident. Raise it if pinches are missed.", 10, 80, lambda v: f"{v:.0f}", 1)
        meter = ctk.CTkFrame(card, fg_color="transparent")
        meter.pack(fill="x", padx=18, pady=(0, 14))
        self._pinch_bar = ctk.CTkProgressBar(
            meter, height=10, fg_color=theme.RAISED, progress_color=theme.MUTED
        )
        self._pinch_bar.pack(fill="x")
        self._pinch_bar.set(0)
        self._pinch_text = ctk.CTkLabel(
            meter, text="", font=theme.font(12), text_color=theme.MUTED, anchor="w"
        )
        self._pinch_text.pack(fill="x", pady=(4, 0))
        self._option(SwitchRow, card, "click_sound", "Click sound", "Play a soft tick with each click.")

        card = Card(page, "Scrolling").place_on()
        self._option(SliderRow, card, "scroll_sensitivity", "Scroll speed", "", 1, 10, lambda v: f"{v:.0f}", 1)
        ctk.CTkFrame(page, fg_color="transparent", height=16).pack()
        return page

    def _build_keyboard(self) -> Page:
        page = Page(self, "Keyboard", "Raise an open hand from low in view to bring up the on-screen keyboard.")
        card = Card(page, "Typing").place_on()
        self._option(ChoiceRow, card, "keyboard_mode", "Style", "Fingertips: bend a finger over a key. Palm: move one hand to choose, pinch to press.", {"touch": "Fingertips", "palm": "Palm"})
        self._option(SwitchRow, card, "keyboard_click_sound", "Key sound", "Play a tick with each key.")
        card = Card(page, "Opening and closing").place_on()
        self._option(SliderRow, card, "keyboard_raise_distance", "Raise height", "How far your hand must rise. Raise it if the keyboard opens by accident.", 0.10, 0.40, percent, 0.01)
        self._option(SliderRow, card, "keyboard_auto_hide_seconds", "Close after", "Time without a hand in view.", 1.0, 10.0, lambda v: f"{v:.1f} s", 0.5)
        self._option(SliderRow, card, "keyboard_opacity", "Opacity", "", 0.3, 0.98, percent, 0.01)
        return page

    def _build_camera(self) -> Page:
        page = Page(self, "Camera", "Camera and detection changes restart tracking for a moment.")
        card = Card(page, "Camera").place_on()
        self._option(ChoiceRow, card, "camera_index", "Device", "1 is usually the built-in camera. To use a phone, open Alter Cam.", {i: str(i + 1) for i in range(4)})
        self._option(SwitchRow, card, "show_camera_preview", "Show preview", "Turn off to leave more power for tracking.")
        card = Card(page, "Detection").place_on()
        self._option(SliderRow, card, "detection_confidence", "Finding a hand", "Lower it if your hand isn't found, for example in dim light. Raise it if other things are mistaken for a hand.", 0.10, 0.95, percent, 0.05)
        self._option(SliderRow, card, "tracking_confidence", "Following a hand", "Lower it if tracking drops out while you move.", 0.10, 0.95, percent, 0.05)
        return page

    def _build_phone(self) -> Page:
        page = self._phone_page = AlterCamPage(self, self._app)
        self._option(ChoiceRow, page.source_card, "camera_source", "Use", "", {"webcam": "PC camera", "phone": "Phone"})
        card = page.options_card
        self._option(ChoiceRow, card, "phone_facing", "Phone camera", "The front one lets you see the phone's screen.", {"front": "Front", "back": "Back"})
        self._option(ChoiceRow, card, "phone_rotation", "Turn picture", "Use this if the picture on Home is sideways or upside down.", {0: "0°", 90: "90°", 180: "180°", 270: "270°"})
        self._option(ChoiceRow, card, "phone_mode", "Connection", "Direct needs Android 12 or newer and no app. For older phones, use the IP Webcam app and choose front or back inside it.", {"direct": "Direct", "app": "IP Webcam app"})
        return page

    def _build_lab(self) -> Page:
        page = self._lab_page = AiLabPage(self, self._app)
        card = page.options_card
        self._option(SwitchRow, card, "signs_enabled", "Use my signs", "A trained sign does its action while tracking is on.")
        self._option(SliderRow, card, "sign_confidence", "How sure it must be", "Raise it if a sign happens by accident. Lower it if a sign is missed.", 0.50, 0.99, percent, 0.01)
        return page

    def _build_general(self) -> Page:
        page = Page(self, "General")
        card = Card(page, "Appearance").place_on()
        self._option(ChoiceRow, card, "theme", "Theme", "", {"system": "System", "light": "Light", "dark": "Dark"})
        card = Card(page, "Starting up").place_on()
        self._option(SwitchRow, card, "auto_start", "Start tracking when HandCursor opens", "Turns the camera on right away.")
        self._option(SwitchRow, card, "start_minimized", "Open in the system tray", "")
        card = Card(page, "Running").place_on()
        self._option(SwitchRow, card, "minimize_to_tray", "Minimize to the system tray", "")
        self._option(SwitchRow, card, "hotkey_enabled", "Keyboard shortcut", f"{HOTKEY_LABEL} starts or stops tracking from any app.")
        card = Card(page, "Reset").place_on()
        actions = ctk.CTkFrame(card, fg_color="transparent")
        actions.pack(fill="x", padx=18, pady=(4, 16))
        button(actions, "Restore default settings", self._app.restore_defaults, width=190).pack(side="left")
        button(actions, "Restart HandCursor", self._app._restart_app, width=160).pack(side="left", padx=(10, 0))
        ctk.CTkFrame(page, fg_color="transparent", height=16).pack()
        return page

    # ── Updates from the app ─────────────────────────────────────────────

    def refresh_options(self) -> None:
        """Show the current settings after a preset or reset."""
        for name, row in self._rows.items():
            row.refresh(getattr(self._app.config, name))
        for key, row in self._gesture_rows.items():
            row.refresh(self._app.config.gestures_enabled.get(key, True))
        self._phone_page.show_mode()
        self._refresh_presets()

    def _refresh_presets(self) -> None:
        feel = (self._app.config.cursor_sensitivity, self._app.config.smoothing_factor)
        match = next((name for name, values in PRESETS.items() if values == feel), "")
        for buttons in (self._home_presets, self._cursor_presets):
            buttons.set(match)

    def show_phone_mode(self) -> None:
        self._phone_page.show_mode()

    def show_state(self, state: str, problem: str = "") -> None:
        """Reflect stopped, starting, active or paused, with an optional problem."""
        text, color = {
            "stopped": ("Stopped", theme.MUTED),
            "starting": ("Starting…", theme.WARNING),
            "active": ("Tracking", theme.ACCENT),
            "paused": ("Paused", theme.WARNING),
        }[state]
        self._state.configure(text=f"●  {text}", text_color=color)

        is_on = state in ("active", "paused")
        ink = theme.TEXT if is_on else theme.ON_ACCENT
        self.start_button.configure(
            text="Stop" if is_on else "Start",
            image=theme.glyph("stop" if is_on else "play", 16, ink), text_color=ink,
            fg_color=theme.ACTIVE_TAB if is_on else theme.ACCENT,
            hover_color=theme.RAISED_HOVER if is_on else theme.ACCENT_HOVER,
        )
        self.pause_button.configure(
            state="normal" if is_on else "disabled",
            text="Resume" if state == "paused" else "Pause",
            image=theme.glyph("play" if state == "paused" else "pause", 16),
        )
        if problem:
            self._notice.configure(text=problem)
            self._notice.pack(fill="x", padx=24, pady=(8, 0), before=self._home_body)
            self.show_tab("home")
        else:
            self._notice.pack_forget()

        if state != "active":
            idle = {"stopped": "Press Start to begin", "starting": "Opening the camera…", "paused": "Paused"}
            self._show_gesture(idle[state], "")
            self._pinch_bar.set(0)
            self._pinch_text.configure(text="Start tracking to test your pinch here.")
        if state in ("stopped", "starting"):
            self.clear_preview()

    def clear_preview(self) -> None:
        shown = self._app.config.show_camera_preview
        self._preview.configure(
            image="", text="Your camera will appear here" if shown else "Camera preview is off"
        )
        self._lab_page.clear_preview()

    def show_frame(self, image: ctk.CTkImage) -> None:
        if self.current == "lab":
            self._lab_page.show_frame(image)
        else:
            self._preview.configure(image=image, text="")

    def show_status(self, gesture: str, detail: str, pinch: float, pinching: bool) -> None:
        self._show_gesture(gesture, detail)
        if self.current == "cursor":
            self._pinch_bar.set(pinch)
            self._pinch_bar.configure(progress_color=theme.ACCENT if pinching else theme.MUTED)
            self._pinch_text.configure(
                text="Click!" if pinching else "The bar fills as your thumb and index finger close."
            )

    def _show_gesture(self, gesture: str, detail: str) -> None:
        self._detail.configure(text=detail)
        if gesture == self._shown_gesture:
            return
        self._shown_gesture = gesture
        self._gesture.configure(text=gesture)
        picture = GESTURE_EMOJI.get(gesture)
        if picture:
            image = theme.emoji(picture, 56)
        elif gesture == "Scrolling":
            image = theme.glyph("scroll", 48, theme.ACCENT)
        else:
            image = theme.glyph("gestures", 48, theme.MUTED)
        self._gesture_picture.configure(image=image)
