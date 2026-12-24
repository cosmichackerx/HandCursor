"""The Alter Cam tab: use a phone as the camera through its USB cable."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import customtkinter as ctk

from core import phone_camera
from gui import theme
from gui.widgets import Card, Page, button

if TYPE_CHECKING:
    from gui.app import HandCursorApp

logger = logging.getLogger(__name__)

_CHECK_INTERVAL_MS = 2000

_STEPS = {
    "direct": (
        "On the phone, open Settings, About phone, and tap Build number seven times.",
        "In Developer options, turn on USB debugging.",
        "Plug the phone into this PC, then tap Allow on the phone.",
        "Choose Phone above and press Start. Keep the phone unlocked.",
    ),
    "app": (
        "Install IP Webcam from the Play Store, open it and tap Start server.",
        "In the phone's Developer options, turn on USB debugging. To show that menu, "
        "tap Build number seven times in Settings, About phone.",
        "Plug the phone into this PC, then tap Allow on the phone.",
        "Choose Phone above and press Start.",
    ),
}


class AlterCamPage(Page):
    """Shows whether a phone is ready and offers the one-time setup."""

    def __init__(self, master, app: "HandCursorApp") -> None:
        super().__init__(
            master, "Alter Cam", "No camera on this PC? Use an Android phone through its USB cable."
        )
        self._app = app
        self._checking = False
        self._installing = False
        self._check_job = None

        self.source_card = Card(self, "Camera").place_on()
        status = ctk.CTkFrame(self.source_card, fg_color="transparent")
        status.pack(side="bottom", fill="x", padx=18, pady=(0, 14))
        self._status = ctk.CTkLabel(
            status, text="", font=theme.font(13), anchor="w", justify="left", wraplength=420
        )
        self._status.pack(side="left", fill="x", expand=True)
        self._setup = button(status, "Set up (11 MB)", self._install, primary=True, width=130)

        steps = Card(self, "Connect your phone").place_on()
        self._steps = [
            ctk.CTkLabel(
                steps, text="", font=theme.font(13), text_color=theme.TEXT, anchor="w",
                justify="left", wraplength=600,
            )
            for _ in range(4)
        ]
        for label in self._steps:
            label.pack(fill="x", padx=18, pady=3)
        ctk.CTkFrame(steps, fg_color="transparent", height=6).pack(pady=(0, 3))

        self.options_card = Card(self, "Phone options").place_on()
        ctk.CTkLabel(
            self, font=theme.font(12), text_color=theme.MUTED, anchor="w", justify="left", wraplength=640,
            text="iPhone, or a phone with its own USB webcam mode: once Windows lists it as a camera, "
            "choose it in the Camera tab instead.",
        ).pack(fill="x", padx=26, pady=(12, 16))
        self.show_mode()

    def on_show(self) -> None:
        self._check()

    def show_mode(self) -> None:
        """Match the steps to the chosen connection."""
        for number, (label, text) in enumerate(
            zip(self._steps, _STEPS[self._app.config.phone_mode]), start=1
        ):
            label.configure(text=f"{number}.  {text}")

    def _show_status(self, text: str, color: theme.Color) -> None:
        self._status.configure(text=f"●  {text}", text_color=color)

    # ── Phone check ──────────────────────────────────────────────────────

    def _check(self) -> None:
        """Look for the phone every two seconds while this tab is open."""
        if self._check_job is not None:
            self.after_cancel(self._check_job)
            self._check_job = None
        if self._app._view.current != "phone":
            return
        self._check_job = self.after(_CHECK_INTERVAL_MS, self._check)
        if self._installing or self._checking:
            return
        if phone_camera.needs_setup(self._app.config.phone_mode):
            self._show_status(
                "Needs a one-time download of scrcpy, a free tool, from github.com.", theme.WARNING
            )
            self._setup.pack(side="right", padx=(12, 0))
            return
        self._setup.pack_forget()
        self._checking = True
        threading.Thread(target=self._look_for_phone, daemon=True, name="PhoneCheck").start()

    def _look_for_phone(self) -> None:
        try:
            result = f"{phone_camera.find_phone()[1]} is connected", theme.ACCENT
        except phone_camera.PhoneError as exc:
            result = str(exc), theme.WARNING
        except Exception:
            logger.exception("Phone check failed.")
            result = "Couldn't check for a phone.", theme.DANGER
        self._app._call_ui(lambda: self._finish_check(*result))

    def _finish_check(self, text: str, color: theme.Color) -> None:
        self._checking = False
        if self._installing:
            return
        streaming = self._app.phone_problem()
        if color == theme.ACCENT and streaming is not None:
            text, color = (streaming, theme.WARNING) if streaming else (f"{text} and streaming", color)
        self._show_status(text, color)

    # ── Setup ────────────────────────────────────────────────────────────

    def _install(self) -> None:
        self._installing = True
        self._setup.configure(state="disabled")
        self._show_status("Downloading…", theme.WARNING)
        threading.Thread(target=self._run_install, daemon=True, name="PhoneSetup").start()

    def _run_install(self) -> None:
        shown = -1

        def progress(done: float) -> None:
            nonlocal shown
            if int(done * 100) != shown:
                shown = int(done * 100)
                text = f"Downloading… {shown}%"
                self._app._call_ui(lambda: self._show_status(text, theme.WARNING))

        problem = ""
        try:
            phone_camera.install_tools(progress)
        except phone_camera.PhoneError as exc:
            problem = str(exc)
        except Exception:
            logger.exception("Phone setup failed.")
            problem = "Setup couldn't finish. Check that this folder can be written to, then try again."
        self._app._call_ui(lambda: self._finish_install(problem))

    def _finish_install(self, problem: str) -> None:
        self._installing = False
        self._setup.configure(state="normal")
        if problem:
            self._show_status(problem, theme.DANGER)
        else:
            self._show_status("Phone support is ready.", theme.ACCENT)
            self._check()
