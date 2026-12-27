"""Main application for HandCursor.

Camera capture and hand processing run in a background thread. The Tk thread
owns every widget: other threads reach it through queues, never directly.
"""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path
from tkinter import messagebox
from typing import Any, Callable, Optional

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageOps

# ── Project imports ──────────────────────────────────────────────────────────
from config import AppConfig
from core.camera import Camera
from core.phone_camera import PhoneCamera
from core.cursor_controller import CursorController
from core.flicker_logger import FlickerLogger
from core.focus_locator import FocusWatcher
from core.gesture_engine import Gesture, GestureEngine, GestureResult
from core.hand_tracker import HandData, HandTracker
from core.hotkey import GlobalHotkey
from core.key_click import play_key_click
from core.pointer_motion import PointerMotion
from core.sign_model import EVERYDAY, hand_points
from core.signs import (
    ACTIONS, EVERYDAY_SECONDS, TAKE_SECONDS, Recording, SignLibrary, SignRecognizer,
)
from core.touch_typing import TouchParams
from core.virtual_keyboard import KeyboardSnapshot, VirtualKeyboard
from gui import theme
from gui.keyboard_overlay import KeyboardOverlay
from gui.main_view import PREVIEW_H, PREVIEW_W, MainView
from gui.overlay import OverlayWindow
from gui.tray import TrayManager

logger = logging.getLogger(__name__)

# Drawing the preview competes with tracking for CPU, so it runs slower.
_PREVIEW_INTERVAL = 1.0 / 10.0
_STATUS_INTERVAL = 0.1

# Windows only counts a double click if both clicks land on nearly the same spot.
_DOUBLE_CLICK_SECONDS = 0.7
_DOUBLE_CLICK_RADIUS = 60

_WHEEL_NOTCH = 120
_WHEEL_STEP = 40  # Fractions of a notch scroll smoothly in modern apps

# With no hand in view, look for one less often to save power.
_IDLE_AFTER_SECONDS = 5.0
_IDLE_PAUSE_SECONDS = 0.10

# Time to get the hand ready before a sign is recorded.
_COUNTDOWN_SECONDS = 3.0

# ── Thread ↔ GUI message types ──────────────────────────────────────────────

@dataclass
class FrameMsg:
    """Carries a BGR numpy frame from the worker thread."""
    frame: np.ndarray


@dataclass
class StatusMsg:
    """Carries status metrics from the worker thread."""
    fps: float
    gesture: str
    tracking: bool
    hand_detected: bool
    hand_count: int = 0
    idle: bool = False
    pinch: float = 0.0
    pinching: bool = False


class HandCursorApp(ctk.CTk):
    """Top-level HandCursor application window."""

    # ─────────────────────────────────────────────────────────────────────
    # Construction
    # ─────────────────────────────────────────────────────────────────────

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config

        ctk.set_appearance_mode(config.theme)
        self.title("HandCursor")
        self.geometry("960x660")
        self.minsize(900, 560)
        self.configure(fg_color=theme.BACKGROUND)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        # Setting an .ico here also stops customtkinter from applying its own.
        self.iconbitmap(default=str(theme.WINDOW_ICON_PATH))
        try:
            self.bind_all("<TouchpadScroll>", self._on_fine_scroll)
        except tk.TclError:
            pass  # Tk 8 reports every scroll as MouseWheel

        # ── State ────────────────────────────────────────────────────────
        self._running = False
        self._paused = False
        self._closed = False
        self._pnp_active = False
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._msg_queue: queue.Queue[Any] = queue.Queue(maxsize=4)
        self._ui_calls: queue.SimpleQueue[Callable[[], None]] = queue.SimpleQueue()
        self._save_job: Optional[str] = None
        self._restart_job: Optional[str] = None
        self._overlay: Optional[OverlayWindow] = None
        self._camera: Optional[Camera] = None
        self._preview_wanted = True
        self._photo: Optional[ctk.CTkImage] = None

        # Core tracking, gesture recognition, and smoothing (physical pixel metrics)
        try:
            import ctypes
            screen_w = ctypes.windll.user32.GetSystemMetrics(0)
            screen_h = ctypes.windll.user32.GetSystemMetrics(1)
            if screen_w <= 0 or screen_h <= 0:
                screen_w = self.winfo_screenwidth()
                screen_h = self.winfo_screenheight()
        except Exception:
            screen_w = self.winfo_screenwidth()
            screen_h = self.winfo_screenheight()

        self._cursor_controller = CursorController()
        self._gesture_engine = GestureEngine(
            screen_width=screen_w,
            screen_height=screen_h,
            margin=getattr(self.config, "interaction_margin", 0.15),
        )
        # Anti-flicker diagnostics recorder
        self._flicker_logger = FlickerLogger()

        self._gesture_engine.set_pinch_sensitivity(self.config.pinch_threshold)
        self._pointer = PointerMotion(
            screen_w,
            screen_h,
            sensitivity=self.config.cursor_sensitivity,
            smoothing=self.config.smoothing_factor,
            mode=self.config.cursor_mode,
        )
        self._scroll_debt = 0.0
        self._last_scroll_time = 0.0
        self._gesture_engine.scroll_enabled = self._is_gesture_enabled("scroll")
        self._left_down = False
        self._last_press: tuple[float, int, int] = (float("-inf"), 0, 0)
        self._hand_tracker: Optional[HandTracker] = None
        self._lost_counter: int = 0
        self._tracking_lost_since: Optional[float] = None
        self._tracking_loss_handled = False
        self._last_hand_data: Optional[HandData] = None
        self._drag_active = False
        self._drag_blocked = False
        self._window_move_active = False
        self._drag_result_anchor: Optional[tuple[float, float]] = None
        self._drag_cursor_anchor: Optional[tuple[int, int]] = None
        self._drag_smoothed_delta = (0.0, 0.0)
        self._two_hand_open_frames = 0
        self._two_hand_open_fired = False

        # The worker publishes snapshots here and the Tk thread renders the
        # newest one, so a full message queue can never lose a keyboard change.
        self._keyboard = VirtualKeyboard(
            rise_distance=self.config.keyboard_raise_distance,
            auto_hide_seconds=self.config.keyboard_auto_hide_seconds,
            mode=self.config.keyboard_mode,
            touch_params=TouchParams.load(),
        )
        self._keyboard_snapshot = KeyboardSnapshot()
        # The user's own signs. The worker reads the network; only Tk replaces it.
        self.signs = SignLibrary(Path(config.config_path).resolve().parent / "my_signs")
        self.recording: Optional[Recording] = None
        self.hand_shape: Optional[np.ndarray] = None  # Latest hand, for the AI Lab
        self._sign_recognizer = SignRecognizer()

        self._focus_watcher = FocusWatcher()
        self._focus_watcher.start()

        # ── Build UI ─────────────────────────────────────────────────────
        self._view = MainView(self)
        self._view.pack(fill="both", expand=True)
        self.bind("<Unmap>", self._on_unmap)

        self._keyboard_overlay: Optional[KeyboardOverlay] = None
        try:
            self._keyboard_overlay = KeyboardOverlay(
                self, opacity=self.config.keyboard_opacity
            )
        except Exception:
            logger.exception("Virtual keyboard overlay is unavailable.")

        # ── System tray ──────────────────────────────────────────────────
        self._tray = TrayManager(
            app_ref=self,
            on_show=lambda: self._call_ui(self._show_window),
            on_pnp=lambda: self._call_ui(self._toggle_pnp),
            on_start_pause=lambda: self._call_ui(self._toggle_start_pause),
            on_restart=lambda: self._call_ui(self._restart_app),
            on_quit=lambda: self._call_ui(self._on_close),
        )
        self._tray.start()
        self._hotkey = GlobalHotkey(lambda: self._call_ui(self._toggle_start_pause))
        if config.hotkey_enabled:
            self._hotkey.start()

        # ── Consume queue on a timer ─────────────────────────────────────
        self._poll_queue()

        # ── Start minimised? ─────────────────────────────────────────────
        if config.start_minimized:
            self.withdraw()
        if config.auto_start:
            self.after(400, self._start_tracking)

    # ─────────────────────────────────────────────────────────────────────
    # Settings
    # ─────────────────────────────────────────────────────────────────────

    def set_option(self, name: str, value: Any) -> None:
        """Change one setting, apply it at once, and save it soon after."""
        if getattr(self.config, name) == value:
            return
        setattr(self.config, name, value)
        self._apply_option(name, value)
        self._save_soon()

    def _apply_option(self, name: str, value: Any) -> None:
        if name == "cursor_sensitivity":
            self._pointer.sensitivity = value
        elif name == "smoothing_factor":
            self._pointer.set_smoothing(value)
        elif name == "cursor_mode":
            self._pointer.mode = value
        elif name == "interaction_margin":
            self._gesture_engine.margin = value
        elif name == "pinch_threshold":
            self._gesture_engine.set_pinch_sensitivity(value)
        elif name in ("camera_index", "detection_confidence", "tracking_confidence"):
            self._restart_tracking_soon()
        elif name == "camera_source":
            self._restart_tracking_soon()
        elif name in ("phone_mode", "phone_facing"):
            if name == "phone_mode":
                self._view.show_phone_mode()
            if self.config.camera_source == "phone":
                self._restart_tracking_soon()
        elif name == "phone_rotation":
            if isinstance(self._camera, PhoneCamera):
                self._camera.set_rotation(value)
        elif name == "show_camera_preview":
            self._view.clear_preview()
        elif name == "keyboard_mode":
            self._keyboard.hide(time.perf_counter())
            self._keyboard.mode = value
        elif name == "keyboard_raise_distance":
            self._keyboard.raise_detector.rise_distance = value
        elif name == "keyboard_auto_hide_seconds":
            self._keyboard.auto_hide_seconds = value
        elif name == "keyboard_opacity" and self._keyboard_overlay is not None:
            self._keyboard_overlay.set_opacity(value)
        elif name == "theme":
            ctk.set_appearance_mode(value)
        elif name == "hotkey_enabled":
            (self._hotkey.start if value else self._hotkey.stop)()

    def set_gesture(self, key: str, enabled: bool) -> None:
        self.config.gestures_enabled[key] = enabled
        if key == "scroll":
            self._gesture_engine.scroll_enabled = enabled
        self._save_soon()

    def restore_defaults(self) -> None:
        """Reset every setting after asking."""
        if not messagebox.askyesno(
            "Restore defaults", "Reset all settings and gestures to their defaults?", parent=self
        ):
            return
        defaults = AppConfig()
        for key, enabled in defaults.gestures_enabled.items():
            self.set_gesture(key, enabled)
        for item in fields(AppConfig):
            if item.name not in ("gestures_enabled", "config_path"):
                self.set_option(item.name, getattr(defaults, item.name))
        self._view.refresh_options()

    def _save_soon(self) -> None:
        if self._save_job is not None:
            self.after_cancel(self._save_job)
        self._save_job = self.after(600, self._save_now)

    def _save_now(self) -> None:
        self._save_job = None
        self.config.save()

    def _restart_tracking_soon(self) -> None:
        """Reopen the camera once the user has stopped adjusting."""
        if self._restart_job is not None:
            self.after_cancel(self._restart_job)
        self._restart_job = self.after(800, self._restart_tracking)

    def _restart_tracking(self) -> None:
        self._restart_job = None
        if self._running:
            self._stop_tracking()
            self._start_tracking()

    # ─────────────────────────────────────────────────────────────────────
    # Start / Pause / Stop
    # ─────────────────────────────────────────────────────────────────────

    def _toggle_start_pause(self) -> None:
        if not self._running:
            self._start_tracking()
        else:
            self._stop_tracking()

    def _toggle_pause(self) -> None:
        if not self._running:
            return
        self._paused = not self._paused
        self._view.show_state("paused" if self._paused else "active")

    def _start_tracking(self) -> None:
        """Open the camera and spin up the processing thread."""
        if self._running:
            return
        self._view.show_state("starting")
        self.update_idletasks()
        try:
            self._camera = self._open_camera()
        except Exception as exc:
            logger.error("Camera init failed: %s", exc)
            self._view.show_state(
                "stopped",
                f"Camera {self.config.camera_index + 1} didn't open. Close other apps that may be "
                "using it, or choose another one in the Camera tab. No camera on this PC? "
                "Use your phone in the Alter Cam tab.",
            )
            return

        # Initialize HandTracker
        if self._hand_tracker is None:
            try:
                self._hand_tracker = HandTracker(
                    max_hands=self.config.max_hands,
                    detection_confidence=self.config.detection_confidence,
                    tracking_confidence=self.config.tracking_confidence,
                )
            except Exception as exc:
                logger.error("Tracker init failed: %s", exc)
                self._view.show_state("stopped", f"Hand tracking couldn't start: {exc}")
                self._close_camera()
                return

        self._running = True
        self._paused = False
        self._stop_event.clear()

        self._view.show_state("active")

        self._worker_thread = threading.Thread(
            target=self._processing_loop, daemon=True, name="HandWorker"
        )
        self._worker_thread.start()
        logger.info("Tracking started.")

    def _stop_tracking(self) -> None:
        """Signal the worker to stop and release the camera."""
        self._stop_event.set()
        self._running = False
        self._paused = False

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

        self._close_keyboard()
        self.recording = None
        self.hand_shape = None

        self._close_camera()

        if self._hand_tracker is not None:
            try:
                self._hand_tracker.close()
            except Exception:
                pass
            self._hand_tracker = None

        self._view.show_state("stopped")
        logger.info("Tracking stopped.")

    def start_recording(self, sign_id: str) -> bool:
        """Count down, then record one take of a sign. Turns the camera on if needed."""
        self._start_tracking()
        if not self._running:
            return False
        if self._paused:
            self._toggle_pause()
        seconds = EVERYDAY_SECONDS if sign_id == EVERYDAY else TAKE_SECONDS
        self.recording = Recording(sign_id, time.perf_counter() + _COUNTDOWN_SECONDS, seconds)
        return True

    @property
    def is_tracking(self) -> bool:
        return self._running and not self._paused

    def _open_camera(self) -> Camera:
        config = self.config
        if config.camera_source == "phone":
            return PhoneCamera(config.phone_mode, config.phone_facing, config.phone_rotation)
        return Camera(
            config.camera_index, config.camera_width, config.camera_height, config.fps_target
        )

    def phone_problem(self) -> Optional[str]:
        """Why the phone shows no picture, "" if it does, None if not in use."""
        camera = self._camera
        if not isinstance(camera, PhoneCamera):
            return None
        return "" if camera.is_streaming else camera.problem

    def _close_camera(self) -> None:
        if self._camera is not None:
            self._camera.close()
            self._camera = None

    # ─────────────────────────────────────────────────────────────────────
    # Background processing loop (runs in worker thread)
    # ─────────────────────────────────────────────────────────────────────

    def _processing_loop(self) -> None:
        """Capture frames, detect hands, recognize gestures, and execute actions."""
        camera = self._camera
        frame_times: deque[float] = deque(maxlen=20)
        last_preview = 0.0
        last_status = 0.0
        last_gesture = ""
        last_hand_time = time.perf_counter()

        while not self._stop_event.is_set():
            if self._paused:
                self._release_drag()
                self._close_keyboard()
                time.sleep(0.05)
                continue

            # Waits for the next camera frame, which is all the pacing needed.
            frame = camera.read()
            if frame is None:
                self._release_drag()
                self._put(StatusMsg(0.0, camera.problem, True, False))
                continue

            # Mirror for natural interaction
            frame = cv2.flip(frame, 1)

            hand_detected = False
            hand_count = 0
            gesture_name = "None"
            started = time.perf_counter()
            draw_preview = (
                self._preview_wanted and started - last_preview >= _PREVIEW_INTERVAL
            )

            if self._hand_tracker is not None:
                try:
                    self._hand_tracker.single_hand_only = (
                        self._drag_active or self._gesture_engine.is_pinching
                    )
                    hands = self._hand_tracker.process(frame)
                    if hands:
                        hand_count = len(hands)
                        self._lost_counter = 0
                        self._tracking_lost_since = None
                        self._tracking_loss_handled = False
                        hand_detected = True
                        last_hand_time = started
                        hand_data = hands[0]
                        self._last_hand_data = hand_data
                        self.hand_shape = hand_points(hand_data)

                        recording = self.recording
                        if recording is not None:
                            # The hand is posing, so it must not move or click.
                            self._release_drag()
                            self._close_keyboard()
                            self._pointer.hold()
                            self._gesture_engine.reset_tracking_state()
                            recording.add(self.hand_shape, time.perf_counter())
                            gesture_name = "Recording"
                            if draw_preview:
                                self._hand_tracker.draw_landmarks(frame, hand_data)
                        elif self._update_keyboard(hand_data, time.perf_counter(), hands):
                            # The keyboard owns the hand: no cursor, clicks or
                            # Task View until it closes.
                            self._two_hand_open_frames = 0
                            gesture_name = self._keyboard.status_text()
                            if draw_preview:
                                for visible_hand in hands[:2]:
                                    self._hand_tracker.draw_landmarks(frame, visible_hand)
                        else:
                            both_open = (
                                len(hands) >= 2
                                and all(GestureEngine.is_open_palm(hand) for hand in hands[:2])
                            )
                            # Two hands climbing are heading for the keyboard;
                            # Task View is for two hands held still.
                            if self._keyboard_enabled() and self._keyboard.is_rising:
                                self._two_hand_open_frames = 0
                                task_view_triggered = False
                            else:
                                task_view_triggered = self._update_two_hand_open(hands)
                            if task_view_triggered:
                                CursorController.show_task_view()
                                logger.info("Gesture Action: Windows Task View opened.")

                            sign_name = self._update_sign(self.hand_shape, time.perf_counter())

                            # Update gesture engine
                            if sign_name:
                                self._gesture_engine.reset_tracking_state()
                                res = GestureResult()
                            else:
                                res = self._gesture_engine.update(hand_data)
                            gesture = res.gesture
                            gesture_name = sign_name or self._format_gesture_name(gesture)
                            if self._is_gesture_enabled("show_task_view"):
                                if both_open:
                                    gesture_name = f"Both hands open: {self._two_hand_open_frames}/4"
                                if task_view_triggered:
                                    gesture_name = "Task View opened"

                            # Draw landmarks on preview frame
                            if draw_preview:
                                self._hand_tracker.draw_landmarks(
                                    frame, hand_data, is_pinching=self._gesture_engine.is_pinching
                                )

                            # Dispatch action if tracking is active
                            if not self._paused:
                                self._execute_gesture_action(gesture, res)

                            # Dragging up or swiping down must not read as a raise.
                            if self._drag_active or gesture == Gesture.MINIMIZE:
                                self._keyboard.suppress_raise(time.perf_counter(), 1.5)
                    else:
                        self.hand_shape = None
                        self._update_keyboard(None, time.perf_counter())
                        self._handle_tracking_loss()
                except Exception:
                    logger.exception("Could not process a camera frame.")
                    self._release_drag()

            # ── Preview ──────────────────────────────────────────────────
            now = time.perf_counter()
            if draw_preview:
                last_preview = now
                self._draw_hud(frame, gesture_name if hand_detected else "None")
                self._put(FrameMsg(frame=frame))

            # ── Status ───────────────────────────────────────────────────
            frame_times.append(now)
            idle = now - last_hand_time > _IDLE_AFTER_SECONDS
            if gesture_name != last_gesture or now - last_status >= _STATUS_INTERVAL:
                span = frame_times[-1] - frame_times[0]
                sent = self._put(StatusMsg(
                    fps=(len(frame_times) - 1) / span if span > 0 else 0.0,
                    gesture=gesture_name,
                    tracking=not self._paused, hand_detected=hand_detected,
                    hand_count=hand_count,
                    idle=idle,
                    pinch=self._gesture_engine.pinch_closeness if hand_detected else 0.0,
                    pinching=self._gesture_engine.is_pinching,
                ))
                if sent:
                    last_status = now
                    last_gesture = gesture_name
            if idle:
                self._stop_event.wait(_IDLE_PAUSE_SECONDS)

        self._release_drag()

    def _put(self, message: Any) -> bool:
        """Hand a message to the Tk thread, or drop it if Tk is behind."""
        try:
            self._msg_queue.put_nowait(message)
            return True
        except queue.Full:
            return False

    def _draw_hud(self, frame: np.ndarray, gesture_name: str) -> None:
        """Draw the active area and gesture badge onto a preview frame."""
        h, w, _ = frame.shape
        m = self.config.interaction_margin
        left, top, right, bottom = int(w * m), int(h * m), int(w * (1.0 - m)), int(h * (1.0 - m))
        color, length = (0, 212, 170), 18
        for x, y, dx, dy in (
            (left, top, length, length),
            (right, top, -length, length),
            (left, bottom, length, -length),
            (right, bottom, -length, -length),
        ):
            cv2.line(frame, (x, y), (x + dx, y), color, 2)
            cv2.line(frame, (x, y), (x, y + dy), color, 2)

        label = gesture_name
        if label and label != "None":
            badge_w = min(len(label) * 9 + 14, w - 20)
            cv2.rectangle(frame, (10, 10), (10 + badge_w, 36), (26, 19, 16), -1)
            cv2.putText(frame, label, (17, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    def _is_gesture_enabled(self, key: str) -> bool:
        """Check if a specific gesture action is currently enabled."""
        return self.config.gestures_enabled.get(key, True)

    def _keyboard_enabled(self) -> bool:
        return self._is_gesture_enabled("virtual_keyboard")

    def _update_keyboard(
        self,
        hand: Optional[HandData],
        now: float,
        hands: Optional[list[HandData]] = None,
    ) -> bool:
        """Feed the keyboard one frame and return True if it owns the hand."""
        update = self._keyboard.update(
            hand, now, enabled=self._keyboard_enabled(), hands=hands
        )

        if update.opened:
            # Stop any grip so typing cannot leave a mouse button held down.
            self._release_drag()
            self._pointer.reset()
            self._gesture_engine.reset_tracking_state()
            logger.info("Gesture Action: Virtual keyboard opened.")
        if update.closed:
            self._pointer.reset()
            self._gesture_engine.reset_tracking_state()
            logger.info("Gesture Action: Virtual keyboard closed.")

        if update.pressed and self.config.keyboard_click_sound:
            play_key_click()

        for event in update.events:
            if event.mods:
                CursorController.press_shortcut(event.mods, event.vk, event.text)
            elif event.text:
                CursorController.type_text(event.text)
            else:
                CursorController.press_key(event.vk)

        self._keyboard_snapshot = self._keyboard.snapshot()
        return update.capturing

    def _close_keyboard(self) -> None:
        """Close the keyboard when tracking pauses or stops."""
        self._keyboard.hide(time.perf_counter())
        self._keyboard_snapshot = self._keyboard.snapshot()

    def _update_sign(self, shape: np.ndarray, now: float) -> str:
        """Run the user's own signs; return the name of the one being held, or ""."""
        model = self.signs.model
        if (
            model is None
            or not self.config.signs_enabled
            or self._left_down
            or self._gesture_engine.is_pinching
        ):
            self._sign_recognizer.reset()
            return ""

        answer = model.decide(shape[None], self.config.sign_confidence)[0][0]
        sign = self.signs.get(answer)
        if sign is None or sign.action == "none":
            answer = EVERYDAY
        title, action, repeats = ACTIONS[sign.action if sign else "none"]
        state = self._sign_recognizer.update(answer, now, repeats)

        if self._drag_active:
            # Closing the hand for a thumbs up can grab a window on the way. Let
            # go of it only for a certain sign, so a real grip isn't dropped.
            if not state.fired:
                return ""
            self._release_drag()
        if state.fired:
            action()
            logger.info("Sign action: %s.", title)
        held = self.signs.get(state.sign) if state.held else None
        return held.name if held else ""

    def _update_two_hand_open(self, hands: list[HandData]) -> bool:
        """Require two stable open palms before requesting Windows Task View."""
        both_open = (
            self._is_gesture_enabled("show_task_view")
            and len(hands) >= 2
            and all(GestureEngine.is_open_palm(hand) for hand in hands[:2])
        )
        if not both_open:
            self._two_hand_open_frames = 0
            self._two_hand_open_fired = False
            return False

        self._two_hand_open_frames += 1
        if self._two_hand_open_frames >= 4 and not self._two_hand_open_fired:
            self._two_hand_open_fired = True
            return True
        return False

    def _format_gesture_name(self, gesture: Gesture) -> str:
        """Return a friendly display name for a detected gesture."""
        names = {
            Gesture.NONE: "None",
            Gesture.POINTER: "Moving cursor",
            Gesture.DRAG: "Moving window",
            Gesture.OPEN_HAND: "Open hand",
            Gesture.MINIMIZE: "Minimize window",
            Gesture.LEFT_CLICK: "Left click",
            Gesture.RIGHT_CLICK: "Right click",
            Gesture.SCROLL: "Scrolling",
        }
        return names.get(gesture, gesture.name)

    def _execute_gesture_action(self, gesture: Gesture, res: Any) -> None:
        """Map recognised gestures to cursor movement, clicks, and drag actions."""
        now = time.perf_counter()
        # Checked first so the button is released whatever the new gesture is.
        if self._left_down and not res.left_down:
            self._release_left_button()

        can_drag = self._is_gesture_enabled("drag") and self._is_gesture_enabled("pointer")

        if gesture == Gesture.DRAG:
            if self._drag_blocked:
                return
            if not can_drag:
                self._release_drag()
                return
            if not self._drag_active:
                # Curling the fingers nudged the cursor; grab what was aimed at.
                self._rewind_cursor(res.rewind, now)
                self._drag_result_anchor = (res.cursor_x, res.cursor_y)
                self._drag_cursor_anchor = CursorController.get_cursor_position()
                if self._drag_cursor_anchor is None:
                    self._drag_cursor_anchor = (
                        int(round(res.cursor_x)),
                        int(round(res.cursor_y)),
                    )
                self._window_move_active = CursorController.start_window_move()
                self._drag_smoothed_delta = (0.0, 0.0)
                if not self._window_move_active:
                    if CursorController._window_move_blocked:
                        self._drag_blocked = True
                        return
                    CursorController.start_drag()
                self._drag_active = True
            self._move_drag_cursor(res.cursor_x, res.cursor_y)
            return

        if self._drag_blocked:
            # The fist that could not move anything has opened: carry on as usual.
            self._drag_blocked = False
            self._gesture_engine.reset_drag()

        if gesture == Gesture.OPEN_HAND:
            self._pointer.hold()
            if self._drag_active:
                self._move_drag_cursor(res.cursor_x, res.cursor_y)
                self._release_drag()
            return

        if gesture == Gesture.MINIMIZE:
            if (
                res.is_triggered
                and self._is_gesture_enabled("minimize")
                and not self._drag_active
            ):
                CursorController.minimize_window()
                logger.info("Gesture Action: Foreground window minimized.")
            return

        if self._drag_active:
            return

        if gesture == Gesture.SCROLL:
            self._scroll(res.scroll_delta, now)
        else:
            self._scroll_debt = 0.0

        if res.is_triggered:
            if gesture == Gesture.LEFT_CLICK and self._is_gesture_enabled("left_click"):
                self._press_left_button(res.rewind, now)
            elif gesture == Gesture.RIGHT_CLICK and self._is_gesture_enabled("right_click"):
                self._rewind_cursor(res.rewind, now)
                CursorController.right_click()
                self._play_click()
                logger.info("Gesture Action: Right Click executed.")

        if gesture == Gesture.NONE or res.frozen or not self._is_gesture_enabled("pointer"):
            self._pointer.hold()
        else:
            self._move_cursor(res.motion_x, res.motion_y, now)

    def _press_left_button(self, rewind: float, now: float) -> None:
        """Press the button where the user aimed before the fingers closed."""
        x, y = self._rewind_cursor(rewind, now)
        last_time, last_x, last_y = self._last_press
        if (
            now - last_time <= _DOUBLE_CLICK_SECONDS
            and max(abs(x - last_x), abs(y - last_y)) <= _DOUBLE_CLICK_RADIUS
        ):
            x, y = last_x, last_y
            self._pointer.sync(x, y)
            CursorController.move_cursor(x, y)
        self._last_press = (now, x, y)
        self._left_down = True
        CursorController.start_drag()
        self._play_click()
        logger.info("Gesture Action: Left button pressed.")

    def _play_click(self) -> None:
        if self.config.click_sound:
            play_key_click()

    def _scroll(self, speed: float, now: float) -> None:
        """Turn the wheel at a rate set by hand height, whatever the frame rate."""
        elapsed = min(now - self._last_scroll_time, 0.1)
        self._last_scroll_time = now
        self._scroll_debt += speed * self.config.scroll_sensitivity * 4.0 * _WHEEL_NOTCH * elapsed
        steps = int(self._scroll_debt / _WHEEL_STEP)
        if steps:
            self._scroll_debt -= steps * _WHEEL_STEP
            CursorController.scroll(steps * _WHEEL_STEP)

    def _release_left_button(self) -> None:
        if self._left_down:
            self._left_down = False
            CursorController.end_drag()

    def _rewind_cursor(self, seconds: float, now: float) -> tuple[int, int]:
        """Undo cursor movement caused by forming a gesture."""
        position = self._pointer.rewind(seconds, now)
        if position is not None:
            CursorController.move_cursor(*position)
            return position
        return CursorController.get_cursor_position() or self._pointer.position

    def _move_cursor(self, hand_x: float, hand_y: float, now: float) -> None:
        # While the hand rests, follow wherever a physical mouse puts the cursor.
        if not self._pointer.engaged or self._pointer.is_still:
            position = CursorController.get_cursor_position()
            if position is not None and position != self._pointer.position:
                self._pointer.sync(*position)
        x, y = self._pointer.update(hand_x, hand_y, now)
        if not self._pointer.is_still:
            CursorController.move_cursor(x, y)
        self._flicker_logger.record(
            raw_x=hand_x, raw_y=hand_y, out_x=x, out_y=y, is_locked=self._pointer.is_still
        )

    def _move_drag_cursor(self, x: float, y: float) -> None:
        if self._drag_result_anchor is None or self._drag_cursor_anchor is None:
            return

        sens = self.config.cursor_sensitivity
        delta_x = int(round((x - self._drag_result_anchor[0]) * sens))
        delta_y = int(round((y - self._drag_result_anchor[1]) * sens))
        smooth_x, smooth_y = self._drag_smoothed_delta
        smooth_x += 0.72 * (delta_x - smooth_x)
        smooth_y += 0.72 * (delta_y - smooth_y)
        self._drag_smoothed_delta = (smooth_x, smooth_y)
        delta_x = int(round(smooth_x))
        delta_y = int(round(smooth_y))
        if self._window_move_active:
            CursorController.move_window_by(delta_x, delta_y)
            return

        target_x = self._drag_cursor_anchor[0] + delta_x
        target_y = self._drag_cursor_anchor[1] + delta_y
        screen_w = self._gesture_engine.screen_width
        screen_h = self._gesture_engine.screen_height
        CursorController.move_cursor(
            max(0, min(screen_w - 1, int(round(target_x)))),
            max(0, min(screen_h - 1, int(round(target_y)))),
        )

    def _handle_tracking_loss(self, now: Optional[float] = None) -> None:
        """Ignore brief detector dropouts without releasing an active grip."""
        self._lost_counter += 1
        if self._tracking_lost_since is None:
            self._tracking_lost_since = time.perf_counter() if now is None else now
            return

        current_time = time.perf_counter() if now is None else now
        grace_period = 0.9 if self._drag_active else (0.5 if self._left_down else 0.25)
        if current_time - self._tracking_lost_since < grace_period:
            return
        if self._tracking_loss_handled:
            return

        self._last_hand_data = None
        self._pointer.reset()
        self._release_drag()
        self._gesture_engine.reset_tracking_state()
        self._two_hand_open_frames = 0
        self._two_hand_open_fired = False
        self._tracking_loss_handled = True

    def _release_drag(self) -> None:
        """Let go of the mouse button and any grabbed window."""
        self._release_left_button()
        if self._drag_active:
            if self._window_move_active:
                CursorController.end_window_move()
            else:
                CursorController.end_drag()
            self._drag_active = False
            self._drag_blocked = False
        self._window_move_active = False
        self._drag_result_anchor = None
        self._drag_cursor_anchor = None
        self._drag_smoothed_delta = (0.0, 0.0)
        self._gesture_engine.reset_drag()

    # ─────────────────────────────────────────────────────────────────────
    # Queue consumer (main thread)
    # ─────────────────────────────────────────────────────────────────────

    def _poll_queue(self) -> None:
        """Drain pending messages and schedule the next poll."""
        while not self._ui_calls.empty():
            self._ui_calls.get()()
            if self._closed:
                return
        try:
            while True:
                msg = self._msg_queue.get_nowait()
                if isinstance(msg, FrameMsg):
                    self._update_preview(msg.frame)
                elif isinstance(msg, StatusMsg):
                    self._update_status(msg)
        except queue.Empty:
            pass
        finally:
            has_overlay = self._overlay is not None and self._overlay.is_alive
            self._preview_wanted = has_overlay or (
                self.config.show_camera_preview
                and self._view.current in ("home", "lab")
                and self.winfo_viewable()
            )
            if self._keyboard_overlay is not None:
                try:
                    self._focus_watcher.active = (
                        self._keyboard_snapshot.visible or self._keyboard.is_rising
                    )
                    self._keyboard_overlay.render(
                        self._keyboard_snapshot, self._focus_watcher.rect
                    )
                except Exception:
                    logger.exception("Virtual keyboard overlay failed; disabling it.")
                    self._keyboard_overlay = None
            self.after(16, self._poll_queue)  # ~60 Hz UI refresh

    def _update_preview(self, bgr_frame: np.ndarray) -> None:
        """Convert a BGR numpy frame to CTkImage and display it."""
        if not self._running or self._paused:
            return  # A late frame must not cover the stopped message
        try:
            picture = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))
            # A phone's picture may be upright or wide: fit it without stretching.
            resized = ImageOps.pad(picture, (PREVIEW_W, PREVIEW_H), Image.Resampling.BILINEAR)
            self._photo = ctk.CTkImage(light_image=resized, dark_image=resized, size=(PREVIEW_W, PREVIEW_H))
            if self.config.show_camera_preview:
                self._view.show_frame(self._photo)

            # Also update overlay if active
            if self._overlay is not None and self._overlay.is_alive:
                self._overlay.update_frame(resized)
        except Exception:
            pass

    def _update_status(self, msg: StatusMsg) -> None:
        """Show what tracking currently sees."""
        if not self._running or self._paused:
            return
        gesture = msg.gesture
        if gesture == "None":
            gesture = "Ready" if msg.hand_detected else "Show your hand"
        if msg.idle:
            detail = "Saving power until a hand appears"
        elif not msg.fps:
            detail = ""
        else:
            hands = {0: "no hand", 1: "1 hand"}.get(msg.hand_count, f"{msg.hand_count} hands")
            detail = f"{msg.fps:.0f} FPS, {hands}"
        self._view.show_status(gesture, detail, msg.pinch, msg.pinching)

        # Update overlay gesture text
        if self._overlay is not None and self._overlay.is_alive:
            self._overlay.update_gesture(gesture)

    # ─────────────────────────────────────────────────────────────────────
    # PnP overlay
    # ─────────────────────────────────────────────────────────────────────

    def _toggle_pnp(self) -> None:
        """Open or close the PnP floating overlay."""
        if self._pnp_active and self._overlay is not None and self._overlay.is_alive:
            self._overlay.close()
            self._overlay = None
            self._pnp_active = False
            self._view.mini_button.configure(text="Mini view")
            self.deiconify()
            logger.info("PnP mode deactivated.")
        else:
            self._overlay = OverlayWindow(
                master=self,
                opacity=self.config.overlay_opacity,
                on_close=self._on_overlay_closed,
            )
            self._pnp_active = True
            self._view.mini_button.configure(text="Close mini view")
            # Optionally minimise the main window
            self.withdraw()
            logger.info("PnP mode activated.")

    def _on_overlay_closed(self) -> None:
        """Callback when the overlay is closed by right-click."""
        self._pnp_active = False
        self._overlay = None
        self._view.mini_button.configure(text="Mini view")
        self.deiconify()

    # ─────────────────────────────────────────────────────────────────────
    # Window, tray and shortcut
    # ─────────────────────────────────────────────────────────────────────

    def _call_ui(self, action: Callable[[], None]) -> None:
        """Run something on the Tk thread; safe to call from any thread."""
        self._ui_calls.put(action)

    @staticmethod
    def _on_fine_scroll(event: Any) -> None:
        """Pass fine scrolling on as ordinary wheel events.

        Tk 9 reports steps smaller than a wheel notch, such as those from a
        touchpad or the scroll gesture, as a separate event no widget handles.
        """
        delta = (int(event.delta) & 0xFFFF ^ 0x8000) - 0x8000  # Low half: vertical, signed
        if delta and not isinstance(event.widget, str):
            event.widget.event_generate("<MouseWheel>", delta=delta, x=event.x, y=event.y)

    def _show_window(self) -> None:
        self.deiconify()
        self.lift()
        self.focus_force()

    def _on_unmap(self, event: Any) -> None:
        """Send a minimized window to the tray instead of the taskbar."""
        if event.widget is self and self.config.minimize_to_tray and self.state() == "iconic":
            self.withdraw()

    def _restart_app(self) -> None:
        """Save settings, relaunch HandCursor, and close this instance."""
        self.config.save()

        if getattr(sys, "frozen", False):
            command = [sys.executable, *sys.argv[1:]]
            cwd = str(Path(sys.executable).resolve().parent)
        else:
            entry_point = Path(__file__).resolve().parent.parent / "main.py"
            command = [sys.executable, str(entry_point), *sys.argv[1:]]
            cwd = str(entry_point.parent)

        try:
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            # Without this, the new single-file app would reuse this one's temporary
            # folder, which is deleted when this one closes.
            env = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}
            subprocess.Popen(command, cwd=cwd, creationflags=flags, env=env)
        except OSError:
            logger.exception("Could not restart HandCursor.")
            return

        self._on_close()

    # ─────────────────────────────────────────────────────────────────────
    # Cleanup
    # ─────────────────────────────────────────────────────────────────────

    def _on_close(self) -> None:
        """Gracefully shut down everything and exit."""
        if self._closed:
            return
        self._closed = True
        logger.info("Shutting down HandCursor…")
        self._stop_tracking()

        if self._overlay is not None:
            self._overlay.close()

        self._hotkey.stop()
        self._focus_watcher.stop()
        if self._keyboard_overlay is not None:
            self._keyboard_overlay.close()
            self._keyboard_overlay = None

        self._tray.stop()

        # Close HandTracker
        if self._hand_tracker is not None:
            try:
                self._hand_tracker.close()
            except Exception:
                pass
            self._hand_tracker = None

        if hasattr(self, "_flicker_logger") and self._flicker_logger is not None:
            try:
                saved = self._flicker_logger.save_report()
                logger.info("Flicker diagnostics report saved: %s", saved)
            except Exception:
                pass

        self.config.save()
        self.quit()
        self.destroy()
