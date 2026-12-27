"""The AI Lab: teach HandCursor your own signs and see how well it learned them."""

from __future__ import annotations

import logging
import threading
import time
import tkinter as tk
from tkinter import messagebox
from typing import TYPE_CHECKING, Dict, Optional

import customtkinter as ctk

from core.sign_model import EVERYDAY
from core.sign_rules import KNOWN_SIGNS, explain
from core.signs import ACTIONS, TAKES_NEEDED, Recording
from gui import theme
from gui.widgets import Card, Page, button

if TYPE_CHECKING:
    from gui.app import HandCursorApp

logger = logging.getLogger(__name__)

PREVIEW_W, PREVIEW_H = 300, 225
_REFRESH_MS = 120
_BARS = 3
_ACTION_BY_TITLE = {title: key for key, (title, _, _) in ACTIONS.items()}

PEAS = [
    ("Performance", ""),
    ("Environment", "Your hand, the light, the background and the Windows desktop"),
    ("Actuators", "Mouse movement, clicks, scrolling, keys, volume and media controls"),
    ("Sensors", "The PC webcam or your phone's camera"),
    ("Agent type", "Model-based reflex agent: it remembers recent frames, then follows IF-THEN rules. "
                   "Deep learning finds the hand, and your trained network names the sign."),
]


def _label(master, text: str = "", size: int = 13, bold: bool = False, color=theme.TEXT, **options):
    options.setdefault("anchor", "w")
    options.setdefault("justify", "left")
    return ctk.CTkLabel(master, text=text, font=theme.font(size, bold=bold), text_color=color, **options)


class AiLabPage(Page):
    """Record signs, train the network, read its results and watch it decide."""

    def __init__(self, master, app: "HandCursorApp") -> None:
        super().__init__(
            master, "AI Lab",
            "Teach HandCursor your own hand signs. Only hand points are saved, never pictures.",
        )
        self._app = app
        self._view = master
        self._training = False
        self._refresh_job: Optional[str] = None
        self._shown: Dict[str, str] = {}

        self._build_live()
        self._signs_card = Card(self, "1. Record your signs").place_on()
        self._build_signs()
        self._build_training()
        self.options_card = Card(self, "Using your signs").place_on()
        self._build_peas()
        ctk.CTkFrame(self, fg_color="transparent", height=16).pack()
        self._show_signs()
        self._show_results()

    # ── Live view ────────────────────────────────────────────────────────

    def _build_live(self) -> None:
        card = Card(self).place_on()
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="x", padx=14, pady=14)
        body.grid_columnconfigure(1, weight=1)
        self._preview = _label(
            body, size=12, color=theme.MUTED, width=PREVIEW_W, height=PREVIEW_H, anchor="center",
            fg_color=theme.RAISED, corner_radius=8, wraplength=PREVIEW_W - 40, justify="center",
        )
        self._preview.grid(row=0, column=0, sticky="n")

        side = ctk.CTkFrame(body, fg_color="transparent")
        side.grid(row=0, column=1, sticky="nsew", padx=(16, 0))
        self._headline = _label(side, size=18, bold=True, height=26)
        self._headline.pack(fill="x")
        self._message = _label(side, size=12, color=theme.MUTED, wraplength=300)
        self._message.pack(fill="x", pady=(0, 6))
        self._progress = ctk.CTkProgressBar(
            side, height=8, fg_color=theme.RAISED, progress_color=theme.ACCENT
        )
        self._bars = []
        self._bar_box = ctk.CTkFrame(side, fg_color="transparent")
        for _ in range(_BARS):
            line = ctk.CTkFrame(self._bar_box, fg_color="transparent")
            line.pack(fill="x", pady=1)
            line.grid_columnconfigure(1, weight=1)
            name = _label(line, size=12, width=104, height=18)
            name.grid(row=0, column=0)
            bar = ctk.CTkProgressBar(line, height=8, fg_color=theme.RAISED, progress_color=theme.ACCENT)
            bar.grid(row=0, column=1, sticky="ew")
            value = _label(line, size=12, width=42, height=18, anchor="e")
            value.grid(row=0, column=2)
            self._bars.append((line, name, bar, value))
        self._rules = _label(side, size=12, color=theme.MUTED, wraplength=300)
        self._rules.pack(side="bottom", fill="x", pady=(8, 0))

    def show_frame(self, image: ctk.CTkImage) -> None:
        image.configure(size=(PREVIEW_W, PREVIEW_H))
        self._preview.configure(image=image, text="")

    def clear_preview(self) -> None:
        shown = self._app.config.show_camera_preview
        self._preview.configure(image="", text=(
            "Press Start or Record to see your hand here" if shown else "Camera preview is off"
        ))

    def on_show(self) -> None:
        if self._refresh_job is None:
            self._refresh()

    def _refresh(self) -> None:
        """Runs only while this tab is open, or while a recording has to finish."""
        self._refresh_job = None
        recording = self._app.recording
        if recording is not None:
            self._show_recording(recording)
        elif not self._training:
            self._show_live()
        if self._view.current == "lab" or self._app.recording is not None:
            self._refresh_job = self.after(_REFRESH_MS, self._refresh)

    def _say(self, headline: str, message: str = "", color=theme.TEXT) -> None:
        for widget, key, text in (
            (self._headline, "headline", headline), (self._message, "message", message)
        ):
            if self._shown.get(key) != text:
                self._shown[key] = text
                widget.configure(text=text)
        self._headline.configure(text_color=color)

    def _show_recording(self, recording: Recording) -> None:
        name = self._app.signs.title(recording.sign)
        progress = recording.progress(time.perf_counter())
        self._bar_box.pack_forget()
        self._rules.configure(text="")
        if progress < 0:
            advice = (
                "Get ready to point, pinch, scroll, make a fist and open your hand, as you usually do."
                if recording.sign == EVERYDAY else
                "Get ready to hold the sign. Move it around a little, closer and further, while it records."
            )
            self._say(f"{name} in {int(-progress) + 1}…", advice, theme.WARNING)
            return
        if progress < 1:
            self._say(f"Recording {name}", (
                "Keep moving through your usual gestures." if recording.sign == EVERYDAY
                else "Hold the sign and move it a little."
            ), theme.ACCENT)
            self._progress.set(progress)
            self._progress.pack(fill="x", pady=(2, 0))
            return

        self._app.recording = None
        self._progress.pack_forget()
        problem = recording.problem()
        if problem:
            self._notice.configure(text=problem, text_color=theme.DANGER)
        else:
            self._app.signs.add_take(recording)
            left = max(TAKES_NEEDED - self._app.signs.takes(recording.sign), 0)
            self._notice.configure(text_color=theme.ACCENT, text=(
                f"Saved. Record {name} {left} more time{'s' if left != 1 else ''}." if left
                else f"Saved. {name} is ready to train."
            ))
        self._show_signs()

    def _show_live(self) -> None:
        self._progress.pack_forget()
        shape, model = self._app.hand_shape, self._app.signs.model
        if not self._app.is_tracking or shape is None:
            self._bar_box.pack_forget()
            self._rules.configure(text="")
            self._say(*(
                ("Show your hand", "The network's answer and the rules' reasoning appear here.")
                if self._app.is_tracking
                else ("Camera is off", "Recording a sign turns it on. You can also press Start.")
            ))
            return

        if model is None:
            self._bar_box.pack_forget()
            self._say("Not trained yet", "Record your signs below, then press Train.")
        else:
            started = time.perf_counter()
            names, chances = model.decide(shape[None], self._app.config.sign_confidence)
            spent = (time.perf_counter() - started) * 1000
            self._say(self._app.signs.title(names[0]), f"Your network answered in {spent:.1f} ms")
            order = chances[0].argsort()[::-1]
            for i, (line, name, bar, value) in enumerate(self._bars):
                if i < len(order):
                    chance = float(chances[0][order[i]])
                    name.configure(text=self._app.signs.title(model.labels[order[i]])[:16])
                    bar.set(chance)
                    value.configure(text=f"{chance * 100:.0f}%")
                    line.pack(fill="x", pady=1)
                else:
                    line.pack_forget()
            self._bar_box.pack(fill="x")

        _, steps, answer = explain(shape)
        self._rules.configure(text="\n".join([f"Rules say: {answer}", *steps[-3:]]))

    # ── Signs ────────────────────────────────────────────────────────────

    def _build_signs(self) -> None:
        self._rows = ctk.CTkFrame(self._signs_card, fg_color="transparent")
        self._rows.pack(fill="x", padx=18)
        add = ctk.CTkFrame(self._signs_card, fg_color="transparent")
        add.pack(fill="x", padx=18, pady=(8, 4))
        self._name_box = ctk.CTkComboBox(
            add, values=list(KNOWN_SIGNS), width=200, height=36, font=theme.font(13),
            fg_color=theme.RAISED, border_color=theme.BORDER, button_color=theme.RAISED_HOVER,
            button_hover_color=theme.RAISED_HOVER, text_color=theme.TEXT,
        )
        self._name_box.set("")
        self._name_box.pack(side="left")
        self._name_box.bind("<Return>", lambda _e: self._add_sign())
        self._add = button(add, "Add sign", self._add_sign, width=100)
        self._add.pack(side="left", padx=(8, 0))
        _label(add, "Choose one or type your own", 12, color=theme.MUTED).pack(side="left", padx=12)
        self._notice = _label(self._signs_card, size=12, color=theme.MUTED, wraplength=620)
        self._notice.pack(fill="x", padx=18, pady=(0, 12))

    def _show_signs(self) -> None:
        for child in self._rows.winfo_children():
            child.destroy()
        library = self._app.signs
        self._sign_row(EVERYDAY, "Everyday hand", None)
        for sign in library.signs:
            self._sign_row(sign.id, sign.name, sign.action)
        self._refresh_buttons()

    def _sign_row(self, sign_id: str, name: str, action: Optional[str]) -> None:
        row = ctk.CTkFrame(self._rows, fg_color="transparent")
        row.pack(fill="x", pady=4)
        row.grid_columnconfigure(0, weight=1)
        takes = self._app.signs.takes(sign_id)
        ready = takes >= TAKES_NEEDED
        words = ctk.CTkFrame(row, fg_color="transparent")
        words.grid(row=0, column=0, sticky="ew")
        _label(words, name, height=20).pack(fill="x")
        progress = f"{takes} recordings" if ready else f"{takes} of {TAKES_NEEDED} recordings"
        if action is None:
            progress += ". Ordinary movement that should trigger nothing"
        _label(
            words, progress, 12, color=theme.ACCENT if ready else theme.MUTED, height=18
        ).pack(fill="x")

        if action is not None:
            menu = ctk.CTkOptionMenu(
                row, values=list(_ACTION_BY_TITLE), width=150, height=34, font=theme.font(12),
                dropdown_font=theme.font(12), fg_color=theme.RAISED, button_color=theme.RAISED,
                button_hover_color=theme.RAISED_HOVER, text_color=theme.TEXT,
                command=lambda title: self._app.signs.set_action(sign_id, _ACTION_BY_TITLE[title]),
            )
            menu.set(ACTIONS[action][0])
            menu.grid(row=0, column=1, padx=(8, 0))
        record = button(row, "Record", lambda: self._record(sign_id), width=84)
        record.grid(row=0, column=2, padx=(8, 0))
        remove = button(
            row, "Clear" if action is None else "Delete",
            lambda: self._remove(sign_id, name), width=70,
        )
        remove.grid(row=0, column=3, padx=(8, 0))

    def _add_sign(self) -> None:
        try:
            sign = self._app.signs.add_sign(self._name_box.get())
        except ValueError as problem:
            self._notice.configure(text=str(problem), text_color=theme.DANGER)
            return
        self._name_box.set("")
        self._notice.configure(
            text=f"Added. Record {sign.name} {TAKES_NEEDED} times.", text_color=theme.MUTED
        )
        self._show_signs()

    def _record(self, sign_id: str) -> None:
        if self._busy():
            return
        self._notice.configure(text="")
        if self._app.start_recording(sign_id):
            self._parent_canvas.yview_moveto(0)  # The countdown is at the top
            self._refresh_buttons()
            self.on_show()

    def _remove(self, sign_id: str, name: str) -> None:
        if self._busy():
            return
        library = self._app.signs
        if library.takes(sign_id) and not messagebox.askyesno(
            "Delete recordings", f"Delete all recordings of “{name}”? This can't be undone.", parent=self
        ):
            return
        if sign_id == EVERYDAY:
            library.clear_takes(EVERYDAY)
        else:
            library.remove_sign(sign_id)
        self._show_signs()

    def _busy(self) -> bool:
        return self._training or self._app.recording is not None

    # ── Training and results ─────────────────────────────────────────────

    def _build_training(self) -> None:
        card = Card(self, "2. Train and test").place_on()
        _label(
            card, "The network is tested on recordings it never saw, then trained on all of them.",
            12, color=theme.MUTED,
        ).pack(fill="x", padx=18)
        line = ctk.CTkFrame(card, fg_color="transparent")
        line.pack(fill="x", padx=18, pady=(8, 4))
        self._train = button(line, "Train", self._start_training, "play", primary=True)
        self._train.pack(side="left")
        self._train_note = _label(line, size=12, color=theme.MUTED, wraplength=470)
        self._train_note.pack(side="left", padx=12)
        self._summary = _label(card, size=13, wraplength=620)
        self._summary.pack(fill="x", padx=18, pady=(4, 0))
        self._matrix = tk.Canvas(card, height=1, highlightthickness=0, bd=0)
        self._matrix.pack(fill="x", padx=18, pady=(6, 14))
        self._matrix.bind("<Configure>", lambda _e: self._draw_matrix())

    def _refresh_buttons(self) -> None:
        missing = self._app.signs.missing()
        blocked = bool(missing) or self._training
        self._train.configure(
            state="disabled" if blocked else "normal",
            fg_color=theme.RAISED if blocked else theme.ACCENT, text_color_disabled=theme.MUTED,
            image=theme.glyph("play", 16, theme.MUTED if blocked else theme.ON_ACCENT),
        )
        self._train_note.configure(
            text="Training…" if self._training else missing or "Train again after you change recordings."
        )

    def _start_training(self) -> None:
        if self._busy() or self._app.signs.missing():
            return
        self._training = True
        self._refresh_buttons()
        library, threshold = self._app.signs, self._app.config.sign_confidence

        def work() -> None:
            try:
                result = library.train(threshold)
            except Exception:
                logger.exception("Training failed.")
                result = None
            self._app._call_ui(lambda: self._finish_training(result))

        threading.Thread(target=work, daemon=True, name="SignTraining").start()

    def _finish_training(self, result) -> None:
        self._training = False
        self._refresh_buttons()
        if result is None:
            self._train_note.configure(text="Training failed. Record the signs again and retry.")
            return
        self._app.signs.use_model(*result)
        self._show_results()

    def _show_results(self) -> None:
        result = self._app.signs.evaluation
        self._peas_performance.configure(text=(
            f"Right sign ({result.accuracy * 100:.1f}% on unseen recordings), few accidental actions, "
            "fast response" if result else
            "Right gesture, few accidental actions, smooth cursor, fast response"
        ))
        if result is None:
            self._summary.configure(text="")
            return
        lines = [f"Accuracy on unseen recordings: {result.accuracy * 100:.1f}% of {result.total} camera frames"]
        if result.rules_accuracy is not None:
            names = ", ".join(self._app.signs.title(s) for s in result.rules_labels)
            lines.append(
                f"On the signs the hand-written rules know ({names}): your network "
                f"{result.model_accuracy_same * 100:.1f}%, rules {result.rules_accuracy * 100:.1f}%"
            )
        self._summary.configure(text="\n".join(lines))
        self._draw_matrix()

    def _draw_matrix(self) -> None:
        """Confusion matrix: each row is a true sign, each column an answer."""
        result, canvas = self._app.signs.evaluation, self._matrix
        canvas.delete("all")
        canvas.configure(bg=theme.pick(theme.CARD))
        if result is None:
            return
        scale = ctk.ScalingTracker.get_window_scaling(self)
        text, muted = theme.pick(theme.TEXT), theme.pick(theme.MUTED)
        base, full = (canvas.winfo_rgb(theme.pick(c)) for c in (theme.RAISED, theme.SELECTED))
        small = ("Segoe UI", -round(12 * scale))
        names = [self._app.signs.title(label) for label in result.labels]
        left, top, height = 120 * scale, 42 * scale, 28 * scale
        score = 66 * scale
        width = max((canvas.winfo_width() - left - 2 * score) / len(names), 24 * scale)
        room = max(int(width / (7 * scale)), 3)

        def write(x, y, words, color=text, anchor="center") -> None:
            canvas.create_text(x, y, text=words, fill=color, font=small, anchor=anchor)

        write(4 * scale, 10 * scale, "Shown ↓   Answered →", muted, "w")
        for title, x in (("Recall", score / 2), ("Precision", score * 1.5)):
            write(left + width * len(names) + x, 30 * scale, title, muted)
        for i, name in enumerate(names):
            y = top + i * height
            write(4 * scale, y + height / 2, name if len(name) <= 16 else name[:15] + "…", text, "w")
            short = name if len(name) <= room else name[: room - 1] + "…"
            write(left + (i + 0.5) * width, 30 * scale, short, muted)
            total = max(sum(result.confusion[i]), 1)
            for j, count in enumerate(result.confusion[i]):
                share = count / total
                color = "#" + "".join(f"{int(a + (b - a) * share) >> 8:02x}" for a, b in zip(base, full))
                x = left + j * width
                canvas.create_rectangle(x + 1, y + 1, x + width - 1, y + height - 1, fill=color, outline="")
                write(x + width / 2, y + height / 2, str(count), text if count else muted)
            for value, x in ((result.recall(i), score / 2), (result.precision(i), score * 1.5)):
                write(left + width * len(names) + x, y + height / 2, f"{value * 100:.0f}%")
        needed = round(top + height * len(names) + 4 * scale)
        if canvas.winfo_height() != needed:
            canvas.configure(height=needed)

    # ── The agent ────────────────────────────────────────────────────────

    def _build_peas(self) -> None:
        card = Card(self, "HandCursor as an AI agent (PEAS)").place_on()
        for title, words in PEAS:
            row = ctk.CTkFrame(card, fg_color="transparent")
            row.pack(fill="x", padx=18, pady=3)
            _label(row, title, bold=True, width=110, height=20).pack(side="left", anchor="n")
            value = _label(row, words, color=theme.MUTED, wraplength=500, height=20)
            value.pack(side="left", fill="x")
            if title == "Performance":
                self._peas_performance = value
        ctk.CTkFrame(card, fg_color="transparent", height=8).pack()
