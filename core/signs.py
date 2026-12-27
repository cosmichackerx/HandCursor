"""The user's own signs: recording them, storing them and acting on them."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.cursor_controller import CursorController
from core.sign_model import (
    EVERYDAY,
    FOLDS,
    Evaluation,
    SignModel,
    confusion_matrix,
    cross_validate,
)
from core.sign_rules import KNOWN_SIGNS, built_in_sign, name_sign

logger = logging.getLogger(__name__)

MAX_SIGNS = 12
MAX_TAKES = 9               # Per sign; enough variety without slowing training
TAKES_NEEDED = FOLDS        # One recording to test on, the others to learn from
TAKE_SECONDS = 4.0
EVERYDAY_SECONDS = 8.0
SAMPLES_PER_SECOND = 10     # Neighbouring frames are nearly the same
MIN_SEEN = 0.6              # Share of a recording in which the hand must be visible
MAX_BUILT_IN = 0.4          # Share that may look like a gesture HandCursor has

# ── Actions ──────────────────────────────────────────────────────────────────

_KEYS = {"left": 0x25, "right": 0x27, "plus": 0xBB, "minus": 0xBD}

# key: (name, what it does, repeats while the sign is held)
ACTIONS = {
    "none": ("Do nothing", lambda: None, False),
    "volume_up": ("Volume up", CursorController.volume_up, True),
    "volume_down": ("Volume down", CursorController.volume_down, True),
    "mute": ("Mute", CursorController.volume_mute, False),
    "play_pause": ("Play or pause", CursorController.media_play_pause, False),
    "next_track": ("Next track", CursorController.media_next, False),
    "previous_track": ("Previous track", CursorController.media_prev, False),
    "next_slide": ("Next slide", lambda: CursorController.press_key(_KEYS["right"]), False),
    "previous_slide": ("Previous slide", lambda: CursorController.press_key(_KEYS["left"]), False),
    "zoom_in": ("Zoom in", lambda: CursorController.press_shortcut(("ctrl",), _KEYS["plus"]), False),
    "zoom_out": ("Zoom out", lambda: CursorController.press_shortcut(("ctrl",), _KEYS["minus"]), False),
    "copy": ("Copy", lambda: CursorController.press_shortcut(("ctrl",), ord("C")), False),
    "paste": ("Paste", lambda: CursorController.press_shortcut(("ctrl",), ord("V")), False),
    "undo": ("Undo", lambda: CursorController.press_shortcut(("ctrl",), ord("Z")), False),
    "task_view": ("Show all windows", CursorController.show_task_view, False),
}


# ── Recording ────────────────────────────────────────────────────────────────

class Recording:
    """Collects one take. The tracking thread adds hands; the window reads progress."""

    def __init__(self, sign: str, start: float, seconds: float) -> None:
        self.sign = sign
        self.start = start
        self.seconds = seconds
        self.points: List[np.ndarray] = []

    def add(self, points: np.ndarray, now: float) -> None:
        # Taking the next free slot keeps the pace steady at any camera speed.
        due = (now - self.start) * SAMPLES_PER_SECOND
        if 0 <= now - self.start < self.seconds and len(self.points) <= due:
            self.points.append(points)

    def progress(self, now: float) -> float:
        """Below 0 while counting down (in seconds), then 0 to 1."""
        elapsed = now - self.start
        return elapsed if elapsed < 0 else min(elapsed / self.seconds, 1.0)

    def problem(self) -> str:
        """Why this take can't be used, or an empty string."""
        if len(self.points) < MIN_SEEN * self.seconds * SAMPLES_PER_SECOND:
            return "Your hand wasn't in view for long enough. Try again in better light, a little closer."
        if self.sign != EVERYDAY:
            title, count = Counter(built_in_sign(p) for p in self.points).most_common(1)[0]
            if title and count > MAX_BUILT_IN * len(self.points):
                return f"This looks like “{title}”, which HandCursor already uses. Choose a different sign."
        return ""


# ── Storage ──────────────────────────────────────────────────────────────────

@dataclass
class Sign:
    id: str
    name: str
    action: str = "none"


class SignLibrary:
    """Signs, their recordings and the trained network, kept in one folder.

    Only hand points are stored, never pictures.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.signs: List[Sign] = []
        self.model: Optional[SignModel] = None
        self.evaluation: Optional[Evaluation] = None
        self._points = np.zeros((0, 21, 2), np.float32)
        self._names = np.zeros(0, "U32")
        self._takes = np.zeros(0, np.int32)
        self._load()

    # ── Signs ────────────────────────────────────────────────────────────

    def get(self, sign_id: str) -> Optional[Sign]:
        return next((sign for sign in self.signs if sign.id == sign_id), None)

    def title(self, sign_id: str) -> str:
        sign = self.get(sign_id)
        if sign is not None:
            return sign.name
        return "Everyday hand" if sign_id == EVERYDAY else sign_id

    def add_sign(self, name: str) -> Sign:
        """Add a sign, or raise ValueError with a reason to show."""
        name = " ".join(name.split())[:24]
        if not name:
            raise ValueError("Type a name for the sign first.")
        if name.lower() in {sign.name.lower() for sign in self.signs} | {"everyday hand", EVERYDAY}:
            raise ValueError(f"You already have a sign called “{name}”.")
        if len(self.signs) >= MAX_SIGNS:
            raise ValueError(f"{MAX_SIGNS} signs is the most HandCursor can learn.")
        base = re.sub(r"\W+", "_", name.lower()).strip("_")[:20] or "sign"
        used, number = {sign.id for sign in self.signs} | {EVERYDAY}, 1
        sign_id = base
        while sign_id in used:
            number += 1
            sign_id = f"{base}_{number}"
        known = {title.lower(): action for title, action in KNOWN_SIGNS.items()}
        sign = Sign(sign_id, name, known.get(name.lower(), "none"))
        self.signs.append(sign)
        self._save_signs()
        return sign

    def set_action(self, sign_id: str, action: str) -> None:
        sign = self.get(sign_id)
        if sign is not None and action in ACTIONS:
            sign.action = action
            self._save_signs()

    def remove_sign(self, sign_id: str) -> None:
        """Delete a sign with its recordings. The network must be trained again."""
        self.signs = [sign for sign in self.signs if sign.id != sign_id]
        self.clear_takes(sign_id)
        self._save_signs()

    # ── Recordings ───────────────────────────────────────────────────────

    def takes(self, sign_id: str) -> int:
        return len(set(self._takes[self._names == sign_id].tolist()))

    def add_take(self, recording: Recording) -> None:
        count = len(recording.points)
        own = self._takes[self._names == recording.sign]
        self._points = np.concatenate([self._points, np.stack(recording.points)])
        self._names = np.append(self._names, [recording.sign] * count).astype("U32")
        self._takes = np.append(self._takes, [int(own.max(initial=-1)) + 1] * count).astype(np.int32)
        if self.takes(recording.sign) > MAX_TAKES:
            self._keep(~((self._names == recording.sign) & (self._takes == own.min())))
        self._save_samples()

    def clear_takes(self, sign_id: str) -> None:
        self._keep(self._names != sign_id)
        self._save_samples()

    def _keep(self, mask: np.ndarray) -> None:
        self._points, self._names, self._takes = (
            self._points[mask], self._names[mask], self._takes[mask]
        )

    # ── Training ─────────────────────────────────────────────────────────

    def ready_signs(self) -> List[str]:
        return [sign.id for sign in self.signs if self.takes(sign.id) >= TAKES_NEEDED]

    def missing(self) -> str:
        """What is still needed before training, or an empty string."""
        if self.takes(EVERYDAY) < TAKES_NEEDED:
            return f"Record your everyday hand {TAKES_NEEDED} times, so ordinary movement triggers nothing."
        if not self.ready_signs():
            return f"Record at least one sign {TAKES_NEEDED} times."
        return ""

    def train(self, threshold: float) -> Tuple[SignModel, Evaluation]:
        """Test on held-out recordings, then train on everything. Slow: use a thread."""
        labels = [EVERYDAY, *self.ready_signs()]
        points, all_names, takes = self._points, self._names, self._takes
        use = np.isin(all_names, labels)
        points, names, takes = points[use], all_names[use].tolist(), takes[use]

        answers = cross_validate(points, names, takes, threshold)
        evaluation = Evaluation(labels, confusion_matrix(labels, names, answers))
        self._compare_with_rules(evaluation, points, names, answers)
        model = SignModel.train(points, names)
        return model, evaluation

    def _compare_with_rules(self, evaluation, points, names, answers) -> None:
        """Score the hand-written rules on the signs they know, next to the network."""
        known = {title.lower(): title for title in KNOWN_SIGNS}
        by_title: Dict[str, str] = {}
        for sign_id in evaluation.labels[1:]:
            title = known.get(self.title(sign_id).lower())
            if title:
                by_title[title] = sign_id
        if not by_title:
            return
        covered = {EVERYDAY, *by_title.values()}
        rows = [i for i, name in enumerate(names) if name in covered]
        by_rules = [by_title.get(name_sign(points[i]), EVERYDAY) for i in rows]
        evaluation.rules_accuracy = sum(names[i] == a for i, a in zip(rows, by_rules)) / len(rows)
        evaluation.model_accuracy_same = sum(names[i] == answers[i] for i in rows) / len(rows)
        evaluation.rules_labels = list(by_title.values())

    def use_model(self, model: SignModel, evaluation: Evaluation) -> None:
        self.model, self.evaluation = model, evaluation
        self._write("model.npz", lambda file: np.savez(file, **model.to_arrays()))
        self._write_json("results.json", asdict(evaluation) | {
            "accuracy": round(evaluation.accuracy, 4), "examples": evaluation.total,
        })

    # ── Files ────────────────────────────────────────────────────────────

    def _write(self, name: str, write) -> None:
        """Replace a file in one step, so a crash can't leave half of it."""
        path = self.folder / name
        temporary = path.with_name(name + ".tmp")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with temporary.open("wb") as file:
                write(file)
            os.replace(temporary, path)
        except OSError:
            logger.exception("Could not save %s.", path)

    def _write_json(self, name: str, data) -> None:
        text = json.dumps(data, indent=2, ensure_ascii=False)
        self._write(name, lambda file: file.write(text.encode("utf-8")))

    def _save_signs(self) -> None:
        self._write_json("signs.json", [asdict(sign) for sign in self.signs])

    def _save_samples(self) -> None:
        self._write("samples.npz", lambda file: np.savez_compressed(
            file, points=self._points, names=self._names, takes=self._takes
        ))

    def _load(self) -> None:
        """Load each file by itself; a damaged one never stops the app."""
        def attempt(name: str, load) -> None:
            path = self.folder / name
            if not path.exists():
                return
            try:
                load(path)
            except Exception as exc:  # Damaged files fail in many ways
                logger.warning("Ignoring %s (%s)", path, exc)

        attempt("signs.json", self._load_signs)
        attempt("samples.npz", self._load_samples)
        attempt("model.npz", self._load_model)
        attempt("results.json", self._load_results)

    def _load_signs(self, path: Path) -> None:
        signs = []
        for item in json.loads(path.read_text(encoding="utf-8")):
            action = item.get("action", "none")
            signs.append(Sign(str(item["id"]), str(item["name"]), action if action in ACTIONS else "none"))
        self.signs = signs[:MAX_SIGNS]

    def _load_samples(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            points, names, takes = data["points"], data["names"], data["takes"]
        if points.shape != (len(names), 21, 2) or len(takes) != len(names) or not np.isfinite(points).all():
            raise ValueError("the recordings don't fit together")
        self._points, self._names, self._takes = points, names, takes

    def _load_model(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as data:
            self.model = SignModel.from_arrays(data)

    def _load_results(self, path: Path) -> None:
        if self.model is None:
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        self.evaluation = Evaluation(**{
            key: data[key] for key in Evaluation.__dataclass_fields__
        })


# ── Recognising signs while tracking ─────────────────────────────────────────

@dataclass(frozen=True)
class SignState:
    """What the recogniser made of one frame."""
    sign: str = EVERYDAY
    held: bool = False      # Steady: the hand belongs to this sign, not the cursor
    fired: bool = False     # Do the action now


class SignRecognizer:
    """Turns shaky per-frame answers into one deliberate action per sign.

    Like a model-based reflex agent, it remembers recent frames instead of
    reacting to each one by itself.
    """

    HOLD_AFTER = 0.10       # Seconds until the cursor stops for the sign
    FIRE_AFTER = 0.35       # Seconds until the action happens
    FORGIVE = 0.15          # A gap this short doesn't break the sign
    REPEAT_AFTER = 0.70
    REPEAT_EVERY = 0.12

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._sign = EVERYDAY
        self._since = 0.0
        self._last_seen = float("-inf")
        self._frames = 0
        self._next_fire: Optional[float] = None

    def update(self, sign: str, now: float, repeats: bool = False) -> SignState:
        if sign == self._sign and sign != EVERYDAY and now - self._last_seen <= self.FORGIVE:
            self._last_seen = now
            self._frames += 1
        elif self._sign != EVERYDAY and now - self._last_seen <= self.FORGIVE:
            # Another answer for a moment: keep the sign, but never fire on it.
            return SignState(self._sign, self._is_held(now))
        elif sign != EVERYDAY:
            self._sign, self._since, self._last_seen, self._frames = sign, now, now, 1
            self._next_fire = now + self.FIRE_AFTER
        else:
            self.reset()
            return SignState()

        fired = self._next_fire is not None and now >= self._next_fire and self._frames >= 3
        if fired:
            first = now - self._since < self.REPEAT_AFTER
            wait = self._since + self.REPEAT_AFTER - now if first else self.REPEAT_EVERY
            self._next_fire = now + wait if repeats else None
        return SignState(self._sign, self._is_held(now), fired)

    def _is_held(self, now: float) -> bool:
        return self._frames >= 2 and now - self._since >= self.HOLD_AFTER
