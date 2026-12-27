"""A small neural network that learns hand signs from labelled examples.

This is supervised learning: every example is a hand (21 points) with the name
of the sign it shows. The network has one hidden layer and is written in plain
NumPy, so training needs no extra packages and one prediction takes well under a
millisecond.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.hand_tracker import HandData

# Ordinary hand movement, taught as its own class so that it triggers nothing.
EVERYDAY = "everyday"

HIDDEN_UNITS = 32
TRAINING_STEPS = 400
BATCH = 256              # Examples per step; a random part of them is much faster than all
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-3
NOISE = 0.10            # Added to training inputs, so the network can't memorise them
TILT_DEGREES = 12.0     # Tilted copies of each example
OUTLIER_MARGIN = 1.6    # How much stranger than its training examples a hand may look
FOLDS = 3

_TIPS = (8, 12, 16, 20)
_MIDDLES = (6, 10, 14, 18)


# ── Features ─────────────────────────────────────────────────────────────────

def hand_points(hand: HandData) -> np.ndarray:
    """Return the 21 points as (x, y), corrected for the frame not being square."""
    points = np.array([(x, y * hand.aspect) for x, y, _ in hand.landmarks], np.float32)
    if hand.handedness == "Left":
        points[:, 0] = 1.0 - points[:, 0]
    return points


def features(points: np.ndarray) -> np.ndarray:
    """Turn (N, 21, 2) points into (N, 46) numbers that ignore position and size."""
    relative = points[:, 1:] - points[:, :1]
    reach = np.linalg.norm(relative, axis=2)  # Wrist to every other point
    palm = np.maximum(
        reach[:, 8], 1.2 * np.linalg.norm(points[:, 5] - points[:, 17], axis=1)
    )
    palm = np.maximum(palm, 1e-3)[:, None]
    curl = np.stack([reach[:, tip - 1] - reach[:, mid - 1] for tip, mid in zip(_TIPS, _MIDDLES)], 1)
    pinch = np.linalg.norm(points[:, 4] - points[:, 8], axis=1)[:, None]
    thumb = np.linalg.norm(points[:, 4] - points[:, 5], axis=1)[:, None]
    return np.hstack([relative.reshape(len(points), 40), curl, pinch, thumb]) / palm


def augment(points: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Add tilted and mirrored copies, so other angles and the other hand work too."""
    copies = []
    for mirror in (1.0, -1.0):
        for degrees in (0.0, TILT_DEGREES, -TILT_DEGREES):
            c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
            turn = np.array([[c, s], [-s, c]], np.float32)
            copies.append((points * np.array([mirror, 1.0], np.float32)) @ turn)
    return np.concatenate(copies), np.tile(labels, len(copies))


# ── Network ──────────────────────────────────────────────────────────────────

def _softmax(scores: np.ndarray) -> np.ndarray:
    scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


@dataclass
class SignModel:
    """Input (46) → hidden layer (32, ReLU) → one probability per sign (softmax)."""
    labels: List[str]
    mean: np.ndarray
    scale: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    centers: np.ndarray   # Average example of each sign
    radii: np.ndarray     # How far a hand may be from that average

    ARRAYS = ("mean", "scale", "w1", "b1", "w2", "b2", "centers", "radii")

    @classmethod
    def train(
        cls, points: np.ndarray, names: Sequence[str], seed: int = 7
    ) -> "SignModel":
        """Fit the network with gradient descent (Adam) on cross-entropy loss."""
        labels = sorted(set(names))
        if len(labels) < 2:
            raise ValueError("Training needs at least two different signs.")
        index = {name: i for i, name in enumerate(labels)}
        points, y = augment(points, np.array([index[name] for name in names]))
        x = features(points).astype(np.float32)

        mean = x.mean(axis=0)
        scale = np.maximum(x.std(axis=0), 0.10)
        x = (x - mean) / scale

        # Signs with fewer examples count for more, so none is neglected.
        counts = np.bincount(y, minlength=len(labels))
        weight = (len(y) / (len(labels) * counts))[y][:, None] / BATCH
        weight = weight.astype(np.float32)
        target = np.eye(len(labels), dtype=np.float32)[y]

        rng = np.random.default_rng(seed)
        params = [
            rng.normal(0, np.sqrt(2 / x.shape[1]), (x.shape[1], HIDDEN_UNITS)),
            np.zeros(HIDDEN_UNITS),
            rng.normal(0, np.sqrt(1 / HIDDEN_UNITS), (HIDDEN_UNITS, len(labels))),
            np.zeros(len(labels)),
        ]
        params = [p.astype(np.float32) for p in params]
        slope = [np.zeros_like(p) for p in params]
        square = [np.zeros_like(p) for p in params]

        for step in range(1, TRAINING_STEPS + 1):
            w1, b1, w2, b2 = params
            pick = rng.integers(0, len(x), BATCH)
            noisy = x[pick] + NOISE * rng.standard_normal((BATCH, x.shape[1]), np.float32)
            # Forward: guess each example.
            hidden = np.maximum(noisy @ w1 + b1, 0.0)
            guess = _softmax(hidden @ w2 + b2)
            # Backward: how each weight changed the error.
            error = (guess - target[pick]) * weight[pick]
            back = (error @ w2.T) * (hidden > 0)
            grads = [
                noisy.T @ back + WEIGHT_DECAY * w1, back.sum(axis=0),
                hidden.T @ error + WEIGHT_DECAY * w2, error.sum(axis=0),
            ]
            for i, grad in enumerate(grads):
                slope[i] = 0.9 * slope[i] + 0.1 * grad
                square[i] = 0.999 * square[i] + 0.001 * grad ** 2
                step_size = LEARNING_RATE * np.sqrt(1 - 0.999 ** step) / (1 - 0.9 ** step)
                params[i] = params[i] - step_size * slope[i] / (np.sqrt(square[i]) + 1e-8)

        # Mirrored copies sit far from the others, so keep one centre for each.
        half = len(x) // 2
        side = np.repeat([0, 1], [half, len(x) - half])
        centers, radii = [], []
        for i in range(len(labels)):
            for mirrored in (0, 1):
                own = x[(y == i) & (side == mirrored)]
                center = own.mean(axis=0)
                distance = np.sqrt(((own - center) ** 2).mean(axis=1))
                centers.append(center)
                radii.append(OUTLIER_MARGIN * max(float(np.percentile(distance, 95)), 0.25))
        return cls(
            labels, mean.astype(np.float32), scale.astype(np.float32),
            *(p.astype(np.float32) for p in params),
            np.array(centers, np.float32).reshape(len(labels), 2, -1),
            np.array(radii, np.float32).reshape(len(labels), 2),
        )

    def _inputs(self, points: np.ndarray) -> np.ndarray:
        return (features(points) - self.mean) / self.scale

    def _probabilities(self, x: np.ndarray) -> np.ndarray:
        return _softmax(np.maximum(x @ self.w1 + self.b1, 0.0) @ self.w2 + self.b2)

    def probabilities(self, points: np.ndarray) -> np.ndarray:
        """Return one row of sign probabilities for each hand."""
        return self._probabilities(self._inputs(points))

    def decide(self, points: np.ndarray, threshold: float) -> Tuple[List[str], np.ndarray]:
        """Name each hand, answering "everyday" when unsure or when it looks new.

        A network always picks one of the signs it knows, even for a hand unlike
        any of them. The distance check catches those.
        """
        x = self._inputs(points)
        chances = self._probabilities(x)
        best = chances.argmax(axis=1)
        distance = np.sqrt(((x[:, None] - self.centers[best]) ** 2).mean(axis=2))
        familiar = (distance <= self.radii[best]).any(axis=1)
        sure = chances[np.arange(len(best)), best] >= threshold
        names = [
            self.labels[b] if ok else EVERYDAY for b, ok in zip(best, sure & familiar)
        ]
        return names, chances

    def to_arrays(self) -> Dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in self.ARRAYS} | {
            "labels": np.array(self.labels)
        }

    @classmethod
    def from_arrays(cls, data) -> "SignModel":
        model = cls([str(name) for name in data["labels"]], *(data[name] for name in cls.ARRAYS))
        count, inputs = len(model.labels), 46
        shapes = {
            "mean": (inputs,), "scale": (inputs,), "w1": (inputs, HIDDEN_UNITS),
            "b1": (HIDDEN_UNITS,), "w2": (HIDDEN_UNITS, count), "b2": (count,),
            "centers": (count, 2, inputs), "radii": (count, 2),
        }
        for name, shape in shapes.items():
            values = getattr(model, name)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"The saved model's {name} is damaged.")
        return model


# ── Evaluation ───────────────────────────────────────────────────────────────

@dataclass
class Evaluation:
    """Results on recordings the network was not trained on."""
    labels: List[str]
    confusion: List[List[int]]            # Row: true sign. Column: the answer.
    rules_accuracy: Optional[float] = None         # Hand-written rules, signs they know
    model_accuracy_same: Optional[float] = None    # The network on those same signs
    rules_labels: List[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(map(sum, self.confusion))

    @property
    def accuracy(self) -> float:
        return sum(row[i] for i, row in enumerate(self.confusion)) / max(self.total, 1)

    def recall(self, i: int) -> float:
        """Of the times this sign was shown, how often it was recognised."""
        return self.confusion[i][i] / max(sum(self.confusion[i]), 1)

    def precision(self, i: int) -> float:
        """Of the times this sign was answered, how often that was right."""
        return self.confusion[i][i] / max(sum(row[i] for row in self.confusion), 1)


def cross_validate(
    points: np.ndarray, names: Sequence[str], takes: Sequence[int], threshold: float
) -> List[str]:
    """Answer every example with a network that never saw its recording.

    Frames of one recording are nearly identical. Splitting them at random would
    put copies of the test examples in the training set and flatter the result,
    so whole recordings are held out instead.
    """
    names, takes = np.array(names), np.array(takes)
    fold = np.zeros(len(names), int)
    for name in set(names.tolist()):
        for position, take in enumerate(sorted(set(takes[names == name].tolist()))):
            fold[(names == name) & (takes == take)] = position % FOLDS

    answers = np.full(len(names), EVERYDAY, dtype=object)
    for held_out in range(FOLDS):
        test = fold == held_out
        if test.any():
            model = SignModel.train(points[~test], names[~test].tolist())
            answers[test] = model.decide(points[test], threshold)[0]
    return answers.tolist()


def confusion_matrix(
    labels: Sequence[str], truth: Sequence[str], answers: Sequence[str]
) -> List[List[int]]:
    index = {name: i for i, name in enumerate(labels)}
    table = [[0] * len(labels) for _ in labels]
    for true, answer in zip(truth, answers):
        table[index[true]][index[answer]] += 1
    return table
