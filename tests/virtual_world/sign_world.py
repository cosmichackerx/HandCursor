"""Simulated hands that hold signs, for testing the trainable recogniser."""

from __future__ import annotations

import math
import random
from typing import List, Tuple

from core.hand_tracker import HandData
from core.sign_model import EVERYDAY
from tests.virtual_world.hand_world import SimHand

# Sign: (how far index..little are curled, thumb, degrees the hand is turned)
POSES = {
    "thumbs_up": ((1, 1, 1, 1), "out", 60),
    "thumbs_down": ((1, 1, 1, 1), "out", -120),
    "rock_on": ((0, 1, 1, 0), "in", 0),
    "call_me": ((1, 1, 1, 0), "out", 0),
    "little_finger": ((1, 1, 1, 0), "in", 0),
}
# What a hand does while using HandCursor normally.
EVERYDAY_POSES = (
    ((0, 1, 1, 1), "in", 0), ((0, 1, 1, 1), "out", 0), ((0, 0, 1, 1), "in", 0),
    ((0, 0, 0, 1), "in", 0), ((0, 0, 0, 0), "out", 0), ((1, 1, 1, 1), "in", 0),
    ((0.4, 0.5, 0.5, 0.5), "out", 0), ((0.2, 0.9, 0.9, 0.9), "pinch", 0),
)
_THUMBS = {
    "out": ((-0.32, 0.22), (-0.58, 0.44), (-0.80, 0.60), (-1.00, 0.72)),
    "in": ((-0.30, 0.24), (-0.46, 0.50), (-0.34, 0.74), (-0.14, 0.82)),
}


def make_hand(pose, rng: random.Random, style: dict, jitter: float = 0.004) -> HandData:
    """Draw one noisy frame of a pose, the way one person holds it in one take."""
    curls, thumb, degrees = pose
    hand = SimHand(style["side"], style["size"], (0.5, 0.6), random.Random(1))
    hand.tilt = math.radians(style["tilt"] + rng.gauss(0, 2)) + hand.mirror * math.radians(degrees)
    flex = [min(max(c * style["curl"] + rng.gauss(0, 0.03), 0.0), 1.1) for c in curls]
    pinched = thumb == "pinch"
    x, y = style["x"] + rng.gauss(0, 0.01), style["y"] + rng.gauss(0, 0.01)
    points = hand.landmarks(x, y, flex, 1.0 if pinched else 0.0)
    if not pinched:
        c, s, size = math.cos(hand.tilt), math.sin(hand.tilt), hand.palm_size
        for joint, (tx, ty) in enumerate(_THUMBS[thumb]):
            px, py = tx * hand.mirror * size, -ty * size
            points[1 + joint] = (x + px * c - py * s, y + px * s + py * c, 0.0)
    noise = jitter * style["size"] / 0.18
    points = [(px + rng.gauss(0, noise), py + rng.gauss(0, noise), 0.0) for px, py, _ in points]
    return HandData(points, "Left" if style["side"] == "left" else "Right", [(0, 0)] * 21, 0.9)


def random_style(rng: random.Random, side: str = "right") -> dict:
    """How this take differs from others: distance, angle and place."""
    return {
        "side": side, "size": rng.uniform(0.12, 0.24), "tilt": rng.uniform(-12, 12),
        "curl": rng.uniform(0.85, 1.0), "x": rng.uniform(0.35, 0.65), "y": rng.uniform(0.45, 0.7),
    }


def take(sign: str, seed: int, frames: int = 40, side: str = "right") -> List[HandData]:
    """Return one recording of a sign, or of everyday movement."""
    rng = random.Random(f"{sign}-{seed}-{side}")
    style = random_style(rng, side)
    if sign != EVERYDAY:
        return [make_hand(POSES[sign], rng, style) for _ in range(frames)]
    hands, poses = [], list(EVERYDAY_POSES)
    rng.shuffle(poses)
    for i in range(frames * 2):
        now, after = poses[i // 10 % len(poses)], poses[(i // 10 + 1) % len(poses)]
        blend = max(0.0, (i % 10 - 6) / 4)  # Fingers travel between poses
        curls = tuple(a + (b - a) * blend for a, b in zip(now[0], after[0]))
        hands.append(make_hand((curls, now[1], now[2]), rng, style))
    return hands


def dataset(signs: Tuple[str, ...], takes: range, side: str = "right"):
    """Return (hands, names, take numbers) for several recordings of each sign."""
    hands, names, numbers = [], [], []
    for sign in (EVERYDAY, *signs):
        for number in takes:
            recorded = take(sign, number, side=side)
            hands += recorded
            names += [sign] * len(recorded)
            numbers += [number] * len(recorded)
    return hands, names, numbers
