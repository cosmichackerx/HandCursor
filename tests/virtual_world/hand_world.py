"""A simulated typing world for learning how real hands behave on camera.

Virtual hands type real phrases with forward-kinematic fingers. The world adds
the problems of the real setup: a slow webcam, landmark noise, tracker dropouts,
imprecise aim, shallow taps, and neighbouring fingers that move together.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from core.hand_tracker import HandData
from core.touch_typing import TOUCH_BOTTOM, TOUCH_LEFT, TOUCH_RIGHT, TOUCH_TOP, TouchParams
from core.virtual_keyboard import KEYBOARD_UNITS, LETTER_LAYER, ROW_COUNT, VirtualKeyboard, key_spans

# Hand shape in palm units (wrist to middle knuckle = 1), for a right hand.
_MCPS = {0: (-0.34, 1.0), 1: (-0.10, 1.05), 2: (0.14, 0.98), 3: (0.36, 0.86)}
_SEGMENTS = {
    0: (0.46, 0.27, 0.22),
    1: (0.50, 0.31, 0.23),
    2: (0.46, 0.29, 0.23),
    3: (0.37, 0.21, 0.20),
}
_FAN = {0: -0.13, 1: -0.03, 2: 0.07, 3: 0.19}  # Radians from vertical
_JOINT_BEND = (1.05, 1.75, 1.2)  # Radians at full flex
_THUMB = ((-0.32, 0.22), (-0.56, 0.44), (-0.74, 0.62), (-0.88, 0.76))
_INDEX_TIP_LANDMARK = 8

FINGER_FOR_LETTER = {
    **dict.fromkeys("qaz", ("left", 3)), **dict.fromkeys("wsx", ("left", 2)),
    **dict.fromkeys("edc", ("left", 1)), **dict.fromkeys("rfvtgb", ("left", 0)),
    **dict.fromkeys("yhnujm", ("right", 0)), **dict.fromkeys("ik,", ("right", 1)),
    **dict.fromkeys("ol.", ("right", 2)), **dict.fromkeys("p?", ("right", 3)),
}


@dataclass(frozen=True)
class World:
    """One set of conditions to type in."""
    fps: float = 12.0
    jitter: float = 0.004
    dropout: float = 0.03
    aim_error: float = 0.14       # Key widths
    tap_depth: Tuple[float, float] = (0.24, 0.5)
    tap_seconds: Tuple[float, float] = (0.15, 0.26)
    coupling: Tuple[float, float] = (0.15, 0.45)
    pause_seconds: Tuple[float, float] = (0.12, 0.4)
    palm_size: Tuple[float, float] = (0.16, 0.20)
    two_hands: bool = True


@dataclass
class Outcome:
    """How one typed phrase turned out."""
    expected: str
    typed: str
    seconds: float

    @property
    def accuracy(self) -> float:
        errors = edit_distance(self.expected, self.typed)
        return max(0.0, 1.0 - errors / max(len(self.expected), 1))

    @property
    def wpm(self) -> float:
        return len(self.typed) / 5.0 / max(self.seconds / 60.0, 1e-6)


def edit_distance(first: str, second: str) -> int:
    """Return the Levenshtein distance between two strings."""
    previous = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        current = [i]
        for j, b in enumerate(second, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def key_center(char: str) -> Tuple[float, float]:
    """Return a key's centre as a camera position for the touch area."""
    for row_index, row in enumerate(LETTER_LAYER):
        for key, (start, end) in zip(row, key_spans(row)):
            if key.value == char:
                u = (start + end) / 2 / KEYBOARD_UNITS
                v = (row_index + 0.5) / ROW_COUNT
                return (
                    TOUCH_LEFT + u * (TOUCH_RIGHT - TOUCH_LEFT),
                    TOUCH_TOP + v * (TOUCH_BOTTOM - TOUCH_TOP),
                )
    raise ValueError(char)


class SimHand:
    """One scripted hand: where it goes and when its fingers move."""

    def __init__(self, side: str, palm_size: float, home: Tuple[float, float], rng: random.Random):
        self.side = side
        self.palm_size = palm_size
        self.mirror = -1.0 if side == "left" else 1.0
        self.waypoints: List[Tuple[float, float, float]] = [(0.0, home[0], home[1])]
        self.taps: List[Tuple[float, float, int, float, float]] = []
        self.pinches: List[Tuple[float, float]] = []
        self.tilt = rng.uniform(-0.12, 0.12)
        self.tremor = rng.uniform(0, 6.0)

    def rest_tip_offset(self, finger: int) -> Tuple[float, float]:
        """Return the fingertip's camera offset from the wrist at rest."""
        points = self.landmarks(0.0, 0.0, [0.0] * 4, 0.0)
        tip = points[(finger + 1) * 4 + 4]
        return tip[0], tip[1]

    def add_tap(self, start, seconds, finger, depth, coupling) -> None:
        self.taps.append((start, seconds, finger, depth, coupling))

    def position(self, t: float) -> Tuple[float, float]:
        points = self.waypoints
        if t <= points[0][0]:
            return points[0][1], points[0][2]
        for (t0, x0, y0), (t1, x1, y1) in zip(points, points[1:]):
            if t <= t1:
                s = (t - t0) / max(t1 - t0, 1e-6)
                s = s * s * (3 - 2 * s)
                return x0 + (x1 - x0) * s, y0 + (y1 - y0) * s
        return points[-1][1], points[-1][2]

    def flex_at(self, t: float) -> List[float]:
        flex = [0.02 + 0.015 * math.sin(self.tremor + t * 5.0 + i) for i in range(4)]
        for start, seconds, finger, depth, coupling in self.taps:
            if start <= t <= start + seconds:
                amount = math.sin(math.pi * (t - start) / seconds) ** 2
                flex[finger] += depth * amount
                for other in (finger - 1, finger + 1):
                    if 0 <= other < 4:
                        flex[other] += depth * coupling * amount
        return flex

    def pinch_at(self, t: float) -> float:
        for start, seconds in self.pinches:
            if start <= t <= start + seconds:
                return min(1.0, math.sin(math.pi * (t - start) / seconds) * 1.6)
        return 0.0

    def landmarks(self, wrist_x, wrist_y, flex, pinch) -> List[Tuple[float, float, float]]:
        size, mirror = self.palm_size, self.mirror
        cos_t, sin_t = math.cos(self.tilt), math.sin(self.tilt)

        def place(x: float, y: float) -> Tuple[float, float, float]:
            px, py = x * mirror * size, -y * size
            return (wrist_x + px * cos_t - py * sin_t, wrist_y + px * sin_t + py * cos_t, 0.0)

        points: List[Tuple[float, float, float]] = [place(0.0, 0.0)] * 21
        points[0] = place(0.0, 0.0)
        for finger in range(4):
            x, y = _MCPS[finger]
            first = 5 + finger * 4
            points[first] = place(x, y)
            angle = 0.0
            for joint, (length, bend) in enumerate(zip(_SEGMENTS[finger], _JOINT_BEND)):
                angle += bend * flex[finger]
                reach = length * math.cos(angle)  # The camera sees bends foreshortened
                x += math.sin(_FAN[finger]) * reach
                y += math.cos(_FAN[finger]) * reach
                points[first + 1 + joint] = place(x, y)

        for joint, (x, y) in enumerate(_THUMB):
            points[1 + joint] = place(x, y)
        if pinch > 0.0:
            tip = points[_INDEX_TIP_LANDMARK]
            rest = points[4]
            points[4] = (
                rest[0] + (tip[0] - rest[0]) * pinch,
                rest[1] + (tip[1] - rest[1]) * pinch,
                0.0,
            )
        return points


def _plan(text: str, world: World, rng: random.Random) -> Tuple[List[SimHand], float]:
    """Script every hand movement and finger tap needed to type the text."""
    size_left, size_right = rng.uniform(*world.palm_size), rng.uniform(*world.palm_size)
    left = SimHand("left", size_left, (0.30, 0.62), rng)
    right = SimHand("right", size_right, (0.70, 0.62), rng)
    hands = {"left": left, "right": right} if world.two_hands else {"left": right, "right": right}
    key_width = (TOUCH_RIGHT - TOUCH_LEFT) / KEYBOARD_UNITS
    key_height = (TOUCH_BOTTOM - TOUCH_TOP) / ROW_COUNT

    t = 0.6
    for char in text:
        if char == " ":
            hand = hands["right"] if rng.random() < 0.6 else hands["left"]
            seconds = rng.uniform(0.16, 0.26)
            hand.pinches.append((t, seconds))
            t += seconds + rng.uniform(*world.pause_seconds)
            continue

        side, finger = FINGER_FOR_LETTER[char]
        hand = hands[side]
        if not world.two_hands:
            finger = 0 if finger in (0, 1) else 1
        target_x, target_y = key_center(char)
        target_x += rng.gauss(0, world.aim_error) * key_width
        target_y += rng.gauss(0, world.aim_error) * key_height
        tip_x, tip_y = hand.rest_tip_offset(finger)
        goal = (target_x - tip_x, target_y - tip_y)

        start = hand.position(t)
        distance = math.dist(start, goal)
        travel = 0.08 + distance * 1.1
        hand.waypoints.append((t, *start))
        hand.waypoints.append((t + travel, *goal))
        t += travel + rng.uniform(0.04, 0.12)

        seconds = rng.uniform(*world.tap_seconds)
        hand.add_tap(t, seconds, finger, rng.uniform(*world.tap_depth), rng.uniform(*world.coupling))
        t += seconds + rng.uniform(*world.pause_seconds)

    unique = {id(h): h for h in hands.values()}
    return list(unique.values()), t + 0.5


def type_phrase(
    text: str,
    world: World,
    params: Optional[TouchParams] = None,
    seed: int = 0,
) -> Outcome:
    """Run a keyboard through a simulated typing session and return what it typed."""
    rng = random.Random(seed)
    sim_hands, duration = _plan(text, world, rng)
    keyboard = VirtualKeyboard(mode="touch", touch_params=params or TouchParams())

    now = 0.0
    keyboard.open(now)
    typed: List[str] = []
    while now < duration:
        now += rng.uniform(0.9, 1.1) / world.fps
        frame_hands: List[HandData] = []
        for hand in sim_hands:
            if rng.random() < world.dropout:
                continue
            x, y = hand.position(now)
            points = hand.landmarks(x, y, hand.flex_at(now), hand.pinch_at(now))
            bias_x, bias_y = rng.gauss(0, world.jitter), rng.gauss(0, world.jitter)
            noisy = [
                (
                    px + bias_x + rng.gauss(0, world.jitter),
                    py + bias_y + rng.gauss(0, world.jitter),
                    pz,
                )
                for px, py, pz in points
            ]
            frame_hands.append(
                HandData(landmarks=noisy, handedness="Right", landmark_pixels=[(0, 0)] * 21)
            )
        rng.shuffle(frame_hands)
        update = keyboard.update(frame_hands[0] if frame_hands else None, now, hands=frame_hands)
        typed.extend(event.text for event in update.events)
    return Outcome(expected=text, typed="".join(typed), seconds=duration)


def score(
    phrases: Sequence[str],
    worlds: Sequence[World],
    params: Optional[TouchParams],
    seed: int = 1,
) -> Tuple[float, float]:
    """Return mean accuracy and speed across every phrase in every world."""
    outcomes = [
        type_phrase(phrase, world, params, seed + w * 101 + p * 7)
        for w, world in enumerate(worlds)
        for p, phrase in enumerate(phrases)
    ]
    return (
        sum(outcome.accuracy for outcome in outcomes) / len(outcomes),
        sum(outcome.wpm for outcome in outcomes) / len(outcomes),
    )
