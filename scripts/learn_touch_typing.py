"""Learn fingertip tap settings in the virtual typing world.

Random search on training phrases, then an honest score on phrases and random
seeds the search never saw. The winner is saved to assets/touch_tuning.json,
which the real app loads at startup.

Run with: python scripts/learn_touch_typing.py [candidates]
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.touch_typing import TUNING_PATH, TouchParams  # noqa: E402
from tests.virtual_world.hand_world import World, score, type_phrase  # noqa: E402

TRAIN_PHRASES = (
    "the quick brown fox",
    "typing with my hands",
    "good morning world",
    "please send the file",
)
HELD_OUT_PHRASES = (
    "jumps over the lazy dog",
    "virtual keyboard works",
    "meet me at noon today",
    "how much wood could chuck",
    "pack my box with five jugs",
    "we should go home early",
    "my laptop camera sees me",
    "bright stars over quiet hills",
)

# Frame rates cover what the app reached on the real laptop (8 to 12) and what
# the faster tracking mode should reach (up to 18).
WORLDS = (
    World(fps=9),
    World(fps=12),
    World(fps=15),
    World(fps=18),
    World(fps=12, jitter=0.007, dropout=0.08),
    World(fps=15, jitter=0.002, dropout=0.0),
    World(fps=12, two_hands=False),
    World(fps=12, tap_depth=(0.2, 0.34)),
    World(fps=24),
)


def sample(rng: random.Random) -> TouchParams:
    return TouchParams(
        tap_drop=rng.uniform(0.08, 0.3),
        confirm_ratio=rng.uniform(0.2, 0.8),
        onset_seconds=rng.uniform(0.12, 0.45),
        settle_fraction=rng.uniform(0.25, 0.6),
        rest_rate=rng.uniform(0.03, 0.3),
        rearm_fraction=rng.uniform(0.25, 0.9),
        near_miss_ratio=rng.uniform(0.4, 1.0),
        whole_hand_fingers=rng.choice((3, 4)),
        tip_smoothing=rng.uniform(0.5, 0.95),
    )


def mutate(best: TouchParams, rng: random.Random) -> TouchParams:
    return replace(
        best,
        tap_drop=min(0.4, max(0.05, best.tap_drop * rng.uniform(0.85, 1.15))),
        confirm_ratio=min(0.9, max(0.1, best.confirm_ratio * rng.uniform(0.85, 1.15))),
        onset_seconds=min(0.5, max(0.1, best.onset_seconds * rng.uniform(0.85, 1.15))),
        settle_fraction=min(0.7, max(0.2, best.settle_fraction * rng.uniform(0.85, 1.15))),
        rest_rate=min(0.4, max(0.02, best.rest_rate * rng.uniform(0.85, 1.15))),
        rearm_fraction=min(1.0, max(0.15, best.rearm_fraction * rng.uniform(0.85, 1.15))),
        near_miss_ratio=min(1.0, max(0.3, best.near_miss_ratio * rng.uniform(0.85, 1.15))),
        tip_smoothing=min(0.98, max(0.4, best.tip_smoothing * rng.uniform(0.9, 1.1))),
    )


def objective(params: TouchParams) -> float:
    """Reward the average world, and refuse to sacrifice the hardest one."""
    results = [score(TRAIN_PHRASES, (world,), params, seed=1)[0] for world in WORLDS]
    return sum(results) / len(results) + 0.1 * min(results)


def main() -> int:
    candidates = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    rng = random.Random(2026)

    defaults = TouchParams()
    best = TouchParams(tap_drop=0.1)  # A safe start from the signal measurements
    best_score = objective(best)
    print(f"start: objective {best_score:.3f}")

    # Half the budget explores broadly, then the rest refines the best so far.
    for trial in range(candidates):
        candidate = sample(rng) if trial < candidates // 2 else mutate(best, rng)
        result = objective(candidate)
        if result > best_score:
            best, best_score = candidate, result
            print(f"trial {trial:3d}: objective {result:.3f}")

    print("\nHeld-out phrases and seeds the search never saw:")
    print(f"{'world':<34}{'before':>8}{'learned':>9}{'wpm':>7}")
    total = 0.0
    rows = {}
    for world in WORLDS:
        before, _ = score(HELD_OUT_PHRASES, (world,), defaults, seed=9001)
        after, wpm = score(HELD_OUT_PHRASES, (world,), best, seed=9001)
        total += after
        hands = "2 hands" if world.two_hands else "1 hand"
        name = f"{world.fps:g} FPS, {hands}, jitter {world.jitter}"
        rows[name] = {"accuracy": round(after, 3), "wpm": round(wpm, 1)}
        print(f"{name:<34}{before:>8.1%}{after:>9.1%}{wpm:>7.1f}")
    held_out = total / len(WORLDS)
    print(f"{'mean':<34}{'':>8}{held_out:>9.1%}")

    sample_run = type_phrase(HELD_OUT_PHRASES[0], World(fps=12), best, seed=9001)
    print(f"\nexample at 12 FPS: {sample_run.expected!r} -> {sample_run.typed!r}")

    TUNING_PATH.write_text(
        json.dumps(
            {
                "params": best.as_dict(),
                "held_out_accuracy": round(held_out, 3),
                "held_out_worlds": rows,
                "source": "scripts/learn_touch_typing.py (simulated hands)",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved {TUNING_PATH}")
    print(best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
