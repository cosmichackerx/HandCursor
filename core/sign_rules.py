"""A rule-based expert system that names hand signs by forward chaining.

It works in three steps: facts are read from the hand, IF-THEN rules turn facts
into new facts until nothing changes, and the conclusions name the sign. Nothing
is learned, which makes it a fair rival for the trained network and shows a
reasoning chain that a person can follow.
"""

from __future__ import annotations

from typing import FrozenSet, List, Optional, Set, Tuple

import numpy as np

# Signs that HandCursor already uses. A new sign must not look like these.
BUILT_IN = {
    "left_click": "Left click",
    "right_click": "Right click",
    "scroll": "Scroll",
    "move_window": "Move window",
    "open_hand": "Open hand",
    "move_cursor": "Move cursor",
}

# Signs the rules can name, and a first action for each.
KNOWN_SIGNS = {
    "Thumbs up": "volume_up",
    "Thumbs down": "volume_down",
    "Rock on": "play_pause",
    "Call me": "next_track",
    "Little finger": "mute",
}

Rule = Tuple[FrozenSet[str], str]

# IF all of these facts hold THEN add this one.
RULES: List[Rule] = [
    (frozenset(conditions), conclusion)
    for conditions, conclusion in (
        # Steps on the way
        ({"middle_curled", "ring_curled"}, "middle_pair_curled"),
        ({"index_curled", "middle_pair_curled", "little_curled"}, "all_fingers_curled"),
        ({"index_up", "middle_up", "ring_up", "little_up"}, "all_fingers_up"),
        # Signs HandCursor already uses
        ({"thumb_touches_index"}, "left_click"),
        ({"index_up", "middle_up", "ring_curled", "little_curled"}, "right_click"),
        ({"index_up", "middle_up", "ring_up", "little_curled"}, "scroll"),
        ({"index_up", "middle_pair_curled", "little_curled"}, "move_cursor"),
        ({"all_fingers_up", "thumb_out"}, "open_hand"),
        ({"all_fingers_curled", "thumb_in"}, "move_window"),
        # Extra signs
        ({"all_fingers_curled", "thumb_out", "thumb_points_up"}, "Thumbs up"),
        ({"all_fingers_curled", "thumb_out", "thumb_points_down"}, "Thumbs down"),
        ({"index_up", "middle_pair_curled", "little_up", "thumb_apart"}, "Rock on"),
        ({"index_curled", "middle_pair_curled", "little_up", "thumb_out"}, "Call me"),
        ({"index_curled", "middle_pair_curled", "little_up", "thumb_in"}, "Little finger"),
    )
]

_FINGERS = (("index", 6, 8), ("middle", 10, 12), ("ring", 14, 16), ("little", 18, 20))


def read_facts(points: np.ndarray) -> Set[str]:
    """Describe one hand, given as (21, 2) points, with simple facts."""
    p = points.tolist()  # Plain numbers are faster than small arrays here

    def distance(a: int, b: int) -> float:
        return ((p[a][0] - p[b][0]) ** 2 + (p[a][1] - p[b][1]) ** 2) ** 0.5

    palm = max(distance(0, 9), 1.2 * distance(5, 17), 1e-3)
    facts = set()
    for name, middle, tip in _FINGERS:
        reach = (distance(0, tip) - distance(0, middle)) / palm
        if reach > 0.15:
            facts.add(f"{name}_up")
        elif reach < 0.05:
            facts.add(f"{name}_curled")

    facts.add("thumb_out" if distance(4, 5) > 0.55 * palm else "thumb_in")
    rise = (p[2][1] - p[4][1]) / palm
    if rise > 0.35:
        facts.add("thumb_points_up")
    elif rise < -0.35:
        facts.add("thumb_points_down")
    # The index must be straight-ish: in a fist the thumb rests on it.
    touching = distance(4, 8) < 0.25 * palm
    if touching and "index_curled" not in facts:
        facts.add("thumb_touches_index")
    elif not touching:
        facts.add("thumb_apart")
    return facts


def forward_chain(facts: Set[str]) -> Tuple[Set[str], List[Rule]]:
    """Apply rules until no new fact appears; also return the rules that fired."""
    known, chain = set(facts), []
    changed = True
    while changed:
        changed = False
        for rule in RULES:
            conditions, conclusion = rule
            if conclusion not in known and conditions <= known:
                known.add(conclusion)
                chain.append(rule)
                changed = True
    return known, chain


def name_sign(points: np.ndarray) -> Optional[str]:
    """Return the extra sign that the rules conclude, or None."""
    known, _ = forward_chain(read_facts(points))
    if any(sign in known for sign in BUILT_IN):
        return None
    return next((sign for sign in KNOWN_SIGNS if sign in known), None)


def built_in_sign(points: np.ndarray) -> Optional[str]:
    """Return the name of the HandCursor gesture this hand would trigger, or None."""
    known, _ = forward_chain(read_facts(points))
    return next((title for sign, title in BUILT_IN.items() if sign in known), None)


def explain(points: np.ndarray) -> Tuple[List[str], List[str], str]:
    """Return the facts, the reasoning steps and the conclusion, ready to show."""
    facts = read_facts(points)
    known, chain = forward_chain(facts)

    def words(fact: str) -> str:
        return BUILT_IN.get(fact, fact).replace("_", " ")

    steps = [
        f"IF {' + '.join(sorted(words(c) for c in conditions))} THEN {words(conclusion)}"
        for conditions, conclusion in chain
    ]
    answer = next((title for sign, title in BUILT_IN.items() if sign in known), None)
    answer = answer or next((sign for sign in KNOWN_SIGNS if sign in known), "No rule matches")
    return sorted(words(fact) for fact in facts), steps, answer
