"""Run the current cursor, click, and drag regression scenarios."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    suite = unittest.defaultTestLoader.discover(
        str(ROOT / "tests"),
        pattern="test_gesture_scenarios.py",
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun < 19:
        print(f"Expected at least 19 scenarios, ran {result.testsRun}.", file=sys.stderr)
        return 1
    if result.wasSuccessful():
        print(f"\nVerified all {result.testsRun} cursor and gesture scenarios.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
