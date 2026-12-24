"""Pure geometry for moving a top-level window relative to a grabbed point."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WindowMoveSession:
    """Snapshot of a window and cursor position when a move starts."""

    cursor_x: int
    cursor_y: int
    left: int
    top: int
    right: int
    bottom: int

    @property
    def size(self) -> tuple[int, int]:
        return self.right - self.left, self.bottom - self.top

    def position_for(self, cursor_x: int, cursor_y: int) -> tuple[int, int]:
        """Return the window origin after moving the grab point by a delta."""
        return (
            self.left + cursor_x - self.cursor_x,
            self.top + cursor_y - self.cursor_y,
        )
