"""Immutable 4-by-4 board representation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

BOARD_SIZE = 4


@dataclass(frozen=True, slots=True, init=False)
class Board:
    """A defensive, immutable snapshot of a 2048 board."""

    cells: tuple[tuple[int, ...], ...]

    def __init__(self, cells: Sequence[Sequence[int]]) -> None:
        if len(cells) != BOARD_SIZE:
            raise ValueError(f"Board must have exactly {BOARD_SIZE} rows.")
        normalized = tuple(tuple(row) for row in cells)
        if any(len(row) != BOARD_SIZE for row in normalized):
            raise ValueError(f"Each board row must have exactly {BOARD_SIZE} cells.")
        for row in normalized:
            for value in row:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError("Tile values must be integers.")
                if value < 0 or (value != 0 and value & (value - 1)):
                    raise ValueError("Tile values must be zero or a positive power of two.")
        object.__setattr__(self, "cells", normalized)

    def copy(self) -> Board:
        """Return an independent board snapshot (boards themselves are immutable)."""
        return Board(self.cells)

    @property
    def has_empty_cells(self) -> bool:
        return any(value == 0 for row in self.cells for value in row)

    @property
    def empty_cells(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (r, c) for r, row in enumerate(self.cells) for c, value in enumerate(row) if value == 0
        )

    @property
    def maximum_tile(self) -> int:
        return max(value for row in self.cells for value in row)

    def to_lists(self) -> list[list[int]]:
        """Return a mutable copy suitable for display or external integrations."""
        return [list(row) for row in self.cells]
