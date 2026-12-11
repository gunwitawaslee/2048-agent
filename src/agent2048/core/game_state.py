"""Immutable snapshot of a running game."""

from dataclasses import dataclass

from agent2048.core.board import Board


@dataclass(frozen=True, slots=True)
class GameState:
    board: Board
    score: int = 0
    highest_tile: int | None = None
    move_count: int = 0
    is_game_over: bool = False

    def __post_init__(self) -> None:
        if self.score < 0 or self.move_count < 0:
            raise ValueError("Score and move count cannot be negative.")
        actual_highest = self.board.maximum_tile
        if self.highest_tile is None:
            object.__setattr__(self, "highest_tile", actual_highest)
        elif self.highest_tile != actual_highest:
            raise ValueError("highest_tile must match the board's maximum tile.")
