"""Pure directional movement, independent of random tile spawning."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from agent2048.core.board import BOARD_SIZE, Board


class Direction(StrEnum):
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True, slots=True)
class MoveResult:
    board: Board
    score_gained: int
    changed: bool


def _merge_line(line: list[int]) -> tuple[list[int], int]:
    compact = [value for value in line if value]
    merged: list[int] = []
    score = 0
    index = 0
    while index < len(compact):
        if index + 1 < len(compact) and compact[index] == compact[index + 1]:
            value = compact[index] * 2
            merged.append(value)
            score += value
            index += 2
        else:
            merged.append(compact[index])
            index += 1
    return merged + [0] * (BOARD_SIZE - len(merged)), score


def move_board(board: Board, direction: Direction) -> MoveResult:
    """Apply a move without mutating the input board or spawning a tile."""
    source = board.to_lists()
    score = 0
    if direction in (Direction.LEFT, Direction.RIGHT):
        rows: list[list[int]] = []
        for row in source:
            oriented = row if direction is Direction.LEFT else row[::-1]
            result, gained = _merge_line(oriented)
            rows.append(result if direction is Direction.LEFT else result[::-1])
            score += gained
        output = rows
    else:
        output = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        for column in range(BOARD_SIZE):
            line = [source[row_index][column] for row_index in range(BOARD_SIZE)]
            oriented = line if direction is Direction.UP else line[::-1]
            result, gained = _merge_line(oriented)
            if direction is Direction.DOWN:
                result.reverse()
            for row_index, value in enumerate(result):
                output[row_index][column] = value
            score += gained
    next_board = Board(output)
    return MoveResult(next_board, score, next_board != board)
