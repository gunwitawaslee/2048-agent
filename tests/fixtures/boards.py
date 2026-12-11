"""Reusable board fixtures."""

from agent2048.core.board import Board


def board_with_row(row: list[int]) -> Board:
    return Board([row, [0] * 4, [0] * 4, [0] * 4])
