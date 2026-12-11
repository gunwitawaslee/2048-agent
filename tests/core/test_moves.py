import pytest

from agent2048.core.board import Board
from agent2048.core.moves import Direction, move_board


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        (Direction.LEFT, [4, 2, 0, 0]),
        (Direction.RIGHT, [0, 0, 2, 4]),
    ],
)
def test_horizontal_moves(direction: Direction, expected: list[int]) -> None:
    board = Board([[2, 0, 2, 2], [0] * 4, [0] * 4, [0] * 4])
    result = move_board(board, direction)
    assert result.board.cells[0] == tuple(expected)
    assert result.score_gained == 4
    assert result.changed
    assert board.cells[0] == (2, 0, 2, 2)


@pytest.mark.parametrize(
    ("direction", "expected"),
    [(Direction.UP, (4, 2, 0, 0)), (Direction.DOWN, (0, 0, 2, 4))],
)
def test_vertical_moves(direction: Direction, expected: tuple[int, ...]) -> None:
    board = Board([[2, 0, 0, 0], [0] * 4, [2, 0, 0, 0], [2, 0, 0, 0]])
    result = move_board(board, direction)
    assert tuple(row[0] for row in result.board.cells) == expected
    assert result.score_gained == 4


def test_two_merges_and_no_double_merge() -> None:
    result = move_board(Board([[2, 2, 2, 2], [0] * 4, [0] * 4, [0] * 4]), Direction.LEFT)
    assert result.board.cells[0] == (4, 4, 0, 0)
    assert result.score_gained == 8
    result = move_board(Board([[4, 4, 8, 0], [0] * 4, [0] * 4, [0] * 4]), Direction.LEFT)
    assert result.board.cells[0] == (8, 8, 0, 0)


def test_full_and_empty_rows_and_noop() -> None:
    board = Board([[2, 4, 8, 16], [0] * 4, [0] * 4, [0] * 4])
    assert move_board(board, Direction.LEFT).board.cells[0] == (2, 4, 8, 16)
    empty = move_board(board, Direction.RIGHT).board
    assert empty.cells[1] == (0, 0, 0, 0)
    assert not move_board(board, Direction.UP).changed
