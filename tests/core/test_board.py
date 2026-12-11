import pytest

from agent2048.core.board import Board


def test_valid_board_and_copy() -> None:
    source = [[2, 4, 8, 16], [0, 0, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]]
    board = Board(source)
    source[0][0] = 64
    assert board.cells[0][0] == 2
    assert board.copy() == board
    assert board.copy() is not board


@pytest.mark.parametrize("cells", [[[0] * 4] * 3, [[0] * 3] * 4])
def test_invalid_dimensions(cells: list[list[int]]) -> None:
    with pytest.raises(ValueError):
        Board(cells)


@pytest.mark.parametrize("value", [-2, 3, 1.5, True])
def test_invalid_tile(value: int | float | bool) -> None:
    cells = [[0] * 4 for _ in range(4)]
    cells[0][0] = value  # type: ignore[list-item]
    with pytest.raises(ValueError):
        Board(cells)


def test_empty_and_maximum() -> None:
    board = Board([[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    assert board.has_empty_cells
    assert len(board.empty_cells) == 15
    assert board.maximum_tile == 2
    assert board.to_lists()[0][0] == 2


def test_full_empty_board_maximum() -> None:
    assert not Board(
        [[2, 4, 8, 16], [32, 64, 128, 256], [512, 1024, 2048, 4096], [8192, 2, 4, 8]]
    ).has_empty_cells
    assert Board([[0] * 4 for _ in range(4)]).maximum_tile == 0
