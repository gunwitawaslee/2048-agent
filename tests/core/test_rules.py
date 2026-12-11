import random

import pytest

from agent2048.core.board import Board
from agent2048.core.game_state import GameState
from agent2048.core.moves import Direction
from agent2048.core.rules import apply_move, is_game_over, spawn_tile


class FixedRng(random.Random):
    def __init__(self, roll: float, index: int = 0) -> None:
        super().__init__(0)
        self.roll = roll
        self.index = index
        self.random_calls = 0
        self.index_calls = 0

    def random(self) -> float:
        self.random_calls += 1
        return self.roll

    def randrange(self, *args: int) -> int:
        self.index_calls += 1
        return self.index % args[0]


def test_spawn_probabilities_are_deterministic() -> None:
    board = Board([[0] * 4 for _ in range(4)])
    assert spawn_tile(board, FixedRng(0.899)).cells[0][0] == 2
    assert spawn_tile(board, FixedRng(0.9)).cells[0][0] == 4


def test_score_and_valid_move_spawns() -> None:
    board = Board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    rng = FixedRng(0.0, 0)
    state, result = apply_move(GameState(board), Direction.LEFT, rng)
    assert result.score_gained == 4
    assert state.score == 4
    assert state.move_count == 1
    assert state.board.cells[0] == (4, 2, 0, 0)


def test_no_spawn_on_invalid_move() -> None:
    board = Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    rng = FixedRng(0.0)
    state = GameState(board)
    next_state, result = apply_move(state, Direction.LEFT, rng)
    assert next_state is state
    assert not result.changed
    assert rng.random_calls == 0
    assert rng.index_calls == 0


def test_spawn_full_board_and_bad_probabilities() -> None:
    full = Board([[2, 4, 8, 16], [32, 64, 128, 256], [512, 1024, 2, 4], [8, 16, 32, 64]])
    rng = FixedRng(0)
    assert spawn_tile(full, rng) is full
    with pytest.raises(ValueError, match="sum to 1"):
        spawn_tile(Board([[0] * 4 for _ in range(4)]), rng, {2: 0.8, 4: 0.1})


def test_game_over_rules() -> None:
    locked = Board([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    mergeable = Board([[2, 2, 4, 8], [4, 8, 16, 32], [8, 16, 32, 64], [16, 32, 64, 128]])
    assert is_game_over(locked)
    assert not is_game_over(mergeable)
    assert not is_game_over(Board([[0] * 4 for _ in range(4)]))


def test_horizontal_merge_also_prevents_game_over() -> None:
    board = Board([[2, 2, 4, 8], [16, 32, 64, 128], [256, 512, 1024, 2048], [4, 8, 16, 32]])
    assert not is_game_over(board)


def test_rng_selects_empty_cell_and_custom_distribution() -> None:
    board = Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    spawned = spawn_tile(board, FixedRng(0.99, 1), {2: 1.0})
    assert spawned.cells[0][2] == 2
    assert board.cells[0][2] == 0


@pytest.mark.parametrize("distribution", [{}, {8: 1.0}, {2: -0.1, 4: 1.1}])
def test_invalid_spawn_distributions(distribution: dict[int, float]) -> None:
    with pytest.raises(ValueError):
        spawn_tile(Board([[0] * 4 for _ in range(4)]), FixedRng(0), distribution)
