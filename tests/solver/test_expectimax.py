from agent2048.core.board import Board
from agent2048.core.moves import Direction
from agent2048.solver import ExpectimaxSolver
from agent2048.solver.expectimax import evaluate_board


def test_solver_returns_legal_move_without_mutating_board() -> None:
    board = Board([[2, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    before = board.cells
    result = ExpectimaxSolver(max_depth=1, time_limit_ms=1000).choose_move(board)
    assert result.direction in set(Direction)
    assert result.nodes_evaluated > 0
    assert board.cells == before
    assert not result.timed_out


def test_solver_is_repeatable_and_cache_does_not_change_choice(monkeypatch) -> None:
    import agent2048.solver.expectimax as expectimax

    monkeypatch.setattr(expectimax.time, "perf_counter", lambda: 0.0)
    board = Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    cached = ExpectimaxSolver(max_depth=2, time_limit_ms=1000, use_transposition=True)
    uncached = ExpectimaxSolver(max_depth=2, time_limit_ms=1000, use_transposition=False)
    first = cached.choose_move(board)
    second = cached.choose_move(board)
    plain = uncached.choose_move(board)
    assert first.direction == second.direction == plain.direction
    assert first.expected_value == second.expected_value == plain.expected_value


def test_solver_returns_none_when_no_move_is_legal() -> None:
    board = Board([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    result = ExpectimaxSolver().choose_move(board)
    assert result.direction is None
    assert result.nodes_evaluated == 0


def test_solver_respects_time_limit_with_legal_fallback(monkeypatch) -> None:
    import agent2048.solver.expectimax as expectimax

    clock_values = iter((10.0, 10.01))
    monkeypatch.setattr(expectimax.time, "perf_counter", lambda: next(clock_values))
    board = Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    result = ExpectimaxSolver(max_depth=1, time_limit_ms=1).choose_move(board)
    assert result.direction is not None
    assert result.timed_out
    assert result.nodes_evaluated == 0


def test_heuristic_prefers_space_and_cornered_max_tile() -> None:
    roomy = Board([[64, 2, 0, 0], [4, 8, 0, 0], [0] * 4, [0] * 4])
    crowded = Board([[0, 0, 0, 0], [0, 2, 4, 8], [16, 32, 64, 128], [256, 512, 1024, 2048]])
    assert evaluate_board(roomy) > evaluate_board(crowded)


def test_solver_rejects_invalid_settings_and_spawn_probabilities() -> None:
    import pytest

    with pytest.raises(ValueError, match="max_depth"):
        ExpectimaxSolver(max_depth=0)
    with pytest.raises(ValueError, match="time_limit"):
        ExpectimaxSolver(time_limit_ms=0)
    with pytest.raises(ValueError, match="sum to 1"):
        ExpectimaxSolver(spawn_values={2: 0.8, 4: 0.1})
