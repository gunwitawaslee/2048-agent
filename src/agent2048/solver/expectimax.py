"""Expectimax search with explicit chance nodes for random tile spawns."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

from agent2048.core.board import Board
from agent2048.core.moves import Direction, move_board
from agent2048.core.rules import is_game_over

DEFAULT_SPAWN_VALUES = {2: 0.9, 4: 0.1}
_DIRECTIONS = (Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT)
WeightPattern = tuple[tuple[int, ...], ...]

_SNAKE_BASE: WeightPattern = (
    (16, 15, 14, 13),
    (9, 10, 11, 12),
    (8, 7, 6, 5),
    (1, 2, 3, 4),
)


def _rotate_weights(
    weights: WeightPattern,
) -> WeightPattern:
    return tuple(tuple(weights[3 - column][row] for column in range(4)) for row in range(4))


def _build_snake_patterns() -> tuple[WeightPattern, ...]:
    patterns: set[WeightPattern] = set()
    for initial in (_SNAKE_BASE, tuple(row[::-1] for row in _SNAKE_BASE)):
        rotated: WeightPattern = initial
        for _ in range(4):
            patterns.add(rotated)
            rotated = _rotate_weights(rotated)
    return tuple(patterns)


_SNAKE_PATTERNS = _build_snake_patterns()


@dataclass(frozen=True, slots=True)
class SolverResult:
    """Best legal action found and search diagnostics."""

    direction: Direction | None
    expected_value: float
    nodes_evaluated: int
    timed_out: bool


class _SearchTimeout(Exception):
    """Internal signal used to stop a search at its time budget."""


class ExpectimaxSolver:
    """Choose a move by maximizing expected heuristic value over random spawns."""

    def __init__(
        self,
        max_depth: int = 4,
        time_limit_ms: int = 1000,
        use_transposition: bool = True,
        spawn_values: Mapping[int, float] | None = None,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1.")
        if time_limit_ms < 1:
            raise ValueError("time_limit_ms must be positive.")
        probabilities = dict(DEFAULT_SPAWN_VALUES if spawn_values is None else spawn_values)
        if not probabilities or any(value not in (2, 4) for value in probabilities):
            raise ValueError("Spawn values must define tile 2 and/or tile 4.")
        if any(probability < 0 for probability in probabilities.values()):
            raise ValueError("Spawn probabilities cannot be negative.")
        if not math.isclose(sum(probabilities.values()), 1.0):
            raise ValueError("Spawn probabilities must sum to 1.")
        self.max_depth = max_depth
        self.time_limit_ms = time_limit_ms
        self.use_transposition = use_transposition
        self.spawn_values = probabilities
        self._cache: dict[tuple[str, tuple[tuple[int, ...], ...], int], float] = {}
        self._deadline = 0.0
        self._nodes_evaluated = 0

    def choose_move(self, board: Board) -> SolverResult:
        """Return the best available direction without mutating ``board``."""
        legal = []
        for direction in _DIRECTIONS:
            result = move_board(board, direction)
            if result.changed:
                legal.append((direction, result.board))
        if not legal:
            return SolverResult(None, evaluate_board(board), 0, False)

        self._cache.clear()
        self._nodes_evaluated = 0
        self._deadline = time.perf_counter() + self.time_limit_ms / 1000
        best_direction, best_board = legal[0]
        best_value = evaluate_board(best_board)
        timed_out = False
        try:
            for direction, moved_board in legal:
                value = self._chance_value(moved_board, self.max_depth - 1)
                if value > best_value or direction is best_direction:
                    best_direction = direction
                    best_value = value
        except _SearchTimeout:
            timed_out = True
        return SolverResult(best_direction, best_value, self._nodes_evaluated, timed_out)

    def _check_deadline(self) -> None:
        if time.perf_counter() >= self._deadline:
            raise _SearchTimeout

    def _cached(self, node: str, board: Board, depth: int) -> float | None:
        if not self.use_transposition:
            return None
        return self._cache.get((node, board.cells, depth))

    def _remember(self, node: str, board: Board, depth: int, value: float) -> float:
        if self.use_transposition:
            self._cache[(node, board.cells, depth)] = value
        return value

    def _player_value(self, board: Board, depth: int) -> float:
        self._check_deadline()
        self._nodes_evaluated += 1
        if depth <= 0 or is_game_over(board):
            return evaluate_board(board)
        cached = self._cached("player", board, depth)
        if cached is not None:
            return cached
        values = [
            self._chance_value(result.board, depth - 1)
            for direction in _DIRECTIONS
            if (result := move_board(board, direction)).changed
        ]
        return self._remember(
            "player", board, depth, max(values) if values else evaluate_board(board)
        )

    def _chance_value(self, board: Board, depth: int) -> float:
        self._check_deadline()
        self._nodes_evaluated += 1
        if is_game_over(board):
            return evaluate_board(board)
        cached = self._cached("chance", board, depth)
        if cached is not None:
            return cached
        empty_cells = board.empty_cells
        if not empty_cells:
            return self._remember("chance", board, depth, self._player_value(board, depth))
        total = 0.0
        cells_probability = 1.0 / len(empty_cells)
        for row, column in empty_cells:
            for tile, probability in self.spawn_values.items():
                if probability == 0:
                    continue
                cells = board.to_lists()
                cells[row][column] = tile
                total += cells_probability * probability * self._player_value(Board(cells), depth)
        return self._remember("chance", board, depth, total)


def evaluate_board(board: Board) -> float:
    """Score a board using space, smoothness, monotonicity, and corner placement."""
    log_rows = [[math.log2(value) if value else 0.0 for value in row] for row in board.cells]
    empty_count = len(board.empty_cells)
    sum_log = sum(sum(row) for row in log_rows)
    smoothness = 0.0
    monotonicity = 0.0
    for row in log_rows:
        smoothness -= sum(
            abs(left - right) for left, right in zip(row, row[1:], strict=False) if left and right
        )
        monotonicity += max(
            -sum(max(0.0, row[index] - row[index + 1]) for index in range(3)),
            -sum(max(0.0, row[index + 1] - row[index]) for index in range(3)),
        )
    for column in range(4):
        values = [log_rows[row][column] for row in range(4)]
        smoothness -= sum(
            abs(upper - lower)
            for upper, lower in zip(values, values[1:], strict=False)
            if upper and lower
        )
        monotonicity += max(
            -sum(max(0.0, values[index] - values[index + 1]) for index in range(3)),
            -sum(max(0.0, values[index + 1] - values[index]) for index in range(3)),
        )
    maximum = board.maximum_tile
    corners = (board.cells[0][0], board.cells[0][3], board.cells[3][0], board.cells[3][3])
    corner_bonus = math.log2(maximum) if maximum and maximum in corners else 0.0
    snake_score = max(
        sum(log_rows[row][column] * pattern[row][column] for row in range(4) for column in range(4))
        for pattern in _SNAKE_PATTERNS
    )
    return (
        empty_count * 270.0
        + monotonicity * 40.0
        + smoothness * 11.0
        + sum_log * 1.0
        + corner_bonus * 100.0
        + snake_score * 10.0
    )
