"""Game-level transitions, random spawning, and terminal-state detection."""

from __future__ import annotations

import random
from collections.abc import Mapping

from agent2048.core.board import Board
from agent2048.core.game_state import GameState
from agent2048.core.moves import Direction, MoveResult, move_board

SpawnRng = random.Random


def is_game_over(board: Board) -> bool:
    if board.has_empty_cells:
        return False
    for row in range(4):
        for column in range(4):
            value = board.cells[row][column]
            if column < 3 and value == board.cells[row][column + 1]:
                return False
            if row < 3 and value == board.cells[row + 1][column]:
                return False
    return True


def spawn_tile(
    board: Board,
    rng: SpawnRng,
    spawn_values: Mapping[int, float] | None = None,
) -> Board:
    """Return a board with one tile spawned, or the same board when full."""
    empty = board.empty_cells
    if not empty:
        return board
    probabilities = dict({2: 0.9, 4: 0.1} if spawn_values is None else spawn_values)
    _validate_spawn_values(probabilities)
    roll = rng.random()
    cumulative = 0.0
    tile = max(probabilities)
    for value, probability in sorted(probabilities.items()):
        cumulative += probability
        if roll < cumulative:
            tile = value
            break
    row, column = empty[rng.randrange(len(empty))]
    cells = board.to_lists()
    cells[row][column] = tile
    return Board(cells)


def _validate_spawn_values(values: Mapping[int, float]) -> None:
    if not values or any(value not in (2, 4) for value in values):
        raise ValueError("Spawn values must define tile 2 and/or tile 4.")
    if any(probability < 0 for probability in values.values()):
        raise ValueError("Spawn probabilities cannot be negative.")
    if abs(sum(values.values()) - 1.0) > 1e-9:
        raise ValueError("Spawn probabilities must sum to 1.")


def apply_move(
    state: GameState,
    direction: Direction,
    rng: SpawnRng,
    spawn_values: Mapping[int, float] | None = None,
) -> tuple[GameState, MoveResult]:
    """Apply movement, then spawn only when that movement changes the board."""
    result = move_board(state.board, direction)
    if not result.changed:
        return state, result
    board = spawn_tile(result.board, rng, spawn_values)
    next_state = GameState(
        board=board,
        score=state.score + result.score_gained,
        move_count=state.move_count + 1,
        is_game_over=is_game_over(board),
    )
    return next_state, result


def new_game(
    rng: SpawnRng,
    spawn_values: Mapping[int, float] | None = None,
) -> GameState:
    board = Board([[0] * 4 for _ in range(4)])
    return GameState(spawn_tile(spawn_tile(board, rng, spawn_values), rng, spawn_values))
