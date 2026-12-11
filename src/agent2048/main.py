"""Interactive terminal demonstration for the 2048 engine."""

from __future__ import annotations

import random

from agent2048.config import load_config
from agent2048.core.game_state import GameState
from agent2048.core.moves import Direction
from agent2048.core.rules import apply_move, is_game_over, new_game
from agent2048.solver import ExpectimaxSolver

KEYS = {
    "w": Direction.UP,
    "up": Direction.UP,
    "a": Direction.LEFT,
    "left": Direction.LEFT,
    "s": Direction.DOWN,
    "down": Direction.DOWN,
    "d": Direction.RIGHT,
    "right": Direction.RIGHT,
}


def print_state(state: GameState) -> None:
    print(f"Score: {state.score} | Highest tile: {state.highest_tile}")
    for row in state.board.cells:
        print(" ".join(f"{value:5}" if value else "    ." for value in row))


def main() -> None:
    rng = random.Random()
    config = load_config()
    spawn_values = config.game.spawn_values
    solver = ExpectimaxSolver(
        max_depth=config.solver.max_depth,
        time_limit_ms=config.solver.time_limit_ms,
        use_transposition=config.solver.use_transposition,
        spawn_values=spawn_values,
    )
    state = new_game(rng, spawn_values)
    print("2048 — enter W/A/S/D, AI, R to restart, or Q to quit.")
    while True:
        print_state(state)
        if is_game_over(state.board):
            print("Game Over!")
        command = input("> ").strip().lower()
        if command in ("q", "quit", "exit"):
            return
        if command in ("r", "restart"):
            state = new_game(rng, spawn_values)
            continue
        direction: Direction | None
        if command in ("i", "ai"):
            decision = solver.choose_move(state.board)
            if decision.direction is None:
                print("No legal moves remain.")
                continue
            print(f"AI chooses {decision.direction.value.upper()}.")
            if decision.timed_out:
                print("Search time limit reached; using the best move found.")
            direction = decision.direction
        else:
            direction = KEYS.get(command)
        if direction is None:
            print("Use W/A/S/D, AI, R, or Q.")
            continue
        state, result = apply_move(state, direction, rng, spawn_values)
        if not result.changed:
            print("That move does not change the board.")


if __name__ == "__main__":
    main()
