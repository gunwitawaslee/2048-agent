"""Small manual movement simulator for the deterministic engine."""

import random

from agent2048.core.moves import Direction
from agent2048.core.rules import apply_move, new_game


def main() -> None:
    rng = random.Random(42)
    state = new_game(rng)
    for direction in (Direction.LEFT, Direction.UP, Direction.RIGHT, Direction.DOWN):
        state, _ = apply_move(state, direction, rng)
        print(state.board.to_lists(), state.score)


if __name__ == "__main__":
    main()
