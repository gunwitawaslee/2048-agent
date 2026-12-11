"""Recognize the 4x4 board in a Ragnarok Origin Classic screenshot."""

from __future__ import annotations

import argparse
from pathlib import Path

from agent2048.config import load_config
from agent2048.vision import ScreenshotBoardRecognizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screenshot", type=Path, help="Path to the game screenshot")
    arguments = parser.parse_args()

    recognizer = ScreenshotBoardRecognizer(load_config().vision)
    board = recognizer.read_board(arguments.screenshot)
    print("Recognized board:")
    for row in board.cells:
        print(" ".join(f"{value:6}" if value else "     ." for value in row))
    print(f"Highest tile: {board.maximum_tile}")


if __name__ == "__main__":
    main()
