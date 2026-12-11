from collections import deque
from pathlib import Path

import numpy as np
import pytest

from agent2048.config import VisionConfig
from agent2048.core.board import Board
from agent2048.vision import BoardRecognitionError, OCRText, ScreenshotBoardRecognizer

FIXTURES = Path(__file__).parents[1] / "fixtures"
SAMPLE_IMAGE = FIXTURES / "rooc_board_sample.png"
CURRENT_SCREEN = FIXTURES / "redfinger_current_screen.png"
SAMPLE_BOARD = Board(
    [
        [16384, 256, 128, 8],
        [4096, 1024, 32, 4],
        [512, 256, 8, 2],
        [2, 4, 64, 0],
    ]
)


class QueuedOCR:
    def __init__(self, outputs: list[list[OCRText]]) -> None:
        self.outputs = deque(outputs)

    def read(self, _image: np.ndarray) -> list[OCRText]:
        return self.outputs.popleft()


def test_recognizes_supplied_ragnarok_screenshot() -> None:
    config = VisionConfig(board_bounds=(0.443, 0.134, 0.792, 0.766))
    board = ScreenshotBoardRecognizer(config).read_board(SAMPLE_IMAGE)
    assert board == SAMPLE_BOARD


def test_recognizes_current_redfinger_game_screen() -> None:
    expected = Board(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [4, 4, 0, 0],
            [16, 8, 2, 0],
        ]
    )
    assert ScreenshotBoardRecognizer().read_board(CURRENT_SCREEN) == expected


def test_reads_values_and_empty_cells_with_injected_ocr() -> None:
    outputs = [
        [OCRText(str(value), 0.99)] if value else [] for row in SAMPLE_BOARD.cells for value in row
    ]
    image = np.full((400, 400, 3), 220, dtype=np.uint8)
    config = VisionConfig(board_bounds=(0.0, 0.0, 1.0, 1.0))
    empty_cell = image[300:400, 300:400]
    empty_cell[:] = 90
    board = ScreenshotBoardRecognizer(config, QueuedOCR(outputs)).read_board(image)
    assert board == SAMPLE_BOARD


def test_low_confidence_nonempty_tile_fails_clearly() -> None:
    image = np.full((400, 400, 3), 220, dtype=np.uint8)
    outputs = [[OCRText("2", 0.1)]] + [[] for _ in range(15)]
    with pytest.raises(BoardRecognitionError, match="row 1, column 1"):
        ScreenshotBoardRecognizer(
            VisionConfig(board_bounds=(0.0, 0.0, 1.0, 1.0)), QueuedOCR(outputs)
        ).read_board(image)


def test_invalid_image_inputs_and_missing_file(tmp_path: Path) -> None:
    recognizer = ScreenshotBoardRecognizer(ocr=QueuedOCR([]))
    with pytest.raises(BoardRecognitionError, match="Could not read"):
        recognizer.read_board(tmp_path / "missing.png")
    with pytest.raises(BoardRecognitionError, match="three-channel"):
        recognizer.read_board(np.zeros((8, 8), dtype=np.uint8))
    with pytest.raises(BoardRecognitionError, match="empty"):
        recognizer.read_board(np.zeros((0, 0, 3), dtype=np.uint8))


def test_invalid_bounds_cannot_be_configured() -> None:
    with pytest.raises(ValueError, match="normalized"):
        VisionConfig(board_bounds=(-0.1, 0.1, 0.9, 0.9))
