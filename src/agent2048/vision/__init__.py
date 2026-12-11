"""Screenshot-to-board recognition for the Ragnarok Origin Classic board."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from agent2048.config import VisionConfig
from agent2048.core.board import BOARD_SIZE, Board

ColorImage = NDArray[np.uint8]
_INTEGER_TEXT = re.compile(r"^\d+$")


@dataclass(frozen=True, slots=True)
class OCRText:
    text: str
    confidence: float


class OCRReader(Protocol):
    """Small OCR interface, injectable to make recognition deterministic in tests."""

    def read(self, image: ColorImage) -> Sequence[OCRText]: ...


class BoardRecognitionError(ValueError):
    """Raised when the image cannot be interpreted as a complete 4x4 board."""


class RapidOCRReader:
    """Lazy adapter for RapidOCR, which runs locally through ONNX Runtime."""

    def __init__(self) -> None:
        self._engine: Callable[[ColorImage], object] | None = None

    def read(self, image: ColorImage) -> Sequence[OCRText]:
        engine = self._engine
        if engine is None:
            rapidocr = importlib.import_module("rapidocr")
            engine = cast(Callable[[ColorImage], object], rapidocr.RapidOCR())
            self._engine = engine
        detections = self._read_once(engine, image)
        if detections:
            return detections
        height, width = image.shape[:2]
        center = image[height // 3 : (2 * height) // 3, width // 3 : (2 * width) // 3]
        center_brightness = float(np.median(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)))
        if center_brightness < 150:
            # Empty cells are dark; enlarging them only creates extra empty OCR passes.
            return ()
        enlarged = cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        detections = self._read_once(engine, cast(ColorImage, enlarged))
        if detections:
            return detections
        # Pale tile backgrounds can have too little contrast for text detection.
        contrasted = cast(ColorImage, cv2.convertScaleAbs(image, alpha=3.0, beta=-600))
        enlarged = cv2.resize(contrasted, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        return self._read_once(engine, cast(ColorImage, enlarged))

    @staticmethod
    def _read_once(engine: Callable[[ColorImage], object], image: ColorImage) -> Sequence[OCRText]:
        result = engine(image)
        texts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        if texts is None or scores is None:
            return ()
        return tuple(
            OCRText(str(text), float(score)) for text, score in zip(texts, scores, strict=True)
        )


class ScreenshotBoardRecognizer:
    """Read tile values from a screenshot using calibrated normalized grid bounds."""

    def __init__(self, config: VisionConfig | None = None, ocr: OCRReader | None = None) -> None:
        self.config = config or VisionConfig()
        self.ocr = ocr or RapidOCRReader()

    def read_board(
        self,
        image: str | Path | ColorImage,
        *,
        expected_board: Board | None = None,
        likely_spawn_value: int = 2,
    ) -> Board:
        """Recognize a board, optionally inferring one unreadable post-move tile."""
        pixels = self._read_image(image)
        image_height, image_width = pixels.shape[:2]
        left, top, right, bottom = self.config.board_bounds
        grid_left = round(left * image_width)
        grid_top = round(top * image_height)
        grid_right = round(right * image_width)
        grid_bottom = round(bottom * image_height)
        if grid_right > image_width or grid_bottom > image_height:
            raise BoardRecognitionError(
                "Configured vision.board_bounds fall outside the screenshot."
            )

        cell_width = (grid_right - grid_left) / BOARD_SIZE
        cell_height = (grid_bottom - grid_top) / BOARD_SIZE
        if not 0.75 <= cell_width / cell_height <= 1.33:
            raise BoardRecognitionError(
                "Configured vision.board_bounds do not describe a roughly square 4x4 grid."
            )
        values: list[list[int | None]] = []
        unknown_cells: list[tuple[int, int]] = []
        for row in range(BOARD_SIZE):
            output_row: list[int | None] = []
            for column in range(BOARD_SIZE):
                x0 = round(grid_left + column * cell_width)
                x1 = round(grid_left + (column + 1) * cell_width)
                y0 = round(grid_top + row * cell_height)
                y1 = round(grid_top + (row + 1) * cell_height)
                inset_x = max(1, round((x1 - x0) * 0.12))
                inset_y = max(1, round((y1 - y0) * 0.12))
                cell = pixels[y0 + inset_y : y1 - inset_y, x0 + inset_x : x1 - inset_x]
                expected_value = expected_board.cells[row][column] if expected_board else 0
                value = self._read_cell(cell, row, column, expected_value)
                if value is None:
                    unknown_cells.append((row, column))
                output_row.append(value)
            values.append(output_row)
        if unknown_cells:
            if expected_board is None or len(unknown_cells) != 1:
                row, column = unknown_cells[0]
                raise BoardRecognitionError(
                    f"Could not recognize tile at row {row + 1}, column {column + 1}."
                )
            row, column = unknown_cells[0]
            values[row][column] = likely_spawn_value
        return Board([[value or 0 for value in row] for row in values])

    @staticmethod
    def _read_image(image: str | Path | ColorImage) -> ColorImage:
        if isinstance(image, (str, Path)):
            pixels = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if pixels is None:
                raise BoardRecognitionError(f"Could not read screenshot image: {image}")
            return cast(ColorImage, pixels)
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise BoardRecognitionError("Screenshot must be a three-channel BGR image.")
        if image.size == 0:
            raise BoardRecognitionError("Screenshot image cannot be empty.")
        return image

    def _read_cell(
        self, cell: ColorImage, row: int, column: int, expected_value: int = 0
    ) -> int | None:
        candidates: list[tuple[int, float]] = []
        for detection in self.ocr.read(cell):
            text = detection.text.strip().replace(" ", "").strip(".,:;")
            if detection.confidence < self.config.minimum_ocr_confidence:
                continue
            corrected_value = self.config.ocr_value_corrections.get(text)
            if corrected_value is not None:
                value = corrected_value
                candidates.append((value, detection.confidence))
            elif _INTEGER_TEXT.fullmatch(text):
                value = int(text)
                if value > 0 and value & (value - 1) == 0:
                    candidates.append((value, detection.confidence))
        if candidates:
            candidates.sort(key=lambda candidate: candidate[1], reverse=True)
            if len(candidates) > 1 and candidates[0][1] == candidates[1][1]:
                raise BoardRecognitionError(
                    f"Ambiguous tile value at row {row + 1}, column {column + 1}."
                )
            return candidates[0][0]
        if self._is_empty_cell(cell):
            return expected_value
        return expected_value or None

    def _is_empty_cell(self, cell: ColorImage) -> bool:
        height, width = cell.shape[:2]
        center = cell[height // 3 : (2 * height) // 3, width // 3 : (2 * width) // 3]
        brightness = float(np.median(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)))
        return brightness < self.config.empty_cell_brightness_threshold


__all__ = [
    "BoardRecognitionError",
    "OCRReader",
    "OCRText",
    "RapidOCRReader",
    "ScreenshotBoardRecognizer",
]
