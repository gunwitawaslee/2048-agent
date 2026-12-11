"""Configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class GameConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    board_size: int = Field(default=4, ge=4, le=4)
    spawn_values: dict[int, float] = Field(default_factory=lambda: {2: 0.9, 4: 0.1})

    @model_validator(mode="after")
    def validate_spawn_values(self) -> GameConfig:
        values = self.spawn_values
        if not values or any(key not in (2, 4) for key in values):
            raise ValueError("game.spawn_values may contain only tile values 2 and 4.")
        if any(value < 0 for value in values.values()) or abs(sum(values.values()) - 1) > 1e-9:
            raise ValueError("game.spawn_values probabilities must be nonnegative and sum to 1.")
        return self


class SolverConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    algorithm: Literal["expectimax"] = "expectimax"
    max_depth: int = Field(default=4, ge=1)
    time_limit_ms: int = Field(default=1000, gt=0)
    use_transposition: bool = True


class VisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Normalized left, top, right, bottom coordinates of the 4x4 cell grid.
    board_bounds: tuple[float, float, float, float] = (0.439, 0.119, 0.804, 0.768)
    ocr_value_corrections: dict[str, int] = Field(
        default_factory=lambda: {"1": 4, "5": 2, "3": 8, "6": 8}
    )
    empty_cell_brightness_threshold: int = Field(default=180, ge=0, le=255)
    minimum_ocr_confidence: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> VisionConfig:
        left, top, right, bottom = self.board_bounds
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError(
                "vision.board_bounds must be normalized left, top, right, bottom coordinates."
            )
        for observed, corrected in self.ocr_value_corrections.items():
            if not observed.isdigit():
                raise ValueError("vision.ocr_value_corrections keys must contain digits only.")
            if corrected < 2 or corrected & (corrected - 1):
                raise ValueError(
                    "vision.ocr_value_corrections values must be powers of two of at least 2."
                )
        return self


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    game: GameConfig
    solver: SolverConfig = Field(default_factory=SolverConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)


def load_config(path: str | Path = "config/default.yaml") -> AppConfig:
    """Load YAML configuration and report malformed input clearly."""
    try:
        raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Could not read configuration file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Configuration file must contain a YAML mapping.")
    return AppConfig.model_validate(raw)
