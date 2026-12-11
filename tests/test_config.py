from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from agent2048.config import AppConfig, GameConfig, SolverConfig, VisionConfig, load_config


def test_load_default_config() -> None:
    config = load_config("config/default.yaml")
    assert config.game.board_size == 4
    assert config.game.spawn_values == {2: 0.9, 4: 0.1}
    assert config.model_extra is not None


@pytest.mark.parametrize("size", [3, 5])
def test_invalid_board_size(size: int) -> None:
    with pytest.raises(ValidationError):
        GameConfig(board_size=size)


@pytest.mark.parametrize("spawn", [{}, {8: 1.0}, {2: 0.8, 4: 0.1}, {2: -0.1, 4: 1.1}])
def test_invalid_spawn_configuration(spawn: dict[int, float]) -> None:
    with pytest.raises(ValidationError):
        GameConfig(spawn_values=spawn)


def test_missing_malformed_and_non_mapping_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Could not read"):
        load_config(tmp_path / "missing.yaml")
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("game: [", encoding="utf-8")
    with pytest.raises(yaml.YAMLError):
        load_config(malformed)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(scalar)


def test_missing_game_config_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig.model_validate({})


@pytest.mark.parametrize(
    "settings", [{"max_depth": 0}, {"time_limit_ms": 0}, {"algorithm": "random"}]
)
def test_invalid_solver_settings(settings: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SolverConfig.model_validate(settings)


def test_vision_config_is_loaded_and_validated() -> None:
    config = load_config("config/default.yaml")
    assert config.vision.board_bounds == (0.439, 0.119, 0.804, 0.768)
    with pytest.raises(ValidationError):
        VisionConfig.model_validate({"minimum_ocr_confidence": 1.5})
