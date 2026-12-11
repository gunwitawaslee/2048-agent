# 2048 AI Agent

The project provides a shared 2048 game engine, an Expectimax solver, and a small
terminal interface. Deterministic movement is separate from random tile spawning,
so the solver can evaluate possible spawns without changing the live game.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)

## Setup

```sh
uv sync
```

## Play

```sh
uv run python -m agent2048.main
```

Use W/A/S/D to move manually. Enter `AI` to ask Expectimax for one move, `R` to
restart, or `Q` to quit. Solver depth, time limit, and transposition caching are
configured under `solver` in `config/default.yaml`.

The solver evaluates empty space, smoothness, monotonicity, and the position of the
largest tile. It searches to the configured depth and time budget, and reports when
it returns its best move after reaching that budget.

## Read a game screenshot

```sh
uv run python scripts/recognize_screenshot.py path/to/screenshot.png
```

The recognizer uses the normalized 4x4 grid bounds in `config/default.yaml`, runs
RapidOCR locally on each tile, validates detected powers of two, and distinguishes
blank cells by their background brightness. `vision.ocr_value_corrections` maps
known OCR confusions to tile values (`1` to `4`, `5` to `2`, and `3` or `6` to `8`);
edit the mapping in `config/default.yaml` if a different screen produces other
confusions. Adjust `vision.board_bounds` for a different window layout.

## Platform controllers

Controllers expose `capture_screenshot()` and `send_move(direction)`. The desktop
controller sends arrow keys to the focused game window; install its optional backend
with `uv sync --extra desktop`. It captures a BGR screenshot for the recognizer.

For Redfinger opened in its Mac application or browser, use `DesktopSwipeController`
through `--platform redfinger`. It captures the desktop and sends mouse drags into the
focused Redfinger window; it does not require an ADB serial.

For Android or a Redfinger device exposed through ADB, connect the device first and
pass its ADB serial:

```python
from agent2048.config import load_config
from agent2048.controllers import ADBSwipeTransport, SwipeController

config = load_config()
controller = SwipeController(
    ADBSwipeTransport(serial="127.0.0.1:5555"),
    vision_config=config.vision,
)
frame = controller.capture_screenshot()
# Recognize the board, then pass the selected Direction to send_move().
```

`SwipeController` converts each direction into a swipe centered on the configured
board. `ADBSwipeTransport` uses `adb exec-out screencap` and `adb shell input swipe`.
The keyboard and mouse controllers use PyAutoGUI and require the game window to have
focus. On macOS, grant the terminal Accessibility and Screen Recording permissions if
requested. The ADB controller accepts a local serial or reachable remote endpoint.

## Automatic play loop

Run a bounded agent session after configuring `vision.board_bounds` for the target
screen:

```sh
uv run python scripts/auto_play.py --platform redfinger --preview --screenshot-out /private/tmp/redfinger-screen.png
uv run python scripts/auto_play.py --platform desktop --max-moves 100
uv run python scripts/auto_play.py --platform desktop --warmup-moves 10 --max-moves 100
uv run python scripts/auto_play.py --platform redfinger --max-moves 100
uv run python scripts/auto_play.py --platform adb --serial 127.0.0.1:5555 --max-moves 100
```

Always start with `--preview` on a new screen layout. It recognizes and prints the
board without sending a move. If recognition fails, use the saved full screenshot to
measure normalized grid bounds and retry with `--board-bounds LEFT TOP RIGHT BOTTOM`;
for example, `--board-bounds 0.44 0.12 0.80 0.77`. The bounds describe the outer
edges of the 4x4 grid relative to the complete captured screen.

Each turn captures and recognizes the board, asks Expectimax for a legal move, sends
the input, and confirms that the board changed. The runner stops on game over or the
move limit, and reports an error if the board never changes after an input. Press
Ctrl+C to stop the script. The API also accepts a stop callback and a per-turn event
callback for embedding into another application.

`--warmup-moves N` sends an alternating DOWN/LEFT sequence without reading the board,
then recognizes the current board once before starting the solver. This is a blind
fallback only; it is not the recommended strategy because the game can spawn tiles
randomly and the agent cannot verify whether a move helped. Prefer starting Expectimax
from a recognized board. The default search depth is 5 with a 2-second budget, and its
board heuristic rewards snake-shaped tile ordering.

## Development checks

```sh
uv run pytest
uv run pytest --cov=agent2048 --cov-report=term-missing
uv run ruff check .
uv run ruff format --check .
uv run mypy src/
```

Configuration lives in `config/default.yaml`. Game spawn probabilities and solver
settings are consumed by the CLI; benchmark options are reserved for later work.

## Verification

Verified with Python 3.12.4: `uv sync --locked` completed, all 78 tests passed,
coverage was 94.87%, Ruff lint and formatting checks passed, and Mypy reported no issues.
