"""Run the agent against a desktop game, Redfinger window, or ADB-connected device."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from agent2048.agent import AgentRunner, AgentStep, ObservationTimeout
from agent2048.config import VisionConfig, load_config
from agent2048.controllers import (
    ADBSwipeTransport,
    DesktopKeyboardController,
    DesktopSwipeController,
    SwipeController,
)
from agent2048.controllers.base import PlatformController
from agent2048.core.moves import Direction
from agent2048.solver import ExpectimaxSolver
from agent2048.vision import BoardRecognitionError, ScreenshotBoardRecognizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("desktop", "redfinger", "adb"), required=True)
    parser.add_argument(
        "--serial", help="ADB serial or remote endpoint, required for --platform adb"
    )
    parser.add_argument("--max-moves", type=int, default=100)
    parser.add_argument(
        "--warmup-moves",
        type=int,
        default=0,
        metavar="COUNT",
        help="play this many DOWN/LEFT moves without reading the board, then recognize it",
    )
    parser.add_argument(
        "--start-delay",
        type=float,
        default=0,
        metavar="SECONDS",
        help="wait before capturing the board and sending input (to focus the game window)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="recognize and print the current board without sending a move",
    )
    parser.add_argument(
        "--screenshot-out",
        type=Path,
        help="save the captured screenshot to this path (preview mode only)",
    )
    parser.add_argument(
        "--diagnostic-screenshot",
        type=Path,
        help="save a screenshot here if the agent cannot observe a changed board",
    )
    parser.add_argument(
        "--board-bounds",
        nargs=4,
        type=float,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="override normalized board bounds for this run",
    )
    arguments = parser.parse_args()
    if arguments.start_delay < 0:
        parser.error("--start-delay must not be negative")
    if arguments.warmup_moves < 0:
        parser.error("--warmup-moves must not be negative")
    if arguments.platform == "adb" and not arguments.serial:
        parser.error("--serial is required when --platform adb")

    if arguments.screenshot_out and not arguments.preview:
        parser.error("--screenshot-out can only be used with --preview")

    config = load_config()
    if arguments.board_bounds:
        try:
            config = config.model_copy(
                update={
                    "vision": VisionConfig.model_validate(
                        {
                            **config.vision.model_dump(),
                            "board_bounds": tuple(arguments.board_bounds),
                        }
                    )
                }
            )
        except ValueError as exc:
            parser.error(f"invalid --board-bounds: {exc}")
    controller: PlatformController
    if arguments.platform == "desktop":
        left, top, right, bottom = config.vision.board_bounds
        controller = DesktopKeyboardController(
            settle_time_s=0.7,
            focus_point=((left + right) / 2, (top + bottom) / 2),
        )
    elif arguments.platform == "redfinger":
        controller = DesktopSwipeController(vision_config=config.vision)
    else:
        controller = SwipeController(
            ADBSwipeTransport(serial=arguments.serial),
            vision_config=config.vision,
        )
    recognizer = ScreenshotBoardRecognizer(config.vision)
    if arguments.preview:
        try:
            screenshot = controller.capture_screenshot()
            if arguments.screenshot_out:
                if not cv2.imwrite(str(arguments.screenshot_out), screenshot):
                    parser.error(f"could not save screenshot to {arguments.screenshot_out}")
                print(f"Screenshot saved: {arguments.screenshot_out}")
            board = recognizer.read_board(screenshot)
        except BoardRecognitionError as exc:
            parser.exit(1, f"Board recognition failed: {exc}\n")
        except Exception as exc:
            parser.exit(1, f"Could not capture or process screenshot: {exc}\n")
        print("Recognized board:")
        for row in board.cells:
            print(" ".join(f"{value:6}" if value else "     ." for value in row))
        print(f"Highest tile: {board.maximum_tile}")
        print("Preview only; no move was sent.")
        return

    if arguments.start_delay:
        print(
            f"Starting in {arguments.start_delay:g} seconds; focus the game window now.",
            flush=True,
        )
        time.sleep(arguments.start_delay)
    warmup_directions = ("down", "left")
    if arguments.warmup_moves:
        # Controllers need a capture to establish screen dimensions before input.
        # This capture is only for input-coordinate scaling; it does not run OCR.
        controller.capture_screenshot()
    for index in range(arguments.warmup_moves):
        direction = Direction(warmup_directions[index % len(warmup_directions)])
        print(f"Warm-up {index + 1}/{arguments.warmup_moves}: {direction.value.upper()}")
        controller.send_move(direction)
    if arguments.warmup_moves:
        print("Warm-up complete; recognizing the board before solver play.")
    solver = ExpectimaxSolver(
        max_depth=config.solver.max_depth,
        time_limit_ms=config.solver.time_limit_ms,
        use_transposition=config.solver.use_transposition,
        spawn_values=config.game.spawn_values,
    )

    def display_step(step: AgentStep) -> None:
        print(
            f"Move {step.move_number}: {step.direction.value.upper()} "
            f"(+{step.score_gained}, max tile {step.board_after.maximum_tile})"
        )

    def display_retry(direction: Direction) -> None:
        print(
            f"Board unchanged; retrying {direction.value.upper()} once.",
            flush=True,
        )

    try:
        spawn_values = tuple(config.game.spawn_values)
        likely_spawn_value = max(
            config.game.spawn_values,
            key=config.game.spawn_values.__getitem__,
        )
        report = AgentRunner(
            controller,
            recognizer,
            solver,
            observation_timeout_s=20.0,
            poll_interval_s=0.5,
            spawn_values=spawn_values,
            likely_spawn_value=likely_spawn_value,
        ).run(
            max_moves=arguments.max_moves,
            on_step=display_step,
            on_retry=display_retry,
        )
    except KeyboardInterrupt:
        print("Stopped by keyboard interrupt.")
        return
    except BoardRecognitionError as exc:
        diagnostic = ""
        if arguments.diagnostic_screenshot:
            try:
                screenshot = controller.capture_screenshot()
                if cv2.imwrite(str(arguments.diagnostic_screenshot), screenshot):
                    diagnostic = f"\nDiagnostic screenshot saved: {arguments.diagnostic_screenshot}"
            except Exception as capture_error:
                diagnostic = f"\nCould not save diagnostic screenshot: {capture_error}"
        raise SystemExit(
            f"Board recognition failed: {exc}\n"
            "Run with --preview to check recognition and the board bounds."
            f"{diagnostic}"
        ) from exc
    except ObservationTimeout as exc:
        diagnostic = ""
        if arguments.diagnostic_screenshot:
            try:
                screenshot = controller.capture_screenshot()
                if cv2.imwrite(str(arguments.diagnostic_screenshot), screenshot):
                    diagnostic = f"\nDiagnostic screenshot saved: {arguments.diagnostic_screenshot}"
            except Exception as capture_error:
                diagnostic = f"\nCould not save diagnostic screenshot: {capture_error}"
        raise SystemExit(
            f"{exc}\n"
            "The input may not have reached the game, or the game window may not have focus. "
            f"Check the screen before retrying.{diagnostic}"
        ) from exc
    print(f"Stopped: {report.stop_reason.value}; moves={len(report.steps)}")
    for row in report.final_board.cells:
        print(" ".join(f"{value:6}" if value else "     ." for value in row))


if __name__ == "__main__":
    main()
