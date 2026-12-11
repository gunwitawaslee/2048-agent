"""Agent loop connecting platform input, vision recognition, and move search."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from agent2048.controllers.base import PlatformController
from agent2048.core.board import Board
from agent2048.core.moves import Direction, move_board
from agent2048.core.rules import is_game_over
from agent2048.solver import SolverResult
from agent2048.vision import BoardRecognitionError, ScreenshotBoardRecognizer


class AgentError(RuntimeError):
    """Base error raised when the automatic play loop cannot continue safely."""


class ObservationTimeout(AgentError):
    """Raised if the board does not change after a move within the configured wait."""


class MoveSelector(Protocol):
    def choose_move(self, board: Board) -> SolverResult: ...


class StopReason(StrEnum):
    GAME_OVER = "game_over"
    MOVE_LIMIT = "move_limit"
    REQUESTED = "requested"


@dataclass(frozen=True, slots=True)
class AgentStep:
    move_number: int
    direction: Direction
    board_before: Board
    board_after: Board
    score_gained: int
    expected_value: float
    search_nodes: int
    solver_timed_out: bool


@dataclass(frozen=True, slots=True)
class AgentReport:
    initial_board: Board
    final_board: Board
    steps: tuple[AgentStep, ...]
    stop_reason: StopReason


class AgentRunner:
    """Run repeated observe, solve, act, and verify cycles on a platform controller."""

    def __init__(
        self,
        controller: PlatformController,
        recognizer: ScreenshotBoardRecognizer,
        solver: MoveSelector,
        observation_timeout_s: float = 1.5,
        poll_interval_s: float = 0.1,
        sleeper: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        spawn_values: tuple[int, ...] = (2, 4),
        likely_spawn_value: int = 2,
    ) -> None:
        if observation_timeout_s < 0:
            raise ValueError("observation_timeout_s cannot be negative.")
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be positive.")
        self.controller = controller
        self.recognizer = recognizer
        self.solver = solver
        self.observation_timeout_s = observation_timeout_s
        self.poll_interval_s = poll_interval_s
        self._sleep = sleeper
        self._clock = clock
        self.spawn_values = spawn_values
        self.likely_spawn_value = likely_spawn_value

    def run(
        self,
        max_moves: int | None = 100,
        stop_requested: Callable[[], bool] = lambda: False,
        on_step: Callable[[AgentStep], None] | None = None,
        on_retry: Callable[[Direction], None] | None = None,
    ) -> AgentReport:
        """Play until game over, a move limit, or a caller-requested stop."""
        if max_moves is not None and max_moves < 1:
            raise ValueError("max_moves must be positive or None.")
        initial_board = self._observe()
        board = initial_board
        steps: list[AgentStep] = []
        if is_game_over(board):
            return AgentReport(initial_board, board, (), StopReason.GAME_OVER)

        while True:
            if stop_requested():
                return AgentReport(initial_board, board, tuple(steps), StopReason.REQUESTED)
            if max_moves is not None and len(steps) >= max_moves:
                return AgentReport(initial_board, board, tuple(steps), StopReason.MOVE_LIMIT)

            decision: SolverResult = self.solver.choose_move(board)
            if decision.direction is None:
                return AgentReport(initial_board, board, tuple(steps), StopReason.GAME_OVER)
            before = board
            move = move_board(before, decision.direction)
            if not move.changed:
                raise AgentError(
                    f"Solver selected illegal move {decision.direction.value!r} "
                    "on the observed board."
                )
            self.controller.send_move(decision.direction)
            try:
                board = self._observe_changed_board(before, move.board)
            except ObservationTimeout as exc:
                if "did not change" not in str(exc):
                    raise
                if on_retry is not None:
                    on_retry(decision.direction)
                self.controller.send_move(decision.direction)
                board = self._observe_changed_board(before, move.board)
            step = AgentStep(
                move_number=len(steps) + 1,
                direction=decision.direction,
                board_before=before,
                board_after=board,
                score_gained=move.score_gained,
                expected_value=decision.expected_value,
                search_nodes=decision.nodes_evaluated,
                solver_timed_out=decision.timed_out,
            )
            steps.append(step)
            if on_step is not None:
                on_step(step)
            if is_game_over(board):
                return AgentReport(initial_board, board, tuple(steps), StopReason.GAME_OVER)

    def _observe(self, expected_board: Board | None = None) -> Board:
        screenshot = self.controller.capture_screenshot()
        return self.recognizer.read_board(
            screenshot,
            expected_board=expected_board,
            likely_spawn_value=self.likely_spawn_value,
        )

    def _observe_changed_board(self, previous: Board, expected_after_move: Board) -> Board:
        deadline = self._clock() + self.observation_timeout_s
        last_recognition_error: BoardRecognitionError | None = None
        while True:
            try:
                observed = self._observe(expected_after_move)
            except BoardRecognitionError as exc:
                # A screenshot taken during tile animation may be temporarily unreadable.
                last_recognition_error = exc
            else:
                if observed != previous and self._matches_expected_move(
                    observed, expected_after_move
                ):
                    return observed
            remaining = deadline - self._clock()
            if remaining <= 0:
                if last_recognition_error is not None:
                    raise ObservationTimeout(
                        "Could not recognize a stable board after the move: "
                        f"{last_recognition_error}"
                    ) from last_recognition_error
                raise ObservationTimeout(
                    "The board did not change after the controller sent a move."
                )
            self._sleep(min(self.poll_interval_s, remaining))

    def _matches_expected_move(self, observed: Board, expected_after_move: Board) -> bool:
        spawned_values: list[int] = []
        for row in range(4):
            for column in range(4):
                expected = expected_after_move.cells[row][column]
                actual = observed.cells[row][column]
                if expected:
                    if actual != expected:
                        return False
                elif actual:
                    if actual not in self.spawn_values:
                        return False
                    spawned_values.append(actual)
        return len(spawned_values) == 1


__all__ = [
    "AgentError",
    "AgentReport",
    "AgentRunner",
    "AgentStep",
    "MoveSelector",
    "ObservationTimeout",
    "StopReason",
]
