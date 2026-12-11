from collections import deque

import numpy as np
import pytest

from agent2048.agent import AgentError, AgentRunner, ObservationTimeout, StopReason
from agent2048.core.board import Board
from agent2048.core.moves import Direction
from agent2048.solver import SolverResult
from agent2048.vision import ColorImage


class FakeController:
    def __init__(self, observations: list[Board]) -> None:
        self.observations = deque(observations)
        self.moves: list[Direction] = []

    def capture_screenshot(self) -> ColorImage:
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def send_move(self, direction: Direction) -> None:
        self.moves.append(direction)


class FakeRecognizer:
    def __init__(self, boards: list[Board]) -> None:
        self.boards = deque(boards)

    def read_board(self, _image: ColorImage) -> Board:
        return self.boards.popleft()


class FakeSolver:
    def __init__(self, results: list[SolverResult]) -> None:
        self.results = deque(results)
        self.boards: list[Board] = []

    def choose_move(self, board: Board) -> SolverResult:
        self.boards.append(board)
        return self.results.popleft()


def test_agent_loop_runs_until_move_limit_and_reports_steps() -> None:
    initial = Board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    after_left = Board([[4, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    after_down = Board([[0, 0, 0, 0], [0] * 4, [0] * 4, [4, 2, 0, 0]])
    controller = FakeController([initial, after_left, after_down])
    solver = FakeSolver(
        [
            SolverResult(Direction.LEFT, 10.0, 5, False),
            SolverResult(Direction.DOWN, 8.0, 4, True),
        ]
    )
    emitted = []
    runner = AgentRunner(controller, FakeRecognizer([initial, after_left, after_down]), solver)  # type: ignore[arg-type]
    report = runner.run(max_moves=2, on_step=emitted.append)
    assert report.stop_reason is StopReason.MOVE_LIMIT
    assert report.initial_board == initial
    assert report.final_board == after_down
    assert controller.moves == [Direction.LEFT, Direction.DOWN]
    assert [step.score_gained for step in report.steps] == [4, 0]
    assert emitted == list(report.steps)
    assert report.steps[1].solver_timed_out


def test_agent_stops_before_moving_if_game_is_over() -> None:
    locked = Board([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    controller = FakeController([locked])
    runner = AgentRunner(controller, FakeRecognizer([locked]), FakeSolver([]))  # type: ignore[arg-type]
    report = runner.run()
    assert report.stop_reason is StopReason.GAME_OVER
    assert not controller.moves


def test_agent_honors_stop_callback() -> None:
    board = Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    controller = FakeController([board])
    runner = AgentRunner(controller, FakeRecognizer([board]), FakeSolver([]))  # type: ignore[arg-type]
    report = runner.run(stop_requested=lambda: True)
    assert report.stop_reason is StopReason.REQUESTED
    assert not controller.moves


def test_agent_detects_no_solver_move_on_terminal_state() -> None:
    board = Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    controller = FakeController([board])
    solver = FakeSolver([SolverResult(None, 0.0, 0, False)])
    runner = AgentRunner(controller, FakeRecognizer([board]), solver)  # type: ignore[arg-type]
    assert runner.run().stop_reason is StopReason.GAME_OVER


def test_agent_raises_if_solver_returns_an_illegal_move() -> None:
    board = Board([[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    controller = FakeController([board])
    solver = FakeSolver([SolverResult(Direction.LEFT, 0.0, 1, False)])
    runner = AgentRunner(controller, FakeRecognizer([board]), solver)  # type: ignore[arg-type]
    with pytest.raises(AgentError, match="illegal move"):
        runner.run()
    assert not controller.moves


def test_agent_times_out_if_screenshot_never_changes() -> None:
    board = Board([[2, 2, 0, 0], [0] * 4, [0] * 4, [0] * 4])
    controller = FakeController([board, board])
    solver = FakeSolver([SolverResult(Direction.LEFT, 0.0, 1, False)])
    runner = AgentRunner(
        controller,
        FakeRecognizer([board, board]),  # type: ignore[arg-type]
        solver,
        observation_timeout_s=0,
        clock=lambda: 1.0,
    )
    with pytest.raises(ObservationTimeout, match="did not change"):
        runner.run(max_moves=1)


@pytest.mark.parametrize(
    ("max_moves", "observation_timeout", "poll_interval", "error"),
    [
        (0, 1.0, 0.1, "max_moves"),
        (1, -0.1, 0.1, "observation_timeout"),
        (1, 1.0, 0, "poll_interval"),
    ],
)
def test_agent_validates_limits(
    max_moves: int, observation_timeout: float, poll_interval: float, error: str
) -> None:
    board = Board([[0] * 4 for _ in range(4)])
    with pytest.raises(ValueError, match=error):
        runner = AgentRunner(
            FakeController([board]),
            FakeRecognizer([board]),  # type: ignore[arg-type]
            FakeSolver([]),  # type: ignore[arg-type]
            observation_timeout_s=observation_timeout,
            poll_interval_s=poll_interval,
        )
        runner.run(max_moves=max_moves)
