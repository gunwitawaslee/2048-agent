from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from agent2048.controllers import (
    ADBSwipeTransport,
    ControllerError,
    DesktopKeyboardController,
    DesktopSwipeController,
    SwipeController,
    SwipeGesture,
)
from agent2048.core.moves import Direction
from agent2048.vision import ColorImage

SAMPLE_IMAGE = Path(__file__).parents[1] / "fixtures" / "rooc_board_sample.png"


class FakeKeyboard:
    def __init__(self) -> None:
        self.image = np.zeros((12, 16, 3), dtype=np.uint8)
        self.keys: list[str] = []

    def capture_screenshot(self) -> ColorImage:
        return self.image

    def press_key(self, key: str) -> None:
        self.keys.append(key)


class FakeSwipeTransport:
    def __init__(self, image: ColorImage) -> None:
        self.image = image
        self.gestures: list[SwipeGesture] = []

    def capture_screenshot(self) -> ColorImage:
        return self.image

    def swipe(self, gesture: SwipeGesture) -> None:
        self.gestures.append(gesture)


def test_desktop_controller_maps_directions_and_waits() -> None:
    backend = FakeKeyboard()
    waits: list[float] = []
    controller = DesktopKeyboardController(backend, sleeper=waits.append)
    assert controller.capture_screenshot() is backend.image
    for direction in Direction:
        controller.send_move(direction)
    assert backend.keys == ["up", "down", "left", "right"]
    assert waits == [0.12] * 4


def test_desktop_controller_rejects_negative_settle_time() -> None:
    with pytest.raises(ValueError, match="settle_time_s"):
        DesktopKeyboardController(FakeKeyboard(), settle_time_s=-0.1)


def test_pyautogui_backend_captures_rgb_as_bgr_and_sends_keys(monkeypatch) -> None:
    import agent2048.controllers.desktop as desktop

    class FakePyAutoGUI:
        def __init__(self) -> None:
            self.keys: list[str] = []

        def screenshot(self) -> Image.Image:
            return Image.new("RGB", (2, 1), (10, 20, 30))

        def press(self, key: str) -> None:
            self.keys.append(key)

    fake = FakePyAutoGUI()
    monkeypatch.setattr(desktop.importlib, "import_module", lambda _name: fake)
    controller = DesktopKeyboardController(settle_time_s=0)
    screenshot = controller.capture_screenshot()
    controller.send_move(Direction.RIGHT)
    assert screenshot.shape == (1, 2, 3)
    assert screenshot[0, 0].tolist() == [30, 20, 10]
    assert fake.keys == ["right"]


def test_pyautogui_backend_scales_swipes_to_input_coordinates(monkeypatch) -> None:
    import agent2048.controllers.desktop as desktop

    class FakePyAutoGUI:
        def __init__(self) -> None:
            self.events: list[tuple[object, ...]] = []

        def screenshot(self) -> Image.Image:
            return Image.new("RGB", (2, 1), (0, 0, 0))

        def size(self) -> tuple[int, int]:
            return (4, 2)

        def moveTo(self, x: int, y: int, duration: float = 0) -> None:
            self.events.append(("move", x, y, duration))

        def mouseDown(self, button: str) -> None:
            self.events.append(("down", button))

        def mouseUp(self, button: str) -> None:
            self.events.append(("up", button))

    fake = FakePyAutoGUI()
    monkeypatch.setattr(desktop.importlib, "import_module", lambda _name: fake)
    backend = desktop._PyAutoGUIBackend()
    backend.capture_screenshot()
    backend.swipe(SwipeGesture(1, 0, 2, 1, 200))
    assert fake.events == [
        ("move", 2, 0, 0),
        ("down", "left"),
        ("move", 4, 2, 0.2),
        ("up", "left"),
    ]


def test_pyautogui_backend_wraps_permission_errors(monkeypatch) -> None:
    import agent2048.controllers.desktop as desktop

    class FailingPyAutoGUI:
        def screenshot(self) -> None:
            raise OSError("screen permission denied")

        def press(self, _key: str) -> None:
            raise OSError("input permission denied")

    monkeypatch.setattr(desktop.importlib, "import_module", lambda _name: FailingPyAutoGUI())
    controller = DesktopKeyboardController(settle_time_s=0)
    with pytest.raises(ControllerError, match="screen permission"):
        controller.capture_screenshot()
    with pytest.raises(ControllerError, match="input permission"):
        controller.send_move(Direction.LEFT)


def test_desktop_backend_explains_optional_install(monkeypatch) -> None:
    import agent2048.controllers.desktop as desktop

    def missing_backend(_name: str) -> object:
        raise ModuleNotFoundError("pyautogui")

    monkeypatch.setattr(desktop.importlib, "import_module", missing_backend)
    with pytest.raises(ControllerError, match="uv sync --extra desktop"):
        DesktopKeyboardController()


def test_desktop_swipe_controller_drags_over_the_game_board() -> None:
    class FakeMouse(FakeKeyboard):
        def __init__(self) -> None:
            super().__init__()
            self.image = np.zeros((1041, 1920, 3), dtype=np.uint8)
            self.events: list[tuple[object, ...]] = []

        def moveTo(self, x: int, y: int, duration: float = 0) -> None:
            self.events.append(("move", x, y, duration))

        def mouseDown(self, button: str) -> None:
            self.events.append(("down", button))

        def mouseUp(self, button: str) -> None:
            self.events.append(("up", button))

        def swipe(self, gesture: SwipeGesture) -> None:
            self.events.extend(
                [
                    ("move", gesture.start_x, gesture.start_y, 0),
                    ("down", "left"),
                    (
                        "move",
                        gesture.end_x,
                        gesture.end_y,
                        gesture.duration_ms / 1000,
                    ),
                    ("up", "left"),
                ]
            )

    backend = FakeMouse()
    waits: list[float] = []
    controller = DesktopSwipeController(backend=backend, sleeper=waits.append)
    controller.capture_screenshot()
    controller.send_move(Direction.LEFT)
    assert backend.events == [
        ("move", 1368, 461, 0),
        ("down", "left"),
        ("move", 1018, 461, 0.22),
        ("up", "left"),
    ]
    assert waits == [0.3]


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        (Direction.UP, SwipeGesture(1193, 657, 1193, 265, 180)),
        (Direction.DOWN, SwipeGesture(1193, 265, 1193, 657, 180)),
        (Direction.LEFT, SwipeGesture(1396, 461, 990, 461, 180)),
        (Direction.RIGHT, SwipeGesture(990, 461, 1396, 461, 180)),
    ],
)
def test_swipe_controller_maps_directions(direction: Direction, expected: SwipeGesture) -> None:
    image = np.zeros((1041, 1920, 3), dtype=np.uint8)
    transport = FakeSwipeTransport(image)
    waits: list[float] = []
    controller = SwipeController(transport, sleeper=waits.append)
    with pytest.raises(ControllerError, match="before sending"):
        controller.send_move(direction)
    assert controller.capture_screenshot() is image
    controller.send_move(direction)
    assert transport.gestures == [expected]
    assert waits == [0.15]


def test_swipe_controller_validates_arguments_and_screenshot() -> None:
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="duration_ms"):
        SwipeController(FakeSwipeTransport(image), duration_ms=0)
    with pytest.raises(ValueError, match="swipe_fraction"):
        SwipeController(FakeSwipeTransport(image), swipe_fraction=1.0)
    controller = SwipeController(FakeSwipeTransport(np.zeros((10, 10), dtype=np.uint8)))  # type: ignore[arg-type]
    with pytest.raises(ControllerError, match="three-channel"):
        controller.capture_screenshot()


def test_adb_transport_captures_png_and_sends_swipe() -> None:
    image = cv2.imread(str(SAMPLE_IMAGE), cv2.IMREAD_COLOR)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    calls: list[list[str]] = []

    def run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(command)
        stdout = encoded.tobytes() if "screencap" in command else b""
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr=b"")

    transport = ADBSwipeTransport(serial="127.0.0.1:5555", run=run)
    screenshot = transport.capture_screenshot()
    assert screenshot.shape == image.shape
    gesture = SwipeGesture(500, 400, 500, 200, 180)
    transport.swipe(gesture)
    assert calls == [
        ["adb", "-s", "127.0.0.1:5555", "exec-out", "screencap", "-p"],
        [
            "adb",
            "-s",
            "127.0.0.1:5555",
            "shell",
            "input",
            "swipe",
            "500",
            "400",
            "500",
            "200",
            "180",
        ],
    ]


def test_adb_transport_reports_command_errors_and_bad_screenshot() -> None:
    def failed_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 1, stdout=b"", stderr=b"device offline")

    with pytest.raises(ControllerError, match="device offline"):
        ADBSwipeTransport(run=failed_run).capture_screenshot()

    def empty_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(command, 0, stdout=b"not a png", stderr=b"")

    with pytest.raises(ControllerError, match="could not decode"):
        ADBSwipeTransport(run=empty_run).capture_screenshot()


def test_adb_transport_validates_options() -> None:
    runner: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run
    with pytest.raises(ValueError, match="serial"):
        ADBSwipeTransport(serial=" ", run=runner)
    with pytest.raises(ValueError, match="timeout_s"):
        ADBSwipeTransport(timeout_s=0, run=runner)
