"""Touch-swipe controller and ADB transport for Android or Redfinger devices."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from typing import cast

import cv2
import numpy as np

from agent2048.config import VisionConfig
from agent2048.controllers.base import ControllerError, SwipeGesture, SwipeTransport
from agent2048.core.moves import Direction
from agent2048.vision import ColorImage


class ADBSwipeTransport:
    """Use an installed ADB client to capture and swipe a connected Android device."""

    def __init__(
        self,
        serial: str | None = None,
        adb_path: str = "adb",
        timeout_s: float = 15.0,
        run: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run,
    ) -> None:
        if serial is not None and not serial.strip():
            raise ValueError("serial cannot be empty when provided.")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive.")
        self.serial = serial
        self.adb_path = adb_path
        self.timeout_s = timeout_s
        self._run = run

    def capture_screenshot(self) -> ColorImage:
        result = self._execute(["exec-out", "screencap", "-p"])
        pixels = cv2.imdecode(np.frombuffer(result.stdout, dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None:
            raise ControllerError("ADB returned screenshot data that OpenCV could not decode.")
        return cast(ColorImage, pixels)

    def swipe(self, gesture: SwipeGesture) -> None:
        self._execute(
            [
                "shell",
                "input",
                "swipe",
                str(gesture.start_x),
                str(gesture.start_y),
                str(gesture.end_x),
                str(gesture.end_y),
                str(gesture.duration_ms),
            ]
        )

    def _execute(self, arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
        command = [self.adb_path]
        if self.serial is not None:
            command.extend(("-s", self.serial))
        command.extend(arguments)
        try:
            result = self._run(
                command,
                capture_output=True,
                check=False,
                timeout=self.timeout_s,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ControllerError(f"ADB command failed: {exc}") from exc
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise ControllerError(detail or f"ADB command exited with code {result.returncode}.")
        return result


class SwipeController:
    """Map board directions to centered swipes and delegate them to a transport."""

    def __init__(
        self,
        transport: SwipeTransport,
        vision_config: VisionConfig | None = None,
        duration_ms: int = 180,
        swipe_fraction: float = 0.58,
        settle_time_s: float = 0.15,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if duration_ms < 1:
            raise ValueError("duration_ms must be positive.")
        if not 0 < swipe_fraction < 1:
            raise ValueError("swipe_fraction must be between 0 and 1.")
        if settle_time_s < 0:
            raise ValueError("settle_time_s cannot be negative.")
        self.transport = transport
        self.vision_config = vision_config or VisionConfig()
        self.duration_ms = duration_ms
        self.swipe_fraction = swipe_fraction
        self.settle_time_s = settle_time_s
        self._sleep = sleeper
        self._screen_size: tuple[int, int] | None = None

    def capture_screenshot(self) -> ColorImage:
        image = self.transport.capture_screenshot()
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ControllerError(
                "Swipe transport must return a non-empty three-channel BGR image."
            )
        self._screen_size = (image.shape[1], image.shape[0])
        return image

    def send_move(self, direction: Direction) -> None:
        if self._screen_size is None:
            raise ControllerError("Capture a screenshot before sending the first swipe.")
        width, height = self._screen_size
        left, top, right, bottom = self.vision_config.board_bounds
        x0, x1 = round(left * width), round(right * width)
        y0, y1 = round(top * height), round(bottom * height)
        center_x, center_y = (x0 + x1) // 2, (y0 + y1) // 2
        horizontal = x1 - x0
        vertical = y1 - y0
        if direction in (Direction.LEFT, Direction.RIGHT):
            delta = round(horizontal * self.swipe_fraction / 2)
            start_x, end_x = (center_x + delta, center_x - delta)
            if direction is Direction.RIGHT:
                start_x, end_x = end_x, start_x
            start_y = end_y = center_y
        else:
            delta = round(vertical * self.swipe_fraction / 2)
            start_y, end_y = (center_y + delta, center_y - delta)
            if direction is Direction.DOWN:
                start_y, end_y = end_y, start_y
            start_x = end_x = center_x
        self.transport.swipe(SwipeGesture(start_x, start_y, end_x, end_y, self.duration_ms))
        if self.settle_time_s:
            self._sleep(self.settle_time_s)
