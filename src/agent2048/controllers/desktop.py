"""Desktop keyboard and mouse-swipe controllers using an optional PyAutoGUI backend."""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable
from typing import Protocol, cast

import cv2
import numpy as np

from agent2048.config import VisionConfig
from agent2048.controllers.adb import SwipeController
from agent2048.controllers.base import ControllerError, SwipeGesture
from agent2048.core.moves import Direction
from agent2048.vision import ColorImage

KEYS: dict[Direction, str] = {
    Direction.UP: "up",
    Direction.DOWN: "down",
    Direction.LEFT: "left",
    Direction.RIGHT: "right",
}


class KeyboardBackend(Protocol):
    def capture_screenshot(self) -> ColorImage: ...

    def press_key(self, key: str) -> None: ...


class _PyAutoGUIBackend:
    def __init__(self) -> None:
        try:
            self._pyautogui = importlib.import_module("pyautogui")
        except ImportError as exc:
            raise ControllerError(
                "PyAutoGUI is optional. Install this project with `uv sync --extra desktop`."
            ) from exc
        self._screenshot_size: tuple[int, int] | None = None

    def capture_screenshot(self) -> ColorImage:
        try:
            screenshot = self._pyautogui.screenshot()
            rgb = np.asarray(screenshot.convert("RGB"), dtype=np.uint8)
            image = cast(ColorImage, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            self._screenshot_size = (image.shape[1], image.shape[0])
            return image
        except Exception as exc:
            raise ControllerError(f"Could not capture the desktop screenshot: {exc}") from exc

    def press_key(self, key: str) -> None:
        try:
            key_down = getattr(self._pyautogui, "keyDown", None)
            key_up = getattr(self._pyautogui, "keyUp", None)
            if callable(key_down) and callable(key_up):
                key_down(key)
                try:
                    # Cloud game streams can drop very short key taps.
                    time.sleep(0.15)
                finally:
                    key_up(key)
            else:
                self._pyautogui.press(key)
        except Exception as exc:
            raise ControllerError(f"Could not send desktop key {key!r}: {exc}") from exc

    def click_at(self, x: int, y: int) -> None:
        try:
            if self._screenshot_size is None:
                raise ControllerError("Capture a screenshot before focusing the game window.")
            screenshot_width, screenshot_height = self._screenshot_size
            screen_width, screen_height = self._pyautogui.size()
            screen_x = round(x * screen_width / screenshot_width)
            screen_y = round(y * screen_height / screenshot_height)
            self._pyautogui.click(screen_x, screen_y)
        except Exception as exc:
            raise ControllerError(f"Could not focus the game window: {exc}") from exc

    def swipe(self, gesture: SwipeGesture) -> None:
        try:
            if self._screenshot_size is None:
                raise ControllerError("Capture a screenshot before sending the first swipe.")
            screenshot_width, screenshot_height = self._screenshot_size
            screen_width, screen_height = self._pyautogui.size()
            scale_x = screen_width / screenshot_width
            scale_y = screen_height / screenshot_height
            start_x = round(gesture.start_x * scale_x)
            start_y = round(gesture.start_y * scale_y)
            end_x = round(gesture.end_x * scale_x)
            end_y = round(gesture.end_y * scale_y)
            self._pyautogui.moveTo(start_x, start_y)
            self._pyautogui.mouseDown(button="left")
            try:
                self._pyautogui.moveTo(
                    end_x,
                    end_y,
                    duration=gesture.duration_ms / 1000,
                )
            finally:
                self._pyautogui.mouseUp(button="left")
        except Exception as exc:
            raise ControllerError(f"Could not send desktop swipe: {exc}") from exc


class DesktopKeyboardController:
    """Capture the desktop and send arrow keys to the focused game window."""

    def __init__(
        self,
        backend: KeyboardBackend | None = None,
        settle_time_s: float = 0.12,
        sleeper: Callable[[float], None] = time.sleep,
        focus_point: tuple[float, float] | None = None,
    ) -> None:
        if settle_time_s < 0:
            raise ValueError("settle_time_s cannot be negative.")
        self.backend = backend or _PyAutoGUIBackend()
        self.settle_time_s = settle_time_s
        self._sleep = sleeper
        if focus_point is not None and not all(0 <= value <= 1 for value in focus_point):
            raise ValueError("focus_point coordinates must be normalized between 0 and 1.")
        self.focus_point = focus_point
        self._screenshot_size: tuple[int, int] | None = None

    def capture_screenshot(self) -> ColorImage:
        image = self.backend.capture_screenshot()
        self._screenshot_size = (image.shape[1], image.shape[0])
        return image

    def send_move(self, direction: Direction) -> None:
        if self.focus_point is not None:
            if self._screenshot_size is None:
                raise ControllerError("Capture a screenshot before focusing the game window.")
            click_at = getattr(self.backend, "click_at", None)
            if click_at is None:
                raise ControllerError("Keyboard backend cannot click to focus the game window.")
            width, height = self._screenshot_size
            click_at(
                round(self.focus_point[0] * width),
                round(self.focus_point[1] * height),
            )
            if self.settle_time_s:
                self._sleep(self.settle_time_s)
        self.backend.press_key(KEYS[direction])
        if self.settle_time_s:
            self._sleep(self.settle_time_s)


class DesktopSwipeController(SwipeController):
    """Capture the desktop and send mouse drags into a browser-based phone stream."""

    def __init__(
        self,
        vision_config: VisionConfig | None = None,
        duration_ms: int = 220,
        swipe_fraction: float = 0.5,
        settle_time_s: float = 0.3,
        sleeper: Callable[[float], None] = time.sleep,
        backend: _PyAutoGUIBackend | None = None,
    ) -> None:
        super().__init__(
            transport=backend or _PyAutoGUIBackend(),
            vision_config=vision_config,
            duration_ms=duration_ms,
            swipe_fraction=swipe_fraction,
            settle_time_s=settle_time_s,
            sleeper=sleeper,
        )
