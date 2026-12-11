"""Shared contracts for controllers that capture screenshots and send moves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from agent2048.core.moves import Direction
from agent2048.vision import ColorImage


class ControllerError(RuntimeError):
    """Raised when a platform controller cannot capture or send an input."""


@dataclass(frozen=True, slots=True)
class SwipeGesture:
    start_x: int
    start_y: int
    end_x: int
    end_y: int
    duration_ms: int


class PlatformController(Protocol):
    """Minimum platform surface required by the agent runner."""

    def capture_screenshot(self) -> ColorImage: ...

    def send_move(self, direction: Direction) -> None: ...


class SwipeTransport(Protocol):
    """Transport implemented by ADB or a Redfinger cloud SDK adapter."""

    def capture_screenshot(self) -> ColorImage: ...

    def swipe(self, gesture: SwipeGesture) -> None: ...
