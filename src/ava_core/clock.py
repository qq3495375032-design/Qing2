"""Injectable clocks for deterministic headless replay and testing."""

from __future__ import annotations

import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """Abstract clock interface injected into AVA Core components."""

    @property
    def origin(self) -> str:
        """Identifier describing the clock origin (e.g. 'fake_clock', 'system_monotonic')."""

    def now_ms(self) -> int:
        """Return current timestamp in integer milliseconds."""


@runtime_checkable
class SyncableClock(Clock, Protocol):
    """Optional replay-clock protocol allowing ReplayRunner to sync frame time."""

    def sync_ms(self, timestamp_ms: int) -> int:
        """Synchronize clock time to a replay frame's relative timestamp in ms."""


class SystemClock:
    """Real monotonic system clock for live or wall-clock measurement."""

    origin: str = "system_monotonic"

    def now_ms(self) -> int:
        return int(time.monotonic() * 1000)


class FakeClock:
    """Deterministic controllable clock implementing SyncableClock for headless tests."""

    origin: str = "fake_clock"

    def __init__(self, initial_ms: int = 0) -> None:
        if initial_ms < 0:
            raise ValueError("initial_ms must be non-negative")
        self._now_ms = int(initial_ms)

    def now_ms(self) -> int:
        return self._now_ms

    def advance(self, delta_ms: int) -> int:
        if delta_ms < 0:
            raise ValueError("delta_ms must be non-negative")
        self._now_ms += int(delta_ms)
        return self._now_ms

    def set(self, timestamp_ms: int) -> int:
        if timestamp_ms < 0:
            raise ValueError("timestamp_ms must be non-negative")
        self._now_ms = int(timestamp_ms)
        return self._now_ms

    def sync_ms(self, timestamp_ms: int) -> int:
        return self.set(timestamp_ms)
