"""Deterministic synchronous EventBus with stable monotonic sequence ordering."""

from __future__ import annotations

from collections.abc import Callable

from ava_core.contracts.models import Event

EventHandler = Callable[[Event], None]


class EventBus:
    """In-process deterministic event bus for Phase-1 replay and testing."""

    def __init__(self) -> None:
        self._seq: int = 0
        self._events: list[Event] = []
        self._event_ids: set[str] = set()
        self._handlers: list[EventHandler] = []

    def next_seq(self) -> int:
        val = self._seq
        self._seq += 1
        return val

    def subscribe(self, handler: EventHandler) -> None:
        self._handlers.append(handler)

    def publish(self, event: Event) -> Event:
        if event.event_id in self._event_ids:
            raise ValueError(f"Duplicate event_id published to EventBus: {event.event_id!r}")
        self._event_ids.add(event.event_id)
        self._events.append(event)
        for handler in self._handlers:
            handler(event)
        return event

    @property
    def events(self) -> list[Event]:
        """Return events sorted deterministically by (timestamp_relative_ms, seq)."""
        return sorted(self._events, key=lambda e: (e.timestamp_relative_ms, e.seq))

    def reset(self) -> None:
        self._seq = 0
        self._events.clear()
        self._event_ids.clear()
