"""Base FrameSource protocol and LoadedFrame container."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ava_core.contracts.models import Frame


@dataclass(frozen=True)
class LoadedFrame:
    """In-memory RGB image paired with its frozen Frame metadata contract."""

    frame: Frame
    image: np.ndarray  # shape (H, W, 3), dtype uint8, RGB


@runtime_checkable
class FrameSource(Protocol):
    """Unified source interface across offline PNG sequences, videos, and live capture."""

    @property
    def recording_id(self) -> str:
        """Stable recording identifier."""

    @property
    def duration_ms(self) -> int:
        """Total duration in ms (0 if unknown/live)."""

    def frames(self) -> Iterator[LoadedFrame]:
        """Yield frames in deterministic sequence order."""
