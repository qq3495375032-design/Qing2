"""Unified ProviderAdapter protocol (cloud APIs OFF by default in Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ava_core.contracts.models import ProviderRequest, ProviderResponse


@dataclass(frozen=True)
class ProviderCapabilities:
    """Explicit capability manifest declared by each ProviderAdapter."""

    image_input: bool = True
    structured_output: bool = True
    streaming: bool = False
    realtime_av: bool = False
    requires_network: bool = False
    is_offline_replay: bool = False


@runtime_checkable
class ProviderAdapter(Protocol):
    """Unified interface for Mock, Recorded, Local VLM, and future cloud adapters."""

    @property
    def provider_id(self) -> str:
        """Stable provider identifier."""

    @property
    def model_id(self) -> str:
        """Model identifier."""

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Declared capability manifest."""

    def health_check(self) -> bool:
        """Verify adapter readiness without triggering paid requests."""

    def invoke(self, request: ProviderRequest) -> ProviderResponse:
        """Execute a single normalized request."""
