"""Deterministic zero-network MockProvider for unit and replay testing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ava_core import SCHEMA_VERSION
from ava_core.clock import Clock, FakeClock
from ava_core.contracts.models import (
    NormalizedError,
    ProviderRequest,
    ProviderResponse,
    UsageMetadata,
)
from ava_core.providers.base import ProviderCapabilities

ResponseFactory = Callable[[ProviderRequest], tuple[str, dict[str, Any]]]


class MockProvider:
    """Deterministic offline mock provider supporting fault injection and FakeClock latency."""

    def __init__(
        self,
        model_id: str = "mock-vision-v1",
        simulated_latency_ms: int = 10,
        clock: Clock | None = None,
        response_factory: ResponseFactory | None = None,
        simulate_error: NormalizedError | None = None,
    ) -> None:
        self._provider_id = "mock"
        self._model_id = model_id
        self.simulated_latency_ms = int(simulated_latency_ms)
        self.clock = clock
        self.response_factory = response_factory
        self.simulate_error = simulate_error
        self.calls: list[ProviderRequest] = []

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            image_input=True,
            structured_output=True,
            streaming=False,
            realtime_av=False,
            requires_network=False,
            is_offline_replay=True,
        )

    def health_check(self) -> bool:
        return self.simulate_error is None

    def invoke(self, request: ProviderRequest) -> ProviderResponse:
        self.calls.append(request)
        if isinstance(self.clock, FakeClock) and self.simulated_latency_ms > 0:
            self.clock.advance(self.simulated_latency_ms)

        if self.simulate_error is not None:
            return ProviderResponse(
                provider_id=self.provider_id,
                model_id=self.model_id,
                request_id=request.request_id,
                schema_version=SCHEMA_VERSION,
                prompt_hash=request.prompt_hash,
                input_refs=list(request.input_refs),
                output_text="",
                output_structured=None,
                usage_metadata=UsageMetadata(input_tokens=0, output_tokens=0, estimated_cost_usd=0.0),
                latency_ms=float(self.simulated_latency_ms),
                error=self.simulate_error,
                is_recorded_replay=False,
            )

        if self.response_factory is not None:
            text, structured = self.response_factory(request)
        else:
            text = f"[mock] analyzed packet={request.packet_id or request.request_id}"
            structured = {
                "summary": text,
                "packet_id": request.packet_id,
                "input_count": len(request.input_refs),
                "source_type": "model_inferred",
            }

        return ProviderResponse(
            provider_id=self.provider_id,
            model_id=self.model_id,
            request_id=request.request_id,
            schema_version=SCHEMA_VERSION,
            prompt_hash=request.prompt_hash,
            input_refs=list(request.input_refs),
            output_text=text,
            output_structured=structured,
            usage_metadata=UsageMetadata(
                input_tokens=max(1, len(request.prompt_text) // 4),
                output_tokens=max(1, len(text) // 4),
                estimated_cost_usd=0.0,
                notes="mock_provider_zero_cost",
            ),
            latency_ms=float(self.simulated_latency_ms),
            error=None,
            is_recorded_replay=False,
        )
