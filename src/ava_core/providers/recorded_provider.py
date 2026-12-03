"""Sanitized RecordedProvider (Cassette replay) for zero-network Codex regression."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ava_core import SCHEMA_VERSION
from ava_core.contracts.models import (
    NormalizedError,
    ProviderRequest,
    ProviderResponse,
    StrictModel,
)
from ava_core.providers.base import ProviderCapabilities

_FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{20,}")),
    ("openai_api_key", re.compile(r"sk-[0-9A-Za-z\-_]{20,}")),
    ("bearer_token", re.compile(r"Bearer\s+[0-9A-Za-z\-_\.]{16,}", re.IGNORECASE)),
    ("cookie_header", re.compile(r"(?:^|\s)Cookie\s*:", re.IGNORECASE)),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+", re.IGNORECASE)),
    ("unix_home_path", re.compile(r"/home/[^/\s]+/")),
]


class CassetteEntry(StrictModel):
    """Single sanitized recorded provider interaction."""

    match_request_id: str | None = None
    match_prompt_hash: str | None = None
    match_input_refs: list[str] | None = None
    response: ProviderResponse


class CassetteBundle(StrictModel):
    """Versioned collection of sanitized recorded responses."""

    cassette_id: str
    schema_version: str = SCHEMA_VERSION
    provider_id: str
    model_id: str
    recorded_note: str = "historical_recorded_replay_not_ground_truth"
    entries: list[CassetteEntry]


def assert_sanitized_text(raw_text: str) -> None:
    """Fail fast if a cassette appears to contain credentials or private user paths."""
    for label, pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(raw_text):
            raise ValueError(f"Cassette failed sanitization check: matched forbidden pattern '{label}'")


class RecordedProvider:
    """Offline replay provider backed by a versioned sanitized JSON cassette."""

    def __init__(self, cassette_path: str | Path, enforce_sanitization: bool = True) -> None:
        self.cassette_path = Path(cassette_path).resolve()
        raw_text = self.cassette_path.read_text(encoding="utf-8")
        if enforce_sanitization:
            assert_sanitized_text(raw_text)
        self.bundle = CassetteBundle.model_validate(json.loads(raw_text))

    @property
    def provider_id(self) -> str:
        return self.bundle.provider_id

    @property
    def model_id(self) -> str:
        return self.bundle.model_id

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
        return len(self.bundle.entries) > 0

    def invoke(self, request: ProviderRequest) -> ProviderResponse:
        for entry in self.bundle.entries:
            id_match = entry.match_request_id is not None and entry.match_request_id == request.request_id
            hash_match = (
                entry.match_prompt_hash is not None
                and entry.match_prompt_hash == request.prompt_hash
                and (entry.match_input_refs is None or entry.match_input_refs == request.input_refs)
            )
            if id_match or hash_match:
                data: dict[str, Any] = entry.response.model_dump()
                data["request_id"] = request.request_id
                data["is_recorded_replay"] = True
                return ProviderResponse.model_validate(data)

        return ProviderResponse(
            provider_id=self.provider_id,
            model_id=self.model_id,
            request_id=request.request_id,
            schema_version=SCHEMA_VERSION,
            prompt_hash=request.prompt_hash,
            input_refs=list(request.input_refs),
            output_text="",
            output_structured=None,
            error=NormalizedError(
                code="cassette_miss",
                message=f"No cassette entry matched request_id={request.request_id} prompt_hash={request.prompt_hash}",
                retryable=False,
            ),
            is_recorded_replay=True,
        )
