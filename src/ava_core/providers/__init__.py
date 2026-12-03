"""Offline and pluggable provider adapters."""

from ava_core.providers.base import ProviderAdapter, ProviderCapabilities
from ava_core.providers.manual_handoff import (
    DEFAULT_MANUAL_PROMPT,
    export_evidence_packet_for_review,
    import_manual_review_to_cassette,
)
from ava_core.providers.mock_provider import MockProvider
from ava_core.providers.recorded_provider import (
    CassetteBundle,
    CassetteEntry,
    RecordedProvider,
    assert_sanitized_text,
)

__all__ = [
    "CassetteBundle",
    "CassetteEntry",
    "DEFAULT_MANUAL_PROMPT",
    "MockProvider",
    "ProviderAdapter",
    "ProviderCapabilities",
    "RecordedProvider",
    "assert_sanitized_text",
    "export_evidence_packet_for_review",
    "import_manual_review_to_cassette",
]
