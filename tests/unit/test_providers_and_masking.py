"""Unit tests for PrivacyMask, MockProvider, RecordedProvider, and manual handoff."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ava_core.clock import FakeClock
from ava_core.contracts import EvidencePacket, NormalizedBox, NormalizedError, ProviderRequest
from ava_core.hashing import sha256_bytes
from ava_core.perception import PrivacyMask
from ava_core.providers import (
    MockProvider,
    RecordedProvider,
    assert_sanitized_text,
    export_evidence_packet_for_review,
    import_manual_review_to_cassette,
)


def test_privacy_mask_suppresses_masked_region_changes() -> None:
    mask = PrivacyMask([NormalizedBox(x1=0.0, y1=0.0, x2=0.5, y2=0.5)])
    a = np.full((20, 20, 3), 50, dtype=np.uint8)
    b = a.copy()
    b[0:10, 0:10] = 250  # change strictly inside masked privacy box
    assert np.array_equal(mask.apply(a), mask.apply(b))


def test_mock_provider_advances_fake_clock_and_supports_fault_injection() -> None:
    clock = FakeClock(100)
    mock = MockProvider(simulated_latency_ms=45, clock=clock)
    req = ProviderRequest(
        request_id="req_1",
        provider_id="mock",
        model_id="mock-vision-v1",
        prompt_text="analyze",
        prompt_hash=sha256_bytes(b"analyze"),
        input_refs=["frame_0000.png"],
        packet_id="pkt_1",
    )
    resp = mock.invoke(req)
    assert clock.now_ms() == 145
    assert resp.error is None
    assert resp.output_structured is not None

    failing = MockProvider(
        simulate_error=NormalizedError(code="rate_limited", message="429", retryable=True)
    )
    assert not failing.health_check()
    err_resp = failing.invoke(req)
    assert err_resp.error is not None
    assert err_resp.error.code == "rate_limited"
    assert err_resp.error.retryable is True


def test_recorded_provider_rejects_unsanitized_secrets_and_user_paths() -> None:
    with pytest.raises(ValueError, match="google_api_key"):
        assert_sanitized_text('{"secret": "AIzaSyDummyKeyValue1234567890abcd"}')

    with pytest.raises(ValueError, match="openai_api_key"):
        assert_sanitized_text('{"secret": "sk-proj-1234567890abcdefghijklmnop"}')

    with pytest.raises(ValueError, match="windows_user_path"):
        assert_sanitized_text(r'{"path": "C:\Users\Alice\Desktop\secret.png"}')


def test_manual_export_and_import_cassette_roundtrip(tmp_path: Path) -> None:
    fixture_dir = Path(__file__).resolve().parents[2] / "fixtures" / "game_screen_demo"
    packet = EvidencePacket(
        packet_id="rec_game_screen_demo_001:pkt000001",
        recording_id="rec_game_screen_demo_001",
        event_ids=["rec_game_screen_demo_001:ev000000"],
        frame_refs=["frame_0009.png"],
        global_context_ref="frame_0009.png",
        created_at_relative_ms=2250,
    )
    export_dir = tmp_path / "manual_export"
    export_json = export_evidence_packet_for_review(packet, fixture_dir, export_dir)
    assert (export_dir / "frame_0009.png").exists()
    assert (export_dir / "PROMPT.txt").exists()

    review_path = tmp_path / "review.json"
    review_path.write_text(
        json.dumps(
            {
                "provider_id": "manual_subscription",
                "model_id": "gemini-pro-web",
                "output_text": "Card played and enemy damaged.",
                "output_structured": {"observed_facts": ["card_0_missing"]},
            }
        ),
        encoding="utf-8",
    )
    cassette_path = tmp_path / "cassette.json"
    import_manual_review_to_cassette(export_json, review_path, cassette_path)

    provider = RecordedProvider(cassette_path)
    export_meta = json.loads(export_json.read_text(encoding="utf-8"))
    req = ProviderRequest(
        request_id="req:rec_game_screen_demo_001:pkt000001",
        provider_id=provider.provider_id,
        model_id=provider.model_id,
        prompt_text=export_meta["prompt_text"],
        prompt_hash=export_meta["prompt_hash"],
        input_refs=["frame_0009.png"],
        packet_id=packet.packet_id,
    )
    resp = provider.invoke(req)
    assert resp.error is None
    assert resp.is_recorded_replay is True
    assert resp.output_text == "Card played and enemy damaged."

    # Unmatched request returns normalized cassette_miss error
    miss = provider.invoke(req.model_copy(update={"request_id": "unknown", "prompt_hash": "deadbeef"}))
    assert miss.error is not None
    assert miss.error.code == "cassette_miss"
