"""Manual subscription spot-check export/import helpers (zero API spend workflow)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ava_core import SCHEMA_VERSION
from ava_core.contracts.models import EvidencePacket, ProviderResponse, UsageMetadata
from ava_core.hashing import sha256_bytes
from ava_core.providers.recorded_provider import (
    CassetteBundle,
    CassetteEntry,
    assert_sanitized_text,
)

DEFAULT_MANUAL_PROMPT = (
    "You are reviewing an AVA visual EvidencePacket.\n"
    "Distinguish directly observed facts from inferences, note uncertainties, "
    "and return a JSON object with keys: observed_facts, inferred_state, unknowns, recommended_next_check."
)


def export_evidence_packet_for_review(
    packet: EvidencePacket,
    source_base_dir: Path,
    out_dir: Path,
    prompt_text: str = DEFAULT_MANUAL_PROMPT,
) -> Path:
    """Export a self-contained folder (packet JSON, prompt, images, reply template) for manual review."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_hash = sha256_bytes(prompt_text.encode("utf-8"))

    copied_refs: list[str] = []
    for ref in packet.frame_refs:
        src = source_base_dir / ref
        dst = out_dir / Path(ref).name
        if src.exists():
            shutil.copy2(src, dst)
        copied_refs.append(ref)

    meta = {
        "packet": packet.model_dump(),
        "prompt_text": prompt_text,
        "prompt_hash": prompt_hash,
        "input_refs": copied_refs,
        "schema_version": SCHEMA_VERSION,
    }
    (out_dir / "evidence_export.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "PROMPT.txt").write_text(prompt_text + "\n", encoding="utf-8")

    template = {
        "provider_id": "manual_subscription",
        "model_id": "gemini-pro-web-or-chatgpt-web",
        "output_text": "<paste concise summary here>",
        "output_structured": {
            "observed_facts": [],
            "inferred_state": {},
            "unknowns": [],
            "recommended_next_check": "",
        },
        "notes": "manual subscription spot check",
    }
    (out_dir / "review_template.json").write_text(
        json.dumps(template, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_dir / "evidence_export.json"


def import_manual_review_to_cassette(
    export_json_path: Path,
    review_json_path: Path,
    out_cassette_path: Path,
    cassette_id: str = "manual_spot_check",
) -> Path:
    """Convert a completed manual review JSON into a sanitized RecordedProvider cassette."""
    export_data: dict[str, Any] = json.loads(export_json_path.read_text(encoding="utf-8"))
    review_data: dict[str, Any] = json.loads(review_json_path.read_text(encoding="utf-8"))

    packet = EvidencePacket.model_validate(export_data["packet"])
    provider_id = str(review_data.get("provider_id", "manual_subscription"))
    model_id = str(review_data.get("model_id", "manual_review"))
    prompt_hash = str(export_data["prompt_hash"])
    input_refs = list(export_data.get("input_refs", packet.frame_refs))

    response = ProviderResponse(
        provider_id=provider_id,
        model_id=model_id,
        request_id=f"req:{packet.packet_id}",
        schema_version=SCHEMA_VERSION,
        prompt_hash=prompt_hash,
        input_refs=input_refs,
        output_text=str(review_data.get("output_text", "")),
        output_structured=review_data.get("output_structured"),
        usage_metadata=UsageMetadata(
            estimated_cost_usd=0.0,
            notes=str(review_data.get("notes", "manual_subscription_import")),
        ),
        latency_ms=None,
        error=None,
        is_recorded_replay=True,
    )

    bundle = CassetteBundle(
        cassette_id=cassette_id,
        schema_version=SCHEMA_VERSION,
        provider_id=provider_id,
        model_id=model_id,
        entries=[
            CassetteEntry(
                match_request_id=response.request_id,
                match_prompt_hash=prompt_hash,
                match_input_refs=input_refs,
                response=response,
            )
        ],
    )
    serialized = json.dumps(bundle.model_dump(), indent=2, ensure_ascii=False)
    assert_sanitized_text(serialized)
    out_cassette_path.parent.mkdir(parents=True, exist_ok=True)
    out_cassette_path.write_text(serialized, encoding="utf-8")
    return out_cassette_path
