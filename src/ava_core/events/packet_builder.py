"""EvidencePacket builder from triggered visual events."""

from __future__ import annotations

from typing import Any

from ava_core import SCHEMA_VERSION
from ava_core.contracts.models import Event, EvidencePacket, Frame


class EvidencePacketBuilder:
    """Constructs standardized EvidencePacket contracts from visual events."""

    def __init__(self, task_context: dict[str, Any] | None = None) -> None:
        self._counter = 0
        self._task_context = dict(task_context or {})

    def reset(self) -> None:
        self._counter = 0

    def build(
        self,
        event: Event,
        frame: Frame,
        global_context_ref: str | None = None,
        roi_refs: list[str] | None = None,
        extra_context: dict[str, Any] | None = None,
        unknowns: list[str] | None = None,
    ) -> EvidencePacket:
        self._counter += 1
        packet_id = f"{frame.recording_id}:pkt{self._counter:06d}"
        return EvidencePacket(
            packet_id=packet_id,
            recording_id=frame.recording_id,
            event_ids=[event.event_id],
            frame_refs=[frame.image_ref],
            global_context_ref=global_context_ref if global_context_ref is not None else frame.image_ref,
            roi_refs=list(roi_refs or []),
            task_context={
                **self._task_context,
                **(extra_context or {}),
                "domain": frame.domain,
                "event_type": event.event_type,
                "source_frame_index": frame.source_frame_index,
                "trigger_policy_id": event.trigger_policy_id,
            },
            unknowns=list(unknowns or []),
            created_at_relative_ms=frame.timestamp_relative_ms,
            schema_version=SCHEMA_VERSION,
        )
