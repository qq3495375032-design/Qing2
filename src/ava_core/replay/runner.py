"""Deterministic Record/Replay runner separating functional output from wall-clock metrics."""

from __future__ import annotations

import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ava_core import SCHEMA_VERSION, __version__
from ava_core.clock import Clock, FakeClock, SyncableClock
from ava_core.contracts.models import (
    AttentionDecision,
    Event,
    EvidencePacket,
    PerformanceReport,
    ProviderRequest,
    ProviderResponse,
    TraceRecord,
)
from ava_core.events.bus import EventBus
from ava_core.events.packet_builder import EvidencePacketBuilder
from ava_core.hashing import canonical_json_hash, sha256_bytes
from ava_core.perception.masking import PrivacyMask, crop_normalized_box
from ava_core.perception.triggers import TriggerPolicy
from ava_core.providers.base import ProviderAdapter
from ava_core.providers.manual_handoff import DEFAULT_MANUAL_PROMPT
from ava_core.sources.base import FrameSource, LoadedFrame
from ava_core.trace.logger import TraceLogger


@dataclass(frozen=True)
class ReplayFunctionalOutput:
    """Strictly deterministic functional results of a replay run."""

    recording_id: str
    policy_id: str
    config_hash: str
    seed: int
    total_frames: int
    duration_ms: int
    events: list[Event]
    packets: list[EvidencePacket]
    provider_responses: list[ProviderResponse] = field(default_factory=list)


@dataclass(frozen=True)
class ReplayRunResult:
    """Full replay outcome separating deterministic outputs from performance measurements."""

    run_id: str
    functional: ReplayFunctionalOutput
    performance: PerformanceReport
    trace_count: int


class ReplayRunner:
    """Runs a FrameSource deterministically through masking, triggers, packets, and optional provider."""

    def __init__(
        self,
        policy: TriggerPolicy,
        clock: Clock | None = None,
        privacy_mask: PrivacyMask | None = None,
        provider: ProviderAdapter | None = None,
        prompt_text: str = DEFAULT_MANUAL_PROMPT,
        seed: int = 0,
        sampling_interval_ms: int = 1000,
        save_foveated_crops: bool = False,
        foveated_global_width: int = 320,
    ) -> None:
        self.policy = policy
        self.clock: Clock = clock if clock is not None else FakeClock(0)
        self.privacy_mask = privacy_mask if privacy_mask is not None else PrivacyMask()
        self.provider = provider
        self.prompt_text = prompt_text
        self.prompt_hash = sha256_bytes(prompt_text.encode("utf-8"))
        self.seed = int(seed)
        self.sampling_interval_ms = int(sampling_interval_ms)
        self.save_foveated_crops = bool(save_foveated_crops)
        self.foveated_global_width = int(foveated_global_width)

    def config_payload(self) -> dict[str, Any]:
        return {
            "policy": self.policy.config_dict(),
            "privacy_mask_regions": [r.model_dump() for r in self.privacy_mask.regions],
            "provider_id": self.provider.provider_id if self.provider else None,
            "model_id": self.provider.model_id if self.provider else None,
            "prompt_hash": self.prompt_hash if self.provider else None,
            "seed": self.seed,
            "sampling_interval_ms": self.sampling_interval_ms,
            "save_foveated_crops": self.save_foveated_crops,
            "foveated_global_width": self.foveated_global_width,
            "schema_version": SCHEMA_VERSION,
        }

    def run(
        self,
        source: FrameSource,
        run_id: str = "run_0001",
        trace_logger: TraceLogger | None = None,
        out_dir: str | Path | None = None,
    ) -> ReplayRunResult:
        self.policy.reset()
        bus = EventBus()
        packet_builder = EvidencePacketBuilder(task_context={"policy_id": self.policy.policy_id})
        config_hash = canonical_json_hash(self.config_payload())

        own_logger = False
        if trace_logger is None and out_dir is not None:
            out_path = Path(out_dir)
            trace_logger = TraceLogger(
                jsonl_path=out_path / "trace.jsonl",
                sqlite_path=out_path / "trace.sqlite",
            )
            own_logger = True
        elif trace_logger is None:
            trace_logger = TraceLogger()
            own_logger = True

        packets: list[EvidencePacket] = []
        provider_responses: list[ProviderResponse] = []
        trace_seq = 0
        total_frames = 0
        last_ts_ms = 0

        hard_constraints = ["privacy_mask_applied"] if self.privacy_mask.active else []
        hard_constraints.append("global_context_preserved")

        wall_start = time.perf_counter()
        try:
            for loaded in source.frames():
                frame_start = time.perf_counter()
                total_frames += 1
                frame = loaded.frame
                last_ts_ms = max(last_ts_ms, frame.timestamp_relative_ms)

                if isinstance(self.clock, SyncableClock):
                    self.clock.sync_ms(frame.timestamp_relative_ms)

                masked_image = self.privacy_mask.apply(loaded.image)
                masked_loaded = LoadedFrame(frame=frame, image=masked_image)

                attention = AttentionDecision(
                    decision_id=f"{frame.recording_id}:att{frame.source_frame_index:06d}",
                    recording_id=frame.recording_id,
                    policy_id=self.policy.policy_id,
                    regions=[],
                    sampling_interval_ms=self.sampling_interval_ms,
                    target_resolution=(frame.width, frame.height),
                    reason="phase1_baseline_global_frame",
                    hard_constraints_applied=hard_constraints,
                )

                result = self.policy.evaluate(masked_loaded, attention=attention)
                frame_latency_ms = (time.perf_counter() - frame_start) * 1000.0

                out_hash = canonical_json_hash(
                    {
                        "triggered": result.triggered,
                        "change_score": round(result.change_score, 6),
                        "event_type": result.event_type,
                        "reason": result.reason,
                    }
                )
                trace_logger.log(
                    TraceRecord(
                        run_id=run_id,
                        recording_id=frame.recording_id,
                        seq=trace_seq,
                        source_frame_index=frame.source_frame_index,
                        timestamp_relative_ms=frame.timestamp_relative_ms,
                        timebase="relative_ms",
                        clock_origin=self.clock.origin,
                        component=f"trigger:{self.policy.policy_id}",
                        input_hash=frame.image_sha256,
                        output_hash=out_hash,
                        decision="trigger" if result.triggered else f"skip:{result.reason}",
                        latency_ms=round(frame_latency_ms, 4),
                        resource_metrics={"width": frame.width, "height": frame.height},
                        code_version=__version__,
                        config_hash=config_hash,
                        schema_version=SCHEMA_VERSION,
                    )
                )
                trace_seq += 1

                if result.triggered:
                    ev_seq = bus.next_seq()
                    focus_rois = list(result.regions) if result.regions else ([result.region] if result.region else [])
                    attention = AttentionDecision(
                        decision_id=f"{frame.recording_id}:att{frame.source_frame_index:06d}",
                        recording_id=frame.recording_id,
                        policy_id=self.policy.policy_id,
                        regions=focus_rois,
                        sampling_interval_ms=self.sampling_interval_ms,
                        target_resolution=(frame.width, frame.height),
                        reason=result.reason or "triggered_focus",
                        hard_constraints_applied=hard_constraints,
                    )

                    event = Event(
                        event_id=f"{frame.recording_id}:ev{ev_seq:06d}",
                        recording_id=frame.recording_id,
                        seq=ev_seq,
                        event_type=result.event_type,
                        source_frame_index=frame.source_frame_index,
                        timestamp_relative_ms=frame.timestamp_relative_ms,
                        frame_id=frame.frame_id,
                        region_ids=list(result.region_ids),
                        region=result.region,
                        change_score=round(result.change_score, 6),
                        trigger_policy_id=self.policy.policy_id,
                        trigger_reason=result.reason,
                        attribution_candidates=list(result.attribution_candidates),
                    )
                    bus.publish(event)

                    global_ref = frame.image_ref
                    roi_refs: list[str] = []
                    extra_ctx: dict[str, Any] = {
                        "attention_regions": [b.model_dump() for b in focus_rois],
                        "is_global_shift": result.is_global_shift,
                    }

                    # Compute exact foveated pixel ratio using boolean union mask (prevents ROI overlap double-counting)
                    full_px = frame.width * frame.height
                    thumb_w = min(frame.width, self.foveated_global_width)
                    thumb_h = max(1, int(round(frame.height * (thumb_w / float(frame.width)))))
                    thumb_px = thumb_w * thumb_h

                    if focus_rois and not result.is_global_shift:
                        union_mask = np.zeros((frame.height, frame.width), dtype=bool)
                        raw_roi_px_sum = 0
                        for r_idx, box in enumerate(focus_rois):
                            x1 = max(0, min(frame.width - 1, int(round(box.x1 * frame.width))))
                            y1 = max(0, min(frame.height - 1, int(round(box.y1 * frame.height))))
                            x2 = max(x1 + 1, min(frame.width, int(round(box.x2 * frame.width))))
                            y2 = max(y1 + 1, min(frame.height, int(round(box.y2 * frame.height))))
                            union_mask[y1:y2, x1:x2] = True
                            crop_arr = crop_normalized_box(masked_image, box)
                            raw_roi_px_sum += int(crop_arr.shape[0] * crop_arr.shape[1])
                            if self.save_foveated_crops and out_dir is not None:
                                fov_dir = Path(out_dir) / "foveated"
                                fov_dir.mkdir(parents=True, exist_ok=True)
                                roi_name = f"ev{ev_seq:04d}_f{frame.source_frame_index:04d}_roi{r_idx}.png"
                                Image.fromarray(crop_arr, mode="RGB").save(fov_dir / roi_name, format="PNG")
                                roi_refs.append(f"foveated/{roi_name}")
                        union_roi_px = int(union_mask.sum())
                        extra_ctx["roi_union_pixel_ratio"] = round(union_roi_px / float(full_px), 4)
                        extra_ctx["roi_raw_sum_pixel_ratio"] = round(raw_roi_px_sum / float(full_px), 4)
                        extra_ctx["foveated_pixel_ratio"] = round((thumb_px + union_roi_px) / float(full_px), 4)
                    else:
                        extra_ctx["roi_union_pixel_ratio"] = 1.0
                        extra_ctx["foveated_pixel_ratio"] = 1.0

                    if self.save_foveated_crops and out_dir is not None:
                        fov_dir = Path(out_dir) / "foveated"
                        fov_dir.mkdir(parents=True, exist_ok=True)
                        glob_name = f"ev{ev_seq:04d}_f{frame.source_frame_index:04d}_global_{thumb_w}w.png"
                        Image.fromarray(masked_image, mode="RGB").resize(
                            (thumb_w, thumb_h), Image.Resampling.BILINEAR
                        ).save(fov_dir / glob_name, format="PNG")
                        global_ref = f"foveated/{glob_name}"

                    packet = packet_builder.build(
                        event=event,
                        frame=frame,
                        global_context_ref=global_ref,
                        roi_refs=roi_refs,
                        extra_context=extra_ctx,
                    )
                    packets.append(packet)

                    if self.provider is not None:
                        req = ProviderRequest(
                            request_id=f"req:{packet.packet_id}",
                            provider_id=self.provider.provider_id,
                            model_id=self.provider.model_id,
                            schema_version=SCHEMA_VERSION,
                            prompt_text=self.prompt_text,
                            prompt_hash=self.prompt_hash,
                            input_refs=list(packet.frame_refs),
                            packet_id=packet.packet_id,
                            metadata={"event_id": event.event_id},
                        )
                        prov_start = time.perf_counter()
                        resp = self.provider.invoke(req)
                        prov_latency_ms = (time.perf_counter() - prov_start) * 1000.0
                        provider_responses.append(resp)

                        trace_logger.log(
                            TraceRecord(
                                run_id=run_id,
                                recording_id=frame.recording_id,
                                seq=trace_seq,
                                source_frame_index=frame.source_frame_index,
                                timestamp_relative_ms=frame.timestamp_relative_ms,
                                timebase="relative_ms",
                                clock_origin=self.clock.origin,
                                component=f"provider:{self.provider.provider_id}",
                                input_hash=canonical_json_hash(req.model_dump()),
                                output_hash=canonical_json_hash(
                                    {
                                        "output_text": resp.output_text,
                                        "output_structured": resp.output_structured,
                                        "error": resp.error.model_dump() if resp.error else None,
                                    }
                                ),
                                decision="error" if resp.error else "ok",
                                latency_ms=round(prov_latency_ms, 4),
                                resource_metrics={
                                    "is_recorded_replay": resp.is_recorded_replay,
                                },
                                code_version=__version__,
                                config_hash=config_hash,
                                schema_version=SCHEMA_VERSION,
                            )
                        )
                        trace_seq += 1
        finally:
            trace_count = len(trace_logger.records)
            if own_logger:
                trace_logger.close()

        wall_time_ms = (time.perf_counter() - wall_start) * 1000.0
        duration_ms = max(source.duration_ms, last_ts_ms)
        functional = ReplayFunctionalOutput(
            recording_id=source.recording_id,
            policy_id=self.policy.policy_id,
            config_hash=config_hash,
            seed=self.seed,
            total_frames=total_frames,
            duration_ms=duration_ms,
            events=bus.events,
            packets=packets,
            provider_responses=provider_responses,
        )
        perf = PerformanceReport(
            wall_time_ms=round(wall_time_ms, 4),
            avg_frame_processing_ms=round(wall_time_ms / max(1, total_frames), 4),
            platform_info={
                "os": platform.platform(),
                "python": sys.version.split()[0],
                "ava_version": __version__,
            },
        )

        if out_dir is not None:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / "events.json").write_text(
                "[" + ",\n".join(e.model_dump_json() for e in functional.events) + "]\n",
                encoding="utf-8",
            )
            (out_path / "packets.json").write_text(
                "[" + ",\n".join(p.model_dump_json() for p in functional.packets) + "]\n",
                encoding="utf-8",
            )

        return ReplayRunResult(
            run_id=run_id,
            functional=functional,
            performance=perf,
            trace_count=trace_count,
        )
