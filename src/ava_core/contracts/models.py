"""Frozen Phase-1 Pydantic v2 data contracts for AVA Core (v0.2-frozen)."""

from __future__ import annotations

from math import hypot
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ava_core import SCHEMA_VERSION

DomainType = Literal["game_screen", "real_video", "other"]
SpatialMatchMode = Literal["none", "iou", "center_distance"]
AnnotationCoverageMode = Literal["sparse", "exhaustive"]
MergeGapScope = Literal["annotation_protocol_only", "merge_detections"]


class StrictModel(BaseModel):
    """Base contract enforcing strict schema boundaries."""

    model_config = ConfigDict(extra="forbid")


class NormalizedBox(StrictModel):
    """Normalized bounding box [x1, y1, x2, y2] in [0.0, 1.0]."""

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)
    region_id: str | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> NormalizedBox:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("NormalizedBox requires x2 > x1 and y2 > y1")
        return self

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def iou(self, other: NormalizedBox) -> float:
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0.0 else 0.0

    def center_distance(self, other: NormalizedBox) -> float:
        cx1, cy1 = self.center
        cx2, cy2 = other.center
        return hypot(cx1 - cx2, cy1 - cy2)


# ---------------------------------------------------------------------------
# 1. Frame & Recording Manifest (Revisions 1 & 3)
# ---------------------------------------------------------------------------


class Frame(StrictModel):
    """Unified frame metadata contract across live capture and offline replay."""

    frame_id: str
    recording_id: str
    source_id: str
    domain: DomainType = "other"
    source_frame_index: int = Field(ge=0)
    timestamp_relative_ms: int = Field(ge=0)
    timestamp_monotonic_ms: int | None = Field(default=None, ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    pixel_format: str = "RGB"
    image_ref: str
    image_sha256: str
    source_metadata: dict[str, Any] = Field(default_factory=dict)


class ManifestFrameEntry(StrictModel):
    """Single frame entry inside a normalized lossless recording manifest."""

    source_frame_index: int = Field(ge=0)
    timestamp_relative_ms: int = Field(ge=0)
    file_name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    image_sha256: str
    pixel_format: str = "RGB"
    timestamp_monotonic_ms: int | None = Field(default=None, ge=0)


class RecordingManifest(StrictModel):
    """Normalized frame-sequence manifest for deterministic golden regression."""

    recording_id: str
    domain: DomainType
    source_id: str = "normalized_sequence"
    source_video_sha256: str | None = None
    decoder_name_version: str = "synthetic_png_v1"
    sampling_rule: str = "fixed_frame_sequence"
    color_conversion: str = "RGB"
    duration_ms: int = Field(ge=0)
    schema_version: str = SCHEMA_VERSION
    frames: list[ManifestFrameEntry] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_order(self) -> RecordingManifest:
        prev_idx = -1
        prev_ts = -1
        for entry in self.frames:
            if entry.source_frame_index <= prev_idx:
                raise ValueError("Manifest frames must have strictly increasing source_frame_index")
            if entry.timestamp_relative_ms < prev_ts:
                raise ValueError("Manifest frames must have non-decreasing timestamp_relative_ms")
            prev_idx = entry.source_frame_index
            prev_ts = entry.timestamp_relative_ms
        if self.duration_ms < self.frames[-1].timestamp_relative_ms:
            raise ValueError(
                f"Manifest duration_ms ({self.duration_ms}) must be >= "
                f"last frame timestamp_relative_ms ({self.frames[-1].timestamp_relative_ms})"
            )
        return self


# ---------------------------------------------------------------------------
# 2. Event
# ---------------------------------------------------------------------------


class Event(StrictModel):
    """Visual change or lifecycle event emitted by local perception."""

    event_id: str
    recording_id: str
    seq: int = Field(ge=0)
    event_type: str
    source_frame_index: int = Field(ge=0)
    timestamp_relative_ms: int = Field(ge=0)
    frame_id: str
    region_ids: list[str] = Field(default_factory=list)
    region: NormalizedBox | None = None
    change_score: float = Field(ge=0.0)
    trigger_policy_id: str
    trigger_reason: str
    attribution_candidates: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 3. AttentionDecision
# ---------------------------------------------------------------------------


class AttentionDecision(StrictModel):
    """Attention, sampling rate, resolution, and privacy constraint decision."""

    decision_id: str
    recording_id: str
    policy_id: str
    regions: list[NormalizedBox] = Field(default_factory=list)
    sampling_interval_ms: int = Field(gt=0)
    target_resolution: tuple[int, int] | None = None
    reason: str
    hard_constraints_applied: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 4. EvidencePacket
# ---------------------------------------------------------------------------


class EvidencePacket(StrictModel):
    """Structured visual evidence packet passed to downstream models or manual review."""

    packet_id: str
    recording_id: str
    event_ids: list[str] = Field(min_length=1)
    frame_refs: list[str] = Field(min_length=1)
    global_context_ref: str
    roi_refs: list[str] = Field(default_factory=list)
    task_context: dict[str, Any] = Field(default_factory=dict)
    unknowns: list[str] = Field(default_factory=list)
    created_at_relative_ms: int = Field(ge=0)
    schema_version: str = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# 5. ProviderRequest / ProviderResponse
# ---------------------------------------------------------------------------


class UsageMetadata(StrictModel):
    """Optional usage and resource metadata reported by a provider."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: float | None = Field(default=None, ge=0.0)
    vram_peak_mb: float | None = Field(default=None, ge=0.0)
    notes: str | None = None


class NormalizedError(StrictModel):
    """Provider-agnostic normalized error structure."""

    code: Literal[
        "timeout",
        "rate_limited",
        "quota_exceeded",
        "auth_error",
        "network_error",
        "invalid_request",
        "cassette_miss",
        "sanitization_error",
        "provider_error",
    ]
    message: str
    retryable: bool = False


class ProviderRequest(StrictModel):
    """Unified request sent to any ProviderAdapter."""

    request_id: str
    provider_id: str
    model_id: str
    schema_version: str = SCHEMA_VERSION
    prompt_text: str
    prompt_hash: str
    input_refs: list[str] = Field(default_factory=list)
    packet_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderResponse(StrictModel):
    """Unified response returned by any ProviderAdapter."""

    provider_id: str
    model_id: str
    request_id: str
    schema_version: str = SCHEMA_VERSION
    prompt_hash: str
    input_refs: list[str] = Field(default_factory=list)
    output_text: str = ""
    output_structured: dict[str, Any] | None = None
    usage_metadata: UsageMetadata | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    error: NormalizedError | None = None
    is_recorded_replay: bool = False


# ---------------------------------------------------------------------------
# 6. TraceRecord (Revision 1)
# ---------------------------------------------------------------------------


class TraceRecord(StrictModel):
    """Structured audit trace record separating functional hashes from performance metrics."""

    run_id: str
    recording_id: str
    seq: int = Field(ge=0)
    source_frame_index: int | None = Field(default=None, ge=0)
    timestamp_relative_ms: int = Field(ge=0)
    timebase: str = "relative_ms"
    clock_origin: str
    component: str
    input_hash: str
    output_hash: str
    decision: str
    latency_ms: float | None = Field(default=None, ge=0.0)
    resource_metrics: dict[str, Any] = Field(default_factory=dict)
    code_version: str
    config_hash: str
    schema_version: str = SCHEMA_VERSION


# ---------------------------------------------------------------------------
# 7. Annotation & DatasetAnnotationBundle + Evaluation Contracts (Revision 2)
# ---------------------------------------------------------------------------


class SpatialMatchRule(StrictModel):
    """Explicit spatial match rule frozen into evaluation config hash."""

    mode: SpatialMatchMode = "none"
    threshold: float = Field(default=0.1, ge=0.0, le=2.0)


class Annotation(StrictModel):
    """Single sparse ground-truth annotation entry."""

    annotation_id: str
    recording_id: str
    domain: DomainType
    annotator_source: str = "manual_v1"
    frame_start: int = Field(ge=0)
    frame_end: int = Field(ge=0)
    timestamp_start_ms: int = Field(ge=0)
    timestamp_end_ms: int = Field(ge=0)
    event_type: str
    region: NormalizedBox | None = None
    expected_detection: bool
    importance: Literal["low", "medium", "high", "critical"] = "medium"
    ground_truth_summary: str = ""
    ambiguity_note: str = ""

    @model_validator(mode="after")
    def _validate_ranges(self) -> Annotation:
        if self.frame_end < self.frame_start:
            raise ValueError("frame_end must be >= frame_start")
        if self.timestamp_end_ms < self.timestamp_start_ms:
            raise ValueError("timestamp_end_ms must be >= timestamp_start_ms")
        return self


class DatasetAnnotationBundle(StrictModel):
    """Versioned dataset annotation file with frozen matching parameters."""

    dataset_id: str
    dataset_version: str
    annotation_schema_version: str = SCHEMA_VERSION
    recording_id: str
    domain: DomainType
    annotation_coverage: AnnotationCoverageMode = "sparse"
    temporal_tolerance_ms: int = Field(default=500, ge=0)
    spatial_match_rule: SpatialMatchRule = Field(default_factory=SpatialMatchRule)
    merge_gap_ms: int = Field(default=300, ge=0)
    merge_gap_scope: MergeGapScope = "annotation_protocol_only"
    annotations: list[Annotation] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_bundle_integrity(self) -> DatasetAnnotationBundle:
        seen_ids: set[str] = set()
        for ann in self.annotations:
            if ann.annotation_id in seen_ids:
                raise ValueError(f"Duplicate annotation_id in bundle: {ann.annotation_id!r}")
            seen_ids.add(ann.annotation_id)
            if ann.recording_id != self.recording_id:
                raise ValueError(
                    f"Annotation {ann.annotation_id!r} recording_id ({ann.recording_id!r}) "
                    f"does not match bundle recording_id ({self.recording_id!r})"
                )
        return self


class EvalMatchPair(StrictModel):
    """One-to-one matched ground-truth and detected event pair."""

    annotation_id: str
    event_id: str
    source_frame_index: int
    gt_start_ms: int
    detected_ms: int
    detection_latency_ms: int
    time_distance_ms: int
    spatial_score: float | None = None


class MissedEventDetail(StrictModel):
    """False Negative (missed ground-truth event) audit record."""

    recording_id: str
    annotation_id: str
    event_type: str
    frame_start: int
    frame_end: int
    timestamp_start_ms: int
    timestamp_end_ms: int
    ground_truth_summary: str = ""


class FalsePositiveDetail(StrictModel):
    """False Positive (scored unmatched detected event) audit record."""

    recording_id: str
    event_id: str
    seq: int
    source_frame_index: int
    timestamp_relative_ms: int
    change_score: float
    trigger_reason: str
    fp_category: Literal[
        "negative_window_false_alarm",
        "duplicate_trigger_on_positive",
        "unmatched_in_exhaustive_clip",
    ] = "unmatched_in_exhaustive_clip"
    related_annotation_id: str | None = None


class UnscoredDetectionDetail(StrictModel):
    """Detection falling inside an unlabeled region under sparse annotation coverage."""

    recording_id: str
    event_id: str
    seq: int
    source_frame_index: int
    timestamp_relative_ms: int
    change_score: float
    trigger_reason: str


class FunctionalMetrics(StrictModel):
    """Strictly deterministic functional evaluation metrics (excluding wall-clock speed)."""

    recording_id: str
    dataset_id: str
    dataset_version: str
    annotation_coverage: AnnotationCoverageMode
    policy_id: str
    config_hash: str
    total_frames: int = Field(ge=0)
    triggered_events: int = Field(ge=0)
    evaluated_events: int = Field(ge=0)
    trigger_compression_ratio: float = Field(ge=0.0)
    positive_gt_count: int = Field(ge=0)
    negative_window_count: int = Field(ge=0)
    tp: int = Field(ge=0)
    fn: int = Field(ge=0)
    fp: int = Field(ge=0)
    unscored_count: int = Field(default=0, ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    fp_per_minute: float = Field(ge=0.0)
    duration_ms: int = Field(gt=0)
    scored_duration_ms: int = Field(gt=0)
    detection_latency_mean_ms: float | None = None
    detection_latency_median_ms: float | None = None
    detection_latency_p95_ms: float | None = None
    matched_pairs: list[EvalMatchPair] = Field(default_factory=list)
    false_negatives: list[MissedEventDetail] = Field(default_factory=list)
    false_positives: list[FalsePositiveDetail] = Field(default_factory=list)
    unscored_detections: list[UnscoredDetectionDetail] = Field(default_factory=list)
    sample_size_note: str = ""


class PerformanceReport(StrictModel):
    """Non-deterministic wall-clock & system measurement section (separate from functional checks)."""

    wall_time_ms: float = Field(ge=0.0)
    avg_frame_processing_ms: float = Field(ge=0.0)
    platform_info: dict[str, str] = Field(default_factory=dict)
    measurement_method: str = "time.perf_counter_monotonic"


class EvalReport(StrictModel):
    """Complete evaluation report separating deterministic functional output from performance."""

    functional: FunctionalMetrics
    performance: PerformanceReport
    schema_version: str = SCHEMA_VERSION


PHASE1_CONTRACT_MODELS: dict[str, type[BaseModel]] = {
    "Frame": Frame,
    "RecordingManifest": RecordingManifest,
    "Event": Event,
    "AttentionDecision": AttentionDecision,
    "EvidencePacket": EvidencePacket,
    "ProviderRequest": ProviderRequest,
    "ProviderResponse": ProviderResponse,
    "TraceRecord": TraceRecord,
    "Annotation": Annotation,
    "DatasetAnnotationBundle": DatasetAnnotationBundle,
    "EvalReport": EvalReport,
}


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """Return JSON Schemas for all frozen Phase-1 contracts."""
    return {name: model.model_json_schema() for name, model in PHASE1_CONTRACT_MODELS.items()}
