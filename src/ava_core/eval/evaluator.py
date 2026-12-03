"""Event-level evaluator and report formatter (v0.2 Revisions 1 & 2)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

from ava_core import SCHEMA_VERSION
from ava_core.contracts.models import (
    DatasetAnnotationBundle,
    EvalReport,
    FunctionalMetrics,
)
from ava_core.eval.matcher import match_events_one_to_one
from ava_core.hashing import canonical_json_hash
from ava_core.replay.runner import ReplayRunResult


def load_annotation_bundle(path: str | Path) -> DatasetAnnotationBundle:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return DatasetAnnotationBundle.model_validate(raw)


def evaluate_replay(
    run_result: ReplayRunResult,
    bundle: DatasetAnnotationBundle,
) -> EvalReport:
    """Compute strictly deterministic event-level metrics + separate performance report."""
    func = run_result.functional
    if func.recording_id != bundle.recording_id:
        raise ValueError(
            f"Recording mismatch: replay={func.recording_id!r}, bundle={bundle.recording_id!r}"
        )

    outcome = match_events_one_to_one(
        detected_events=func.events,
        annotations=bundle.annotations,
        temporal_tolerance_ms=bundle.temporal_tolerance_ms,
        spatial_rule=bundle.spatial_match_rule,
    )

    tp = len(outcome.matched)
    fn = len(outcome.false_negatives)
    fp = len(outcome.false_positives)

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    duration_minutes = func.duration_ms / 60000.0
    fp_per_minute = (fp / duration_minutes) if duration_minutes > 0 else 0.0

    latencies = [m.detection_latency_ms for m in outcome.matched]
    lat_mean = round(float(statistics.mean(latencies)), 2) if latencies else None
    lat_median = round(float(statistics.median(latencies)), 2) if latencies else None
    lat_p95 = round(float(np.percentile(latencies, 95)), 2) if latencies else None

    positive_count = sum(1 for a in bundle.annotations if a.expected_detection)
    negative_count = sum(1 for a in bundle.annotations if not a.expected_detection)
    trigger_compression = (
        round(1.0 - (len(func.events) / func.total_frames), 6) if func.total_frames > 0 else 0.0
    )

    eval_config_hash = canonical_json_hash(
        {
            "replay_config_hash": func.config_hash,
            "dataset_id": bundle.dataset_id,
            "dataset_version": bundle.dataset_version,
            "temporal_tolerance_ms": bundle.temporal_tolerance_ms,
            "spatial_match_rule": bundle.spatial_match_rule.model_dump(),
            "merge_gap_ms": bundle.merge_gap_ms,
        }
    )

    sample_note = (
        f"Small smoke-test sample ({positive_count} positive events, {negative_count} negative windows): "
        "indicative only, not statistically significant."
        if positive_count < 30
        else f"Preliminary benchmark sample ({positive_count} positive events, {negative_count} negative windows); "
        "interpret with sample-size uncertainty."
    )

    metrics = FunctionalMetrics(
        recording_id=func.recording_id,
        dataset_id=bundle.dataset_id,
        dataset_version=bundle.dataset_version,
        policy_id=func.policy_id,
        config_hash=eval_config_hash,
        total_frames=func.total_frames,
        triggered_events=len(func.events),
        trigger_compression_ratio=max(0.0, trigger_compression),
        positive_gt_count=positive_count,
        negative_window_count=negative_count,
        tp=tp,
        fn=fn,
        fp=fp,
        precision=round(precision, 6),
        recall=round(recall, 6),
        f1=round(f1, 6),
        fp_per_minute=round(fp_per_minute, 4),
        duration_ms=func.duration_ms,
        detection_latency_mean_ms=lat_mean,
        detection_latency_median_ms=lat_median,
        detection_latency_p95_ms=lat_p95,
        matched_pairs=outcome.matched,
        false_negatives=outcome.false_negatives,
        false_positives=outcome.false_positives,
        sample_size_note=sample_note,
    )

    return EvalReport(
        functional=metrics,
        performance=run_result.performance,
        schema_version=SCHEMA_VERSION,
    )


def format_comparison_markdown(reports: list[EvalReport]) -> str:
    """Format multi-policy evaluation reports with separate functional and performance tables."""
    if not reports:
        return "No evaluation reports.\n"

    first = reports[0].functional
    lines: list[str] = [
        f"# AVA Evaluation Comparison — `{first.recording_id}`",
        "",
        f"- Dataset: `{first.dataset_id}` (`{first.dataset_version}`)",
        f"- Duration: `{first.duration_ms} ms` | Total Frames: `{first.total_frames}` | "
        f"GT Positive: `{first.positive_gt_count}` | Negative Windows: `{first.negative_window_count}`",
        f"- Note: {first.sample_size_note}",
        "",
        "## 1. Functional Determinism Metrics (Strict 1-to-1 Match)",
        "",
        "| Policy | Triggers | Compression | TP | FN | FP | Precision | Recall | F1 | FP/min | Median Lat (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rep in reports:
        f = rep.functional
        med = f"{f.detection_latency_median_ms:.1f}" if f.detection_latency_median_ms is not None else "-"
        lines.append(
            f"| `{f.policy_id}` | {f.triggered_events} | {f.trigger_compression_ratio*100:.1f}% | "
            f"{f.tp} | {f.fn} | {f.fp} | {f.precision:.3f} | {f.recall:.3f} | {f.f1:.3f} | "
            f"{f.fp_per_minute:.2f} | {med} |"
        )

    lines.extend(["", "## 2. FN / FP Audit Details", ""])
    for rep in reports:
        f = rep.functional
        lines.append(f"### Policy `{f.policy_id}` (`config_hash={f.config_hash[:12]}`)")
        if f.false_negatives:
            for item in f.false_negatives:
                lines.append(
                    f"- **FN** `{item.annotation_id}` ({item.event_type}) "
                    f"frames [{item.frame_start}..{item.frame_end}] "
                    f"ts [{item.timestamp_start_ms}..{item.timestamp_end_ms} ms]"
                )
        else:
            lines.append("- **FN**: none")

        if f.false_positives:
            for item in f.false_positives:
                lines.append(
                    f"- **FP** `{item.event_id}` seq={item.seq} frame={item.source_frame_index} "
                    f"ts={item.timestamp_relative_ms} ms score={item.change_score:.4f} ({item.trigger_reason})"
                )
        else:
            lines.append("- **FP**: none")
        lines.append("")

    lines.extend(
        [
            "## 3. Performance Measurements (Non-Deterministic, Informational Only)",
            "",
            "| Policy | Wall Time (ms) | Avg Frame (ms) | Platform |",
            "| :--- | ---: | ---: | :--- |",
        ]
    )
    for rep in reports:
        p = rep.performance
        plat = f"{p.platform_info.get('os', '')} / Py {p.platform_info.get('python', '')}"
        lines.append(
            f"| `{rep.functional.policy_id}` | {p.wall_time_ms:.2f} | {p.avg_frame_processing_ms:.3f} | {plat} |"
        )
    lines.append("")
    return "\n".join(lines)
