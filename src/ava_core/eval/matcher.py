"""Strict deterministic 1-to-1 event matching (v0.2 Revision 2)."""

from __future__ import annotations

from dataclasses import dataclass

from ava_core.contracts.models import (
    Annotation,
    EvalMatchPair,
    Event,
    FalsePositiveDetail,
    MissedEventDetail,
    SpatialMatchRule,
)


@dataclass(frozen=True)
class MatchOutcome:
    """Deterministic outcome of 1-to-1 matching between detected events and GT annotations."""

    matched: list[EvalMatchPair]
    false_negatives: list[MissedEventDetail]
    false_positives: list[FalsePositiveDetail]


def _temporal_distance(det_ms: int, start_ms: int, end_ms: int) -> int:
    if start_ms <= det_ms <= end_ms:
        return 0
    return min(abs(det_ms - start_ms), abs(det_ms - end_ms))


def _check_spatial(
    det: Event,
    gt: Annotation,
    rule: SpatialMatchRule,
) -> tuple[bool, float | None]:
    if rule.mode == "none" or gt.region is None:
        return True, None
    if det.region is None:
        return False, None
    if rule.mode == "iou":
        score = det.region.iou(gt.region)
        return score >= rule.threshold, round(score, 6)
    if rule.mode == "center_distance":
        dist = det.region.center_distance(gt.region)
        return dist <= rule.threshold, round(dist, 6)
    raise ValueError(f"Unsupported spatial match mode: {rule.mode}")


def match_events_one_to_one(
    detected_events: list[Event],
    annotations: list[Annotation],
    temporal_tolerance_ms: int,
    spatial_rule: SpatialMatchRule | None = None,
) -> MatchOutcome:
    """Perform strict deterministic 1-to-1 matching between detections and positive GT events.

    Rules (v0.2 Revision 2):
    - Each detected event matches at most one positive GT annotation.
    - Each positive GT annotation is matched by at most one detected event.
    - Candidate pairs must satisfy temporal tolerance and optional spatial match rule.
    - Candidates are greedily assigned in deterministic order:
      (time_distance_ms, det.seq, gt.annotation_id).
    """
    rule = spatial_rule if spatial_rule is not None else SpatialMatchRule(mode="none")
    positive_gts = [a for a in annotations if a.expected_detection]
    sorted_dets = sorted(detected_events, key=lambda e: (e.timestamp_relative_ms, e.seq, e.event_id))

    # Build all valid candidate pairs: (time_dist, det_seq, gt_id, det, gt, spatial_score)
    candidates: list[tuple[int, int, str, Event, Annotation, float | None]] = []
    for det in sorted_dets:
        for gt in positive_gts:
            if det.recording_id != gt.recording_id:
                continue
            lo = gt.timestamp_start_ms - temporal_tolerance_ms
            hi = gt.timestamp_end_ms + temporal_tolerance_ms
            if not (lo <= det.timestamp_relative_ms <= hi):
                continue
            ok_spatial, spatial_score = _check_spatial(det, gt, rule)
            if not ok_spatial:
                continue
            dist = _temporal_distance(det.timestamp_relative_ms, gt.timestamp_start_ms, gt.timestamp_end_ms)
            candidates.append((dist, det.seq, gt.annotation_id, det, gt, spatial_score))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    used_det_ids: set[str] = set()
    used_gt_ids: set[str] = set()
    matched: list[EvalMatchPair] = []

    for dist, _seq, _gt_id, det, gt, spatial_score in candidates:
        if det.event_id in used_det_ids or gt.annotation_id in used_gt_ids:
            continue
        used_det_ids.add(det.event_id)
        used_gt_ids.add(gt.annotation_id)
        matched.append(
            EvalMatchPair(
                annotation_id=gt.annotation_id,
                event_id=det.event_id,
                source_frame_index=det.source_frame_index,
                gt_start_ms=gt.timestamp_start_ms,
                detected_ms=det.timestamp_relative_ms,
                detection_latency_ms=det.timestamp_relative_ms - gt.timestamp_start_ms,
                time_distance_ms=dist,
                spatial_score=spatial_score,
            )
        )

    matched.sort(key=lambda m: (m.gt_start_ms, m.annotation_id))

    false_negatives = [
        MissedEventDetail(
            recording_id=gt.recording_id,
            annotation_id=gt.annotation_id,
            event_type=gt.event_type,
            frame_start=gt.frame_start,
            frame_end=gt.frame_end,
            timestamp_start_ms=gt.timestamp_start_ms,
            timestamp_end_ms=gt.timestamp_end_ms,
            ground_truth_summary=gt.ground_truth_summary,
        )
        for gt in sorted(positive_gts, key=lambda a: (a.timestamp_start_ms, a.annotation_id))
        if gt.annotation_id not in used_gt_ids
    ]

    false_positives = [
        FalsePositiveDetail(
            recording_id=det.recording_id,
            event_id=det.event_id,
            seq=det.seq,
            source_frame_index=det.source_frame_index,
            timestamp_relative_ms=det.timestamp_relative_ms,
            change_score=det.change_score,
            trigger_reason=det.trigger_reason,
        )
        for det in sorted_dets
        if det.event_id not in used_det_ids
    ]

    return MatchOutcome(
        matched=matched,
        false_negatives=false_negatives,
        false_positives=false_positives,
    )
