"""Deterministic maximum-cardinality minimum-cost 1-to-1 event matcher (v0.2 P0 fix)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ava_core.contracts.models import (
    Annotation,
    AnnotationCoverageMode,
    EvalMatchPair,
    Event,
    FalsePositiveDetail,
    MergeGapScope,
    MissedEventDetail,
    NormalizedBox,
    SpatialMatchRule,
    UnscoredDetectionDetail,
)


@dataclass(frozen=True)
class MatchOutcome:
    """Deterministic outcome of 1-to-1 matching separating TP, FN, FP, and Unscored."""

    matched: list[EvalMatchPair]
    false_negatives: list[MissedEventDetail]
    false_positives: list[FalsePositiveDetail]
    unscored: list[UnscoredDetectionDetail]
    evaluated_event_count: int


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


def _union_boxes(a: NormalizedBox | None, b: NormalizedBox | None) -> NormalizedBox | None:
    if a is None:
        return b
    if b is None:
        return a
    return NormalizedBox(
        x1=min(a.x1, b.x1),
        y1=min(a.y1, b.y1),
        x2=max(a.x2, b.x2),
        y2=max(a.y2, b.y2),
    )


def merge_consecutive_detections(events: list[Event], merge_gap_ms: int) -> list[Event]:
    """Deterministically merge consecutive detections within merge_gap_ms."""
    if not events or merge_gap_ms <= 0:
        return list(events)
    ordered = sorted(events, key=lambda e: (e.timestamp_relative_ms, e.seq, e.event_id))
    merged: list[Event] = [ordered[0]]
    last_ts = ordered[0].timestamp_relative_ms

    for ev in ordered[1:]:
        if ev.recording_id == merged[-1].recording_id and (ev.timestamp_relative_ms - last_ts) <= merge_gap_ms:
            prev = merged[-1]
            merged[-1] = prev.model_copy(
                update={
                    "change_score": max(prev.change_score, ev.change_score),
                    "region": _union_boxes(prev.region, ev.region),
                }
            )
            last_ts = ev.timestamp_relative_ms
        else:
            merged.append(ev)
            last_ts = ev.timestamp_relative_ms
    return merged


def _min_cost_max_bipartite_matching(
    num_left: int,
    num_right: int,
    edges: list[tuple[int, int, int]],
) -> list[tuple[int, int]]:
    """Exact minimum-cost maximum-cardinality bipartite matching via successive shortest paths.

    Args:
        num_left: Number of left (detection) nodes.
        num_right: Number of right (positive GT) nodes.
        edges: List of (u, v, cost) with 0 <= u < num_left, 0 <= v < num_right.

    Returns:
        Matched (u, v) pairs maximizing cardinality first, then minimizing total cost.
    """
    if num_left == 0 or num_right == 0 or not edges:
        return []

    source = 0
    left_offset = 1
    right_offset = 1 + num_left
    sink = right_offset + num_right
    n_nodes = sink + 1

    # Adjacency list: [to, rev_idx, cap, cost]
    graph: list[list[list[int]]] = [[] for _ in range(n_nodes)]

    def add_edge(u: int, v: int, cap: int, cost: int) -> None:
        graph[u].append([v, len(graph[v]), cap, cost])
        graph[v].append([u, len(graph[u]) - 1, 0, -cost])

    for i in range(num_left):
        add_edge(source, left_offset + i, 1, 0)
    for j in range(num_right):
        add_edge(right_offset + j, sink, 1, 0)
    for u, v, cost in edges:
        add_edge(left_offset + u, right_offset + v, 1, cost)

    inf = 10**30
    while True:
        dist = [inf] * n_nodes
        in_queue = [False] * n_nodes
        parent_node = [-1] * n_nodes
        parent_edge = [-1] * n_nodes

        dist[source] = 0
        q: deque[int] = deque([source])
        in_queue[source] = True

        while q:
            u = q.popleft()
            in_queue[u] = False
            du = dist[u]
            for idx, (v, _rev, cap, cost) in enumerate(graph[u]):
                if cap > 0 and du + cost < dist[v]:
                    dist[v] = du + cost
                    parent_node[v] = u
                    parent_edge[v] = idx
                    if not in_queue[v]:
                        q.append(v)
                        in_queue[v] = True

        if dist[sink] == inf:
            break

        # Augment 1 unit of flow along shortest path
        curr = sink
        while curr != source:
            p = parent_node[curr]
            e_idx = parent_edge[curr]
            edge = graph[p][e_idx]
            rev_idx = edge[1]
            edge[2] -= 1
            graph[curr][rev_idx][2] += 1
            curr = p

    matches: list[tuple[int, int]] = []
    for i in range(num_left):
        u = left_offset + i
        for v, _rev, cap, _cost in graph[u]:
            if right_offset <= v < sink and cap == 0:
                matches.append((i, v - right_offset))
                break
    return matches


def match_events_one_to_one(
    detected_events: list[Event],
    annotations: list[Annotation],
    temporal_tolerance_ms: int,
    spatial_rule: SpatialMatchRule | None = None,
    annotation_coverage: AnnotationCoverageMode = "sparse",
    merge_gap_ms: int = 0,
    merge_gap_scope: MergeGapScope = "annotation_protocol_only",
    expected_recording_id: str | None = None,
) -> MatchOutcome:
    """Perform exact deterministic 1-to-1 matching with TP / FN / FP / Unscored classification.

    Rules (v0.2 Revision 2 + P0 fixes):
    1. Rejects duplicate event_id, duplicate annotation_id, and cross-recording contamination.
    2. Optimal bipartite matching maximizes TP first, minimizes total temporal distance second,
       and breaks ties deterministically by (det.seq, gt.annotation_id).
    3. Unmatched detections are classified cleanly:
       - Overlapping a positive GT eligible window -> FP (duplicate_trigger_on_positive).
       - Inside an explicit negative window (expected_detection=False) -> FP (negative_window_false_alarm).
       - Outside all labeled windows:
         * annotation_coverage='sparse' -> Unscored (does not pollute Precision or FP/min).
         * annotation_coverage='exhaustive' -> FP (unmatched_in_exhaustive_clip).
    """
    rule = spatial_rule if spatial_rule is not None else SpatialMatchRule(mode="none")

    # Validate uniqueness and recording consistency
    seen_event_ids: set[str] = set()
    for ev in detected_events:
        if ev.event_id in seen_event_ids:
            raise ValueError(f"Duplicate event_id in detected_events: {ev.event_id!r}")
        seen_event_ids.add(ev.event_id)
        if expected_recording_id is not None and ev.recording_id != expected_recording_id:
            raise ValueError(
                f"Cross-recording event {ev.event_id!r} ({ev.recording_id!r}) != {expected_recording_id!r}"
            )

    seen_ann_ids: set[str] = set()
    for ann in annotations:
        if ann.annotation_id in seen_ann_ids:
            raise ValueError(f"Duplicate annotation_id in annotations: {ann.annotation_id!r}")
        seen_ann_ids.add(ann.annotation_id)
        if expected_recording_id is not None and ann.recording_id != expected_recording_id:
            raise ValueError(
                f"Cross-recording annotation {ann.annotation_id!r} ({ann.recording_id!r}) != {expected_recording_id!r}"
            )

    sorted_dets = sorted(detected_events, key=lambda e: (e.timestamp_relative_ms, e.seq, e.event_id))
    if merge_gap_scope == "merge_detections" and merge_gap_ms > 0:
        sorted_dets = merge_consecutive_detections(sorted_dets, merge_gap_ms)

    positive_gts = sorted(
        [a for a in annotations if a.expected_detection],
        key=lambda a: (a.timestamp_start_ms, a.annotation_id),
    )
    negative_gts = sorted(
        [a for a in annotations if not a.expected_detection],
        key=lambda a: (a.timestamp_start_ms, a.annotation_id),
    )

    # Build bipartite candidate edges with deterministic lexicographic integer cost
    n_det = len(sorted_dets)
    n_gt = len(positive_gts)
    tie_scale = max(1, (n_det + 1) * (n_gt + 1))

    edges: list[tuple[int, int, int]] = []
    pair_meta: dict[tuple[int, int], tuple[int, float | None]] = {}
    det_eligible_gts: dict[int, list[tuple[int, str]]] = {}

    for i, det in enumerate(sorted_dets):
        for j, gt in enumerate(positive_gts):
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
            tie_rank = i * (n_gt + 1) + j
            cost = dist * tie_scale + tie_rank
            edges.append((i, j, cost))
            pair_meta[(i, j)] = (dist, spatial_score)
            det_eligible_gts.setdefault(i, []).append((dist, gt.annotation_id))

    matched_indices = _min_cost_max_bipartite_matching(n_det, n_gt, edges)
    used_det_idx = {i for i, _ in matched_indices}
    used_gt_idx = {j for _, j in matched_indices}

    matched: list[EvalMatchPair] = []
    for i, j in matched_indices:
        det = sorted_dets[i]
        gt = positive_gts[j]
        dist, spatial_score = pair_meta[(i, j)]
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
        for j, gt in enumerate(positive_gts)
        if j not in used_gt_idx
    ]

    false_positives: list[FalsePositiveDetail] = []
    unscored: list[UnscoredDetectionDetail] = []

    for i, det in enumerate(sorted_dets):
        if i in used_det_idx:
            continue

        # 1. Duplicate trigger overlapping a positive GT eligible window -> always FP
        if i in det_eligible_gts:
            det_eligible_gts[i].sort(key=lambda item: (item[0], item[1]))
            rel_ann_id = det_eligible_gts[i][0][1]
            false_positives.append(
                FalsePositiveDetail(
                    recording_id=det.recording_id,
                    event_id=det.event_id,
                    seq=det.seq,
                    source_frame_index=det.source_frame_index,
                    timestamp_relative_ms=det.timestamp_relative_ms,
                    change_score=det.change_score,
                    trigger_reason=det.trigger_reason,
                    fp_category="duplicate_trigger_on_positive",
                    related_annotation_id=rel_ann_id,
                )
            )
            continue

        # 2. Inside an explicit negative window -> always FP
        neg_match = next(
            (
                ng
                for ng in negative_gts
                if ng.recording_id == det.recording_id
                and ng.timestamp_start_ms <= det.timestamp_relative_ms <= ng.timestamp_end_ms
            ),
            None,
        )
        if neg_match is not None:
            false_positives.append(
                FalsePositiveDetail(
                    recording_id=det.recording_id,
                    event_id=det.event_id,
                    seq=det.seq,
                    source_frame_index=det.source_frame_index,
                    timestamp_relative_ms=det.timestamp_relative_ms,
                    change_score=det.change_score,
                    trigger_reason=det.trigger_reason,
                    fp_category="negative_window_false_alarm",
                    related_annotation_id=neg_match.annotation_id,
                )
            )
            continue

        # 3. Outside all labeled windows -> Unscored in sparse mode, FP in exhaustive mode
        if annotation_coverage == "sparse":
            unscored.append(
                UnscoredDetectionDetail(
                    recording_id=det.recording_id,
                    event_id=det.event_id,
                    seq=det.seq,
                    source_frame_index=det.source_frame_index,
                    timestamp_relative_ms=det.timestamp_relative_ms,
                    change_score=det.change_score,
                    trigger_reason=det.trigger_reason,
                )
            )
        else:
            false_positives.append(
                FalsePositiveDetail(
                    recording_id=det.recording_id,
                    event_id=det.event_id,
                    seq=det.seq,
                    source_frame_index=det.source_frame_index,
                    timestamp_relative_ms=det.timestamp_relative_ms,
                    change_score=det.change_score,
                    trigger_reason=det.trigger_reason,
                    fp_category="unmatched_in_exhaustive_clip",
                    related_annotation_id=None,
                )
            )

    return MatchOutcome(
        matched=matched,
        false_negatives=false_negatives,
        false_positives=false_positives,
        unscored=unscored,
        evaluated_event_count=len(sorted_dets),
    )
