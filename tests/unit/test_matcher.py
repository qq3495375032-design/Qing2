"""Unit tests for optimal 1-to-1 bipartite matching, sparse Unscored handling, and P0/P1 boundaries."""

from __future__ import annotations

import pytest

from ava_core.contracts import (
    Annotation,
    DatasetAnnotationBundle,
    Event,
    NormalizedBox,
    PerformanceReport,
    SpatialMatchRule,
)
from ava_core.eval import evaluate_replay, match_events_one_to_one
from ava_core.replay import ReplayFunctionalOutput, ReplayRunResult


def _make_event(
    ev_id: str,
    seq: int,
    ts_ms: int,
    region: NormalizedBox | None = None,
    recording_id: str = "rec_1",
) -> Event:
    return Event(
        event_id=ev_id,
        recording_id=recording_id,
        seq=seq,
        event_type="visual_state_change",
        source_frame_index=seq,
        timestamp_relative_ms=ts_ms,
        frame_id=f"{recording_id}:f{seq:06d}",
        region=region,
        change_score=0.25,
        trigger_policy_id="pixel_diff",
        trigger_reason="test",
    )


def _make_gt(
    ann_id: str,
    start_ms: int,
    end_ms: int,
    expected: bool = True,
    region: NormalizedBox | None = None,
    recording_id: str = "rec_1",
) -> Annotation:
    return Annotation(
        annotation_id=ann_id,
        recording_id=recording_id,
        domain="game_screen",
        frame_start=start_ms // 250,
        frame_end=end_ms // 250,
        timestamp_start_ms=start_ms,
        timestamp_end_ms=end_ms,
        event_type="state_change",
        region=region,
        expected_detection=expected,
    )


def test_optimal_bipartite_matching_avoids_greedy_false_miss() -> None:
    """GPT P0 counterexample:
    D1 (ts=700) can ONLY match G1 (1000..1000, dist=300).
    D2 (ts=1100) can match G1 (dist=100) AND G2 (1500..1500, dist=400).
    Greedy would pick D2->G1 and strand D1 & G2; optimal matching MUST yield 2 TP!
    """
    gts = [
        _make_gt("G1", 1000, 1000),
        _make_gt("G2", 1500, 1500),
    ]
    dets = [
        _make_event("D1", 0, 700),
        _make_event("D2", 1, 1100),
    ]
    res = match_events_one_to_one(dets, gts, temporal_tolerance_ms=450)
    assert len(res.matched) == 2
    assert len(res.false_negatives) == 0
    assert len(res.false_positives) == 0
    mapping = {m.event_id: m.annotation_id for m in res.matched}
    assert mapping == {"D1": "G1", "D2": "G2"}


def test_one_to_one_prevents_duplicate_triggers_from_inflating_tp() -> None:
    gt = [_make_gt("gt1", 1000, 1500)]
    dets = [
        _make_event("e0", 0, 1100),
        _make_event("e1", 1, 1200),
        _make_event("e2", 2, 1300),
    ]
    res = match_events_one_to_one(dets, gt, temporal_tolerance_ms=300, annotation_coverage="sparse")
    assert len(res.matched) == 1
    assert len(res.false_negatives) == 0
    assert len(res.false_positives) == 2
    assert len(res.unscored) == 0
    assert all(fp.fp_category == "duplicate_trigger_on_positive" for fp in res.false_positives)
    assert res.matched[0].event_id == "e0"
    assert res.matched[0].detection_latency_ms == 100


def test_sparse_coverage_separates_tp_negative_fp_duplicate_fp_and_unscored() -> None:
    """100s clip with sparse labels:
    - Positive GT at 10s..11s (matched by d_pos, duplicated by d_dup -> 1 TP + 1 duplicate FP)
    - Explicit negative window at 40s..45s (hit by d_neg1 & d_neg2 -> 2 negative-window FPs)
    - Unlabeled region at 70s (hit by d_unlabeled -> Unscored, NOT FP!)
    """
    bundle = DatasetAnnotationBundle(
        dataset_id="sparse_test",
        dataset_version="1.0",
        recording_id="rec_1",
        domain="real_video",
        annotation_coverage="sparse",
        temporal_tolerance_ms=500,
        annotations=[
            _make_gt("gt_pos", 10000, 11000, expected=True),
            _make_gt("gt_neg", 40000, 45000, expected=False),
        ],
    )
    events = [
        _make_event("d_pos", 0, 10200),
        _make_event("d_dup", 1, 10600),
        _make_event("d_neg1", 2, 41000),
        _make_event("d_neg2", 3, 43000),
        _make_event("d_unlabeled", 4, 70000),
    ]
    run_res = ReplayRunResult(
        run_id="r_sparse",
        functional=ReplayFunctionalOutput(
            recording_id="rec_1",
            policy_id="noise_tolerant",
            config_hash="cfg",
            seed=0,
            total_frames=400,
            duration_ms=100000,
            events=events,
            packets=[],
        ),
        performance=PerformanceReport(wall_time_ms=1.0, avg_frame_processing_ms=0.01),
        trace_count=0,
    )
    report = evaluate_replay(run_res, bundle)
    f = report.functional
    assert f.tp == 1
    assert f.fn == 0
    assert f.fp == 3  # 1 duplicate on positive + 2 inside negative window
    assert f.unscored_count == 1
    assert f.unscored_detections[0].event_id == "d_unlabeled"
    assert f.precision == pytest.approx(1 / 4, abs=1e-6)
    # Scored duration = positive expanded (9500..11500 = 2000ms) + negative (40000..45000 = 5000ms) = 7000ms
    assert f.scored_duration_ms == 7000
    assert f.fp_per_minute == pytest.approx(3 / (7000 / 60000.0), abs=1e-3)


def test_exhaustive_coverage_counts_unlabeled_region_detections_as_fp() -> None:
    gts = [
        _make_gt("neg1", 500, 800, expected=False),
        _make_gt("pos1", 2000, 2200, expected=True),
    ]
    dets = [_make_event("e_noise", 0, 600), _make_event("e_outside", 1, 5000)]
    res = match_events_one_to_one(
        dets, gts, temporal_tolerance_ms=200, annotation_coverage="exhaustive"
    )
    assert len(res.matched) == 0
    assert len(res.false_negatives) == 1
    assert len(res.false_positives) == 2
    assert len(res.unscored) == 0
    cats = {fp.event_id: fp.fp_category for fp in res.false_positives}
    assert cats == {
        "e_noise": "negative_window_false_alarm",
        "e_outside": "unmatched_in_exhaustive_clip",
    }


def test_merge_gap_scope_merge_detections_combines_burst() -> None:
    gt = [_make_gt("gt1", 1000, 1200)]
    dets = [
        _make_event("e0", 0, 1050),
        _make_event("e1", 1, 1180),  # gap=130ms <= 200ms
    ]
    res_unmerged = match_events_one_to_one(
        dets, gt, temporal_tolerance_ms=200, merge_gap_ms=200, merge_gap_scope="annotation_protocol_only"
    )
    assert len(res_unmerged.false_positives) == 1

    res_merged = match_events_one_to_one(
        dets, gt, temporal_tolerance_ms=200, merge_gap_ms=200, merge_gap_scope="merge_detections"
    )
    assert res_merged.evaluated_event_count == 1
    assert len(res_merged.matched) == 1
    assert len(res_merged.false_positives) == 0


def test_zero_duration_dataset_raises_instead_of_fake_zero_fp_per_min() -> None:
    bundle = DatasetAnnotationBundle(
        dataset_id="zero_dur",
        dataset_version="1.0",
        recording_id="rec_1",
        domain="game_screen",
        annotation_coverage="exhaustive",
        annotations=[_make_gt("g0", 0, 0)],
    )
    run_res = ReplayRunResult(
        run_id="r_zero",
        functional=ReplayFunctionalOutput(
            recording_id="rec_1",
            policy_id="fixed",
            config_hash="cfg",
            seed=0,
            total_frames=1,
            duration_ms=0,
            events=[],
            packets=[],
        ),
        performance=PerformanceReport(wall_time_ms=0.5, avg_frame_processing_ms=0.5),
        trace_count=0,
    )
    with pytest.raises(ValueError, match="non-positive clip duration_ms"):
        evaluate_replay(run_res, bundle)


def test_duplicate_ids_and_cross_recording_data_are_rejected() -> None:
    gt = [_make_gt("gt1", 1000, 1200, recording_id="rec_1")]
    dup_dets = [_make_event("dup_id", 0, 1000), _make_event("dup_id", 1, 1100)]
    with pytest.raises(ValueError, match="Duplicate event_id"):
        match_events_one_to_one(dup_dets, gt, temporal_tolerance_ms=200)

    cross_det = [_make_event("e_other", 0, 1000, recording_id="rec_OTHER")]
    with pytest.raises(ValueError, match="Cross-recording event"):
        match_events_one_to_one(
            cross_det, gt, temporal_tolerance_ms=200, expected_recording_id="rec_1"
        )


def test_spatial_iou_match_rule_filters_wrong_region() -> None:
    gt_box = NormalizedBox(x1=0.6, y1=0.2, x2=0.9, y2=0.6)
    wrong_box = NormalizedBox(x1=0.0, y1=0.0, x2=0.2, y2=0.2)
    right_box = NormalizedBox(x1=0.62, y1=0.22, x2=0.88, y2=0.58)

    gt = [_make_gt("gt_spatial", 1000, 1200, region=gt_box)]
    rule = SpatialMatchRule(mode="iou", threshold=0.3)

    res_wrong = match_events_one_to_one(
        [_make_event("e_wrong", 0, 1050, region=wrong_box)],
        gt,
        temporal_tolerance_ms=200,
        spatial_rule=rule,
        annotation_coverage="exhaustive",
    )
    assert len(res_wrong.matched) == 0
    assert len(res_wrong.false_positives) == 1
    assert len(res_wrong.false_negatives) == 1

    res_right = match_events_one_to_one(
        [_make_event("e_right", 0, 1050, region=right_box)],
        gt,
        temporal_tolerance_ms=200,
        spatial_rule=rule,
        annotation_coverage="exhaustive",
    )
    assert len(res_right.matched) == 1
    assert res_right.matched[0].spatial_score is not None
    assert res_right.matched[0].spatial_score >= 0.3
