"""Unit tests for strict deterministic 1-to-1 event matching (v0.2 Revision 2)."""

from __future__ import annotations

from ava_core.contracts import Annotation, Event, NormalizedBox, SpatialMatchRule
from ava_core.eval.matcher import match_events_one_to_one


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


def test_one_to_one_prevents_duplicate_triggers_from_inflating_tp() -> None:
    gt = [_make_gt("gt1", 1000, 1500)]
    # Three detections near the single GT window -> 1 TP and 2 FP!
    dets = [
        _make_event("e0", 0, 1100),
        _make_event("e1", 1, 1200),
        _make_event("e2", 2, 1300),
    ]
    res = match_events_one_to_one(dets, gt, temporal_tolerance_ms=300)
    assert len(res.matched) == 1
    assert len(res.false_negatives) == 0
    assert len(res.false_positives) == 2
    assert res.matched[0].event_id == "e0"
    assert res.matched[0].detection_latency_ms == 100


def test_negative_windows_are_never_counted_as_tp() -> None:
    gts = [
        _make_gt("neg1", 500, 800, expected=False),
        _make_gt("pos1", 2000, 2200, expected=True),
    ]
    dets = [_make_event("e_noise", 0, 600)]
    res = match_events_one_to_one(dets, gts, temporal_tolerance_ms=200)
    assert len(res.matched) == 0
    assert len(res.false_negatives) == 1
    assert res.false_negatives[0].annotation_id == "pos1"
    assert len(res.false_positives) == 1
    assert res.false_positives[0].event_id == "e_noise"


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
    )
    assert len(res_wrong.matched) == 0
    assert len(res_wrong.false_positives) == 1
    assert len(res_wrong.false_negatives) == 1

    res_right = match_events_one_to_one(
        [_make_event("e_right", 0, 1050, region=right_box)],
        gt,
        temporal_tolerance_ms=200,
        spatial_rule=rule,
    )
    assert len(res_right.matched) == 1
    assert res_right.matched[0].spatial_score is not None
    assert res_right.matched[0].spatial_score >= 0.3
