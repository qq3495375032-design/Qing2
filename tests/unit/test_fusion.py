"""Unit and end-to-end deterministic tests for Pluggable Fusion v1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ava_core.clock import FakeClock
from ava_core.contracts import Frame, NormalizedBox
from ava_core.hashing import canonical_json_hash
from ava_core.perception import (
    FixedIntervalTrigger,
    FusionTrigger,
    HybridAttentionV1Trigger,
    MotionTrajectoryTrigger,
    ProtectedMicroROISentinel,
    ROIBudgetGuard,
    SceneProfile,
    TriggerResult,
    build_trigger_policy,
)
from ava_core.perception.fusion import Candidate
from ava_core.perception.protected_roi import union_area
from ava_core.replay.runner import ReplayRunner
from ava_core.sources import ImageSequenceSource, LoadedFrame


def _loaded(idx: int, image: np.ndarray, step_ms: int = 250) -> LoadedFrame:
    h, w = image.shape[:2]
    return LoadedFrame(
        frame=Frame(
            frame_id=f"f{idx:04d}",
            recording_id="fusion_test",
            source_id="synthetic",
            domain="real_video",
            source_frame_index=idx,
            timestamp_relative_ms=idx * step_ms,
            width=w,
            height=h,
            image_ref=f"f{idx:04d}.png",
            image_sha256=f"sha_{idx:04d}",
        ),
        image=image,
    )


class _MemorySource:
    def __init__(self, frames: list[LoadedFrame], recording_id: str = "fusion_e2e") -> None:
        self._frames = frames
        self.recording_id = recording_id
        self.duration_ms = frames[-1].frame.timestamp_relative_ms if frames else 0

    def frames(self):
        return iter(self._frames)


class _SequenceStub:
    def __init__(self, policy_id: str, outputs: list[TriggerResult]) -> None:
        self._policy_id = policy_id
        self._outputs = outputs
        self._idx = 0

    @property
    def policy_id(self) -> str:
        return self._policy_id

    def config_dict(self) -> dict[str, object]:
        return {"policy_id": self._policy_id}

    def reset(self) -> None:
        self._idx = 0

    def evaluate(self, loaded: LoadedFrame, attention=None) -> TriggerResult:
        del loaded, attention
        if self._idx < len(self._outputs):
            out = self._outputs[self._idx]
        else:
            out = TriggerResult(False, 0.0, reason="stub_idle")
        self._idx += 1
        return out


# ---------------------------------------------------------------------------
# P0: Global shift passthrough, fallback budget, export mapping, baseline invariance
# ---------------------------------------------------------------------------


def test_p0_global_layout_shift_never_swallowed_on_960x540() -> None:
    full_box = NormalizedBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0, region_id="global_frame")
    stub = _SequenceStub(
        "hybrid_attention_v1",
        [
            TriggerResult(
                triggered=True,
                change_score=0.42,
                event_type="global_layout_shift",
                reason="global_fast_path(fraction=0.90)",
                region=full_box,
                regions=[full_box],
                region_ids=["global_frame"],
                attribution_candidates=["overlay_or_scene_transition"],
                is_global_shift=True,
            )
        ],
    )
    fusion = FusionTrigger(
        profile=SceneProfile.UI_STATEFUL,
        branches={"hybrid_attention_v1": stub},
        budget_guard=ROIBudgetGuard(max_rois=3, budget_ratio=0.85, global_width=320),
    )
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    src = _MemorySource([_loaded(0, img)])
    run = ReplayRunner(policy=fusion, clock=FakeClock(0)).run(src)

    assert len(run.functional.events) == 1
    ev = run.functional.events[0]
    assert ev.event_type == "global_layout_shift"
    assert ev.change_score == pytest.approx(0.42, abs=1e-6)
    pkt = run.functional.packets[0]
    assert pkt.task_context["export_mode"] == "global_shift_full"
    assert pkt.task_context["is_global_shift"] is True
    assert pkt.task_context["foveated_pixel_ratio"] == 1.0
    assert pkt.task_context["trigger_metadata"]["budget"]["full_frame_fallback"] is False
    assert pkt.task_context["trigger_metadata"]["budget"]["global_shift_full"] is True


def test_p0_single_large_roi_triggers_full_frame_fallback_not_suppression() -> None:
    # On 960x540, 320px thumb is ~11.1%; an 80% ROI pushes total to ~91.1% > 85% normal budget.
    big_box = NormalizedBox(x1=0.05, y1=0.05, x2=0.95, y2=0.95)
    stub = _SequenceStub(
        "hybrid_attention_v1",
        [
            TriggerResult(
                triggered=True,
                change_score=0.35,
                event_type="hybrid_focus_change",
                reason="large_local_change",
                region=big_box,
                regions=[big_box],
            )
        ],
    )
    fusion = FusionTrigger(
        profile=SceneProfile.UI_STATEFUL,
        branches={"hybrid_attention_v1": stub},
        budget_guard=ROIBudgetGuard(max_rois=3, budget_ratio=0.85, global_width=320),
    )
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    run = ReplayRunner(policy=fusion, clock=FakeClock(0)).run(_MemorySource([_loaded(0, img)]))

    assert len(run.functional.events) == 1
    ev = run.functional.events[0]
    assert ev.event_type == "fusion_full_frame_fallback"
    pkt = run.functional.packets[0]
    # Must NOT masquerade as global_shift_full
    assert pkt.task_context["export_mode"] == "full_frame_fallback"
    assert pkt.task_context["is_global_shift"] is False
    assert pkt.task_context["foveated_pixel_ratio"] == 1.0
    assert pkt.task_context["trigger_metadata"]["budget"]["full_frame_fallback"] is True
    assert "hybrid_attention_v1" in ev.attribution_candidates


def test_p0_padding_counted_in_single_authoritative_budget_and_protected_mapping_preserved(tmp_path: Path) -> None:
    # Protected box near top-left; ordinary box nearby within merge gap so naive merging would fuse them.
    p_box = NormalizedBox(x1=0.05, y1=0.05, x2=0.10, y2=0.10, region_id="traffic_light")
    o_box = NormalizedBox(x1=0.12, y1=0.05, x2=0.25, y2=0.20, region_id="road_car")
    sentinel = ProtectedMicroROISentinel(
        [p_box], pixel_delta_threshold=1, min_changed_fraction=0.01, min_mean_delta=0.5
    )
    stub = _SequenceStub(
        "hybrid_attention_v1",
        [
            TriggerResult(False, 0.0, reason="init"),
            TriggerResult(True, 0.25, event_type="hybrid_focus_change", region=o_box, regions=[o_box]),
        ],
    )
    guard = ROIBudgetGuard(max_rois=1, budget_ratio=0.85, global_width=320, roi_pad_ratio=0.025)
    fusion = FusionTrigger(
        profile=SceneProfile.UI_STATEFUL,
        branches={"hybrid_attention_v1": stub},
        protected_branch=sentinel,
        budget_guard=guard,
    )
    f0 = np.zeros((540, 960, 3), dtype=np.uint8)
    f1 = f0.copy()
    f1[27:54, 48:96] = 200
    # Intentionally pass a different foveated_global_width to ReplayRunner to prove guard's export_plan is authoritative
    runner = ReplayRunner(
        policy=fusion,
        clock=FakeClock(0),
        save_foveated_crops=True,
        foveated_global_width=160,
    )
    run = runner.run(_MemorySource([_loaded(0, f0), _loaded(1, f1)]), out_dir=tmp_path)

    assert len(run.functional.events) == 1
    pkt = run.functional.packets[0]
    ctx = pkt.task_context
    assert ctx["export_mode"] == "foveated_thumb_plus_rois"
    # BudgetGuard pixel_ratio and ReplayRunner actual foveated_pixel_ratio must match closely
    assert ctx["foveated_pixel_ratio"] == pytest.approx(ctx["trigger_metadata"]["budget"]["pixel_ratio"], abs=1e-4)
    # Protected ROI and ordinary ROI must stay distinct in export_roi_mapping with saved roi_ref
    mapping = ctx["export_roi_mapping"]
    assert len(mapping) == 2
    protected_entries = [m for m in mapping if m["protected"]]
    ordinary_entries = [m for m in mapping if not m["protected"]]
    assert len(protected_entries) == 1
    assert len(ordinary_entries) == 1
    assert protected_entries[0]["source_keys"] == ["traffic_light"]
    assert ordinary_entries[0]["source_keys"] == ["road_car"]
    assert protected_entries[0]["roi_ref"].startswith("foveated/")
    assert len(ctx["protected_regions"]) == 1
    assert ctx["protected_regions"][0]["region_id"] == "traffic_light"


def test_p0_five_frozen_baselines_packets_unchanged_without_empty_trigger_metadata() -> None:
    manifest_path = Path(__file__).resolve().parents[2] / "fixtures" / "game_screen_demo" / "manifest.json"
    source = ImageSequenceSource(manifest_path)
    for name in ("fixed", "pixel_diff", "noise_tolerant", "adaptive_attention", "hybrid_attention_v1"):
        policy = build_trigger_policy(name)
        res = ReplayRunner(policy=policy, clock=FakeClock(0)).run(source)
        assert res.functional.total_frames > 0
        for pkt in res.functional.packets:
            assert "trigger_metadata" not in pkt.task_context
            assert "protected_regions" not in pkt.task_context
            assert "export_roi_mapping" not in pkt.task_context
            assert pkt.unknowns == []


# ---------------------------------------------------------------------------
# P1: SceneProfile, Protected ROI validation, scoring, cooldown, routing, dedup
# ---------------------------------------------------------------------------


def test_p1_scene_profile_defaults_overrides_and_unconfigured_protected() -> None:
    h = HybridAttentionV1Trigger()
    m = MotionTrajectoryTrigger()

    # Without protected_branch, UI_STATEFUL and FIXED_CAMERA_OUTDOOR safely auto-disable protected_micro_roi
    f_ui = FusionTrigger(SceneProfile.UI_STATEFUL, {"hybrid_attention_v1": h})
    assert f_ui.enabled["hybrid_attention_v1"] is True
    assert f_ui.enabled["motion_trajectory"] is False
    assert f_ui.enabled["protected_micro_roi"] is False
    assert f_ui.config_dict()["branch_status"]["protected_micro_roi"] == "disabled_unconfigured"

    f_out = FusionTrigger(
        SceneProfile.FIXED_CAMERA_OUTDOOR,
        {"hybrid_attention_v1": h, "motion_trajectory": m},
    )
    assert f_out.enabled == {
        "hybrid_attention_v1": True,
        "motion_trajectory": True,
        "protected_micro_roi": False,
    }

    # Explicit override True without protected_branch must raise ValueError
    with pytest.raises(ValueError, match="protected_branch is missing"):
        FusionTrigger(
            SceneProfile.UI_STATEFUL,
            {"hybrid_attention_v1": h},
            overrides={"protected_micro_roi": True},
        )

    # Unknown override key (typo) must raise ValueError
    with pytest.raises(ValueError, match="unknown branch in overrides"):
        FusionTrigger(
            SceneProfile.UI_STATEFUL,
            {"hybrid_attention_v1": h},
            overrides={"motion_trajectroy": True},
        )

    # HANDHELD_MOVING defaults static protected_micro_roi to False even if a sentinel is passed,
    # and emits degraded status on every frame (including non-triggered frames)
    sentinel = ProtectedMicroROISentinel([NormalizedBox(x1=0.0, y1=0.0, x2=0.1, y2=0.1, region_id="p0")])
    f_hand = FusionTrigger(
        SceneProfile.HANDHELD_MOVING,
        {"hybrid_attention_v1": HybridAttentionV1Trigger(), "motion_trajectory": MotionTrajectoryTrigger()},
        protected_branch=sentinel,
    )
    assert f_hand.enabled["protected_micro_roi"] is False
    res0 = f_hand.evaluate(_loaded(0, np.zeros((120, 200, 3), dtype=np.uint8)))
    assert not res0.triggered
    assert res0.metadata["ego_motion_status"] == "reserved_unverified"
    assert res0.metadata["profile_status"] == "degraded_unverified_ego_motion"
    assert res0.metadata["static_coordinates_reliable"] is False
    assert "hybrid_attention_v1" in res0.metadata["branch_results"]
    assert res0.metadata["branch_results"]["hybrid_attention_v1"]["status"] == "skipped"


def test_p1_protected_roi_overlap_dedup_duplicate_id_and_normalized_score() -> None:
    # Two 0.30x0.35 boxes = 0.105 each (sum 0.210 > 0.15), overlapping 0.20x0.35 = 0.070 -> union = 0.140 <= 0.15
    a = NormalizedBox(x1=0.0, y1=0.0, x2=0.30, y2=0.35, region_id="a")
    b = NormalizedBox(x1=0.10, y1=0.0, x2=0.40, y2=0.35, region_id="b")
    assert union_area([a, b]) == pytest.approx(0.14, abs=1e-6)
    sentinel = ProtectedMicroROISentinel([a, b], pixel_delta_threshold=10, min_changed_fraction=0.01, min_mean_delta=1.0)
    assert sentinel.config_dict()["policy_id"] == "protected_micro_roi"

    # Cap violation rejected
    with pytest.raises(ValueError, match="area cap exceeded"):
        ProtectedMicroROISentinel([NormalizedBox(x1=0.0, y1=0.0, x2=0.5, y2=0.5)])

    # Duplicate explicit or auto-generated region_id rejected
    with pytest.raises(ValueError, match="duplicate protected ROI region_id"):
        ProtectedMicroROISentinel([NormalizedBox(x1=0.0, y1=0.0, x2=0.1, y2=0.1, region_id="dup"),
                                   NormalizedBox(x1=0.2, y1=0.0, x2=0.3, y2=0.1, region_id="dup")])
    with pytest.raises(ValueError, match="duplicate protected ROI region_id"):
        ProtectedMicroROISentinel([NormalizedBox(x1=0.0, y1=0.0, x2=0.1, y2=0.1, region_id="protected_1"),
                                   NormalizedBox(x1=0.2, y1=0.0, x2=0.3, y2=0.1)])

    # Construction-time cap mismatch between sentinel and budget guard rejected
    big_sentinel = ProtectedMicroROISentinel(
        [NormalizedBox(x1=0.0, y1=0.0, x2=0.4, y2=0.5, region_id="big")],
        max_total_area_ratio=0.25,
    )
    with pytest.raises(ValueError, match="exceeds ROIBudgetGuard.protected_area_cap"):
        FusionTrigger(
            SceneProfile.UI_STATEFUL,
            {"hybrid_attention_v1": HybridAttentionV1Trigger()},
            protected_branch=big_sentinel,
            budget_guard=ROIBudgetGuard(protected_area_cap=0.15),
        )

    # Unified [0, 1] change_score while preserving raw_mean_delta in metadata
    base = np.zeros((100, 100, 3), dtype=np.uint8)
    sentinel.evaluate(_loaded(0, base))
    changed = base.copy()
    changed[0:35, 0:30] = 255
    res = sentinel.evaluate(_loaded(1, changed))
    assert res.triggered
    assert 0.0 < res.change_score <= 1.0
    assert res.metadata["raw_mean_delta"] == pytest.approx(255.0, abs=0.5)


def test_p1_max_rois_one_deterministic_yield_on_even_250ms_timestamps() -> None:
    guard = ROIBudgetGuard(max_rois=1, cooldown_ms=0, yield_after_frames=2, global_width=100)
    b_lead = NormalizedBox(x1=0.0, y1=0.0, x2=0.2, y2=0.2, region_id="lead")
    b_peri = NormalizedBox(x1=0.75, y1=0.75, x2=0.95, y2=0.95, region_id="peri")

    picked: list[str] = []
    for idx in range(4):
        ts = idx * 250  # strictly even timestamps: 0, 250, 500, 750
        cands = [
            Candidate("hybrid_attention_v1", "hybrid_focus_change", b_lead, 0.35, ts, "lead"),
            Candidate("hybrid_attention_v1", "hybrid_focus_change", b_peri, 0.15, ts, "peri"),
        ]
        res = guard.select(cands, 640, 360)
        assert len(res.selected) == 1
        picked.append(res.selected[0].source_key)

    # Frame 0: lead (streak=1), Frame 1: lead (streak=2), Frame 2: yields to peri, Frame 3: back to lead
    assert picked == ["lead", "lead", "peri", "lead"]


def test_p1_max_rois_two_peripheral_ranking_prefers_unserved_and_distant() -> None:
    guard = ROIBudgetGuard(max_rois=2, cooldown_ms=0, global_width=100)
    b_lead = NormalizedBox(x1=0.0, y1=0.0, x2=0.15, y2=0.15, region_id="lead")
    b_near = NormalizedBox(x1=0.20, y1=0.0, x2=0.35, y2=0.15, region_id="near")
    b_far = NormalizedBox(x1=0.80, y1=0.80, x2=0.95, y2=0.95, region_id="far")

    res = guard.select(
        [
            Candidate("hybrid_attention_v1", "hybrid_focus_change", b_lead, 0.40, 250, "lead"),
            Candidate("hybrid_attention_v1", "hybrid_focus_change", b_near, 0.30, 250, "near"),
            Candidate("hybrid_attention_v1", "hybrid_focus_change", b_far, 0.15, 250, "far"),
        ],
        640,
        360,
    )
    keys = [c.source_key for c in res.selected]
    assert keys == ["lead", "far"]


def test_p1_spatial_cooldown_and_cross_branch_dedup_preserve_attribution() -> None:
    guard = ROIBudgetGuard(max_rois=3, cooldown_ms=600, global_width=100)
    top_left = NormalizedBox(x1=0.05, y1=0.05, x2=0.20, y2=0.20)
    bot_right = NormalizedBox(x1=0.75, y1=0.75, x2=0.90, y2=0.90)

    # Frame 0: hybrid fires at top-left (source_key index 0)
    r0 = guard.select(
        [Candidate("hybrid_attention_v1", "hybrid_focus_change", top_left, 0.20, 0, "hybrid:0")],
        640,
        360,
    )
    assert len(r0.selected) == 1

    # Frame 1 (250ms < 600ms): hybrid fires at bottom-right with SAME index-based source_key "hybrid:0"
    # Spatial cooldown must NOT falsely suppress a different spatial region!
    r1 = guard.select(
        [Candidate("hybrid_attention_v1", "hybrid_focus_change", bot_right, 0.20, 250, "hybrid:0")],
        640,
        360,
    )
    assert len(r1.selected) == 1

    # Frame 2 (300ms < 600ms): hybrid fires again at top-left -> suppressed by cooldown;
    # meanwhile motion fires at top-left -> different branch naturally bypasses cooldown!
    r2 = guard.select(
        [
            Candidate("hybrid_attention_v1", "hybrid_focus_change", top_left, 0.20, 300, "hybrid:0"),
            Candidate("motion_trajectory", "motion_trajectory_event", top_left, 0.25, 300, "motion_0", track_id="0"),
        ],
        640,
        360,
    )
    assert len(r2.selected) == 1
    assert r2.selected[0].branch == "motion_trajectory"
    assert any(a["decision"] == "suppressed_cooldown" and a["branch"] == "hybrid_attention_v1" for a in r2.audit)

    # Frame 3 (1000ms > 600ms): both hybrid & motion overlap at top-left -> deduplicated into 1 slot
    # while preserving BOTH supporting_branches
    r3 = guard.select(
        [
            Candidate("hybrid_attention_v1", "hybrid_focus_change", top_left, 0.25, 1000, "hybrid:0"),
            Candidate("motion_trajectory", "motion_trajectory_event", top_left, 0.25, 1000, "motion_1", track_id="1"),
        ],
        640,
        360,
    )
    assert len(r3.selected) == 1
    assert set(r3.selected[0].supporting_branches) == {"hybrid_attention_v1", "motion_trajectory"}


def test_p1_regionless_trigger_preserved_and_source_event_type_retained() -> None:
    fusion = FusionTrigger(
        profile=SceneProfile.UI_STATEFUL,
        branches={"hybrid_attention_v1": FixedIntervalTrigger(interval_ms=500, trigger_first=True)},
    )
    res = fusion.evaluate(_loaded(0, np.zeros((120, 200, 3), dtype=np.uint8)))
    assert res.triggered
    assert res.event_type == "fixed_interval_sample"
    assert res.metadata["export_plan"]["export_mode"] == "full_frame_default"


# ---------------------------------------------------------------------------
# Step 3: MotionTrajectory BFS connected components + short tracks + config_hash
# ---------------------------------------------------------------------------


def test_motion_bfs_separates_oscillating_clutter_from_directional_target_and_hashes_pad_cells() -> None:
    m0 = MotionTrajectoryTrigger(pad_cells=0)
    m2 = MotionTrajectoryTrigger(pad_cells=2)
    assert canonical_json_hash(m0.config_dict()) != canonical_json_hash(m2.config_dict())

    # Stationary sequence never triggers
    branch = MotionTrajectoryTrigger(min_samples=3, diff_threshold=0.08, cooldown_ms=0, pad_cells=1)
    blank = np.zeros((120, 200, 3), dtype=np.uint8)
    for i in range(5):
        assert not branch.evaluate(_loaded(i, blank)).triggered

    # Oscillating top-left "tree leaves" + directional moving bottom-right "vehicle"
    branch.reset()
    triggered_results: list[TriggerResult] = []
    for i in range(6):
        img = np.zeros((120, 200, 3), dtype=np.uint8)
        # Oscillating clutter in top-left (flips back and forth 5px)
        x_leaf = 10 if (i % 2 == 0) else 16
        img[10:25, x_leaf : x_leaf + 15] = 220
        # Smoothly moving vehicle in bottom-right moving rightwards
        x_car = 80 + i * 16
        img[85:105, x_car : x_car + 20] = 240
        res = branch.evaluate(_loaded(i, img))
        if res.triggered:
            triggered_results.append(res)

    assert len(triggered_results) >= 1
    hit = triggered_results[0]
    assert 0.0 < hit.change_score <= 1.0
    assert hit.region is not None
    # Box must stay localized to bottom-right vehicle (NOT stretched across the whole frame to top-left leaves!)
    assert hit.region.y1 >= 0.55
    assert hit.region.x1 >= 0.30
    assert "trajectory_linearity" in hit.metadata


def test_e2e_fusion_deterministic_replay_and_trace_observability() -> None:
    frames = []
    for i in range(6):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        x_car = 40 + i * 25
        img[160:195, x_car : x_car + 30] = 245
        frames.append(_loaded(i, img))

    def _run_once():
        fusion = FusionTrigger(
            profile=SceneProfile.FIXED_CAMERA_OUTDOOR,
            branches={
                "hybrid_attention_v1": HybridAttentionV1Trigger(),
                "motion_trajectory": MotionTrajectoryTrigger(min_samples=3, pad_cells=1),
            },
            budget_guard=ROIBudgetGuard(max_rois=2, global_width=160),
        )
        return ReplayRunner(policy=fusion, clock=FakeClock(0)).run(_MemorySource(frames))

    r1 = _run_once()
    r2 = _run_once()
    assert r1.functional.config_hash == r2.functional.config_hash
    assert [e.model_dump() for e in r1.functional.events] == [e.model_dump() for e in r2.functional.events]
    assert [p.model_dump() for p in r1.functional.packets] == [p.model_dump() for p in r2.functional.packets]
    assert r1.trace_count == 6


def test_p0_post_padding_budget_overflow_triggers_consistent_fallback() -> None:
    # Raw box is 0.84x0.84 = 70.56%; +11.1% thumb = 81.66% <= 85%.
    # After 0.025 padding -> 0.89x0.89 = 79.21%; +11.1% thumb = 90.3% > 85% -> must trigger fallback!
    raw_box = NormalizedBox(x1=0.08, y1=0.08, x2=0.92, y2=0.92)
    stub = _SequenceStub(
        "hybrid_attention_v1",
        [TriggerResult(True, 0.30, event_type="hybrid_focus_change", region=raw_box, regions=[raw_box])],
    )
    fusion = FusionTrigger(
        profile=SceneProfile.UI_STATEFUL,
        branches={"hybrid_attention_v1": stub},
        budget_guard=ROIBudgetGuard(max_rois=2, budget_ratio=0.85, global_width=320, roi_pad_ratio=0.025),
    )
    img = np.zeros((540, 960, 3), dtype=np.uint8)
    run = ReplayRunner(policy=fusion, clock=FakeClock(0)).run(_MemorySource([_loaded(0, img)]))
    assert len(run.functional.packets) == 1
    pkt = run.functional.packets[0]
    assert pkt.task_context["export_mode"] == "full_frame_fallback"
    assert pkt.task_context["foveated_pixel_ratio"] == 1.0
    assert pkt.task_context["trigger_metadata"]["budget"]["full_frame_fallback"] is True


def test_p1_trace_records_non_triggered_fusion_branch_and_degraded_summary() -> None:
    from ava_core.trace.logger import TraceLogger

    fusion = FusionTrigger(
        profile=SceneProfile.HANDHELD_MOVING,
        branches={
            "hybrid_attention_v1": HybridAttentionV1Trigger(),
            "motion_trajectory": MotionTrajectoryTrigger(),
        },
    )
    logger = TraceLogger()
    img = np.zeros((120, 200, 3), dtype=np.uint8)
    ReplayRunner(policy=fusion, clock=FakeClock(0)).run(_MemorySource([_loaded(0, img)]), trace_logger=logger)
    assert len(logger.records) == 1
    rm = logger.records[0].resource_metrics
    assert rm["fusion_profile"] == "handheld_moving"
    assert rm["fusion_profile_status"] == "degraded_unverified_ego_motion"
    assert rm["fusion_observation_integrity"] == "degraded_no_ego_motion_gate"
    assert "hybrid_attention_v1" in rm["fusion_branches_skipped"]


# Golden canonical SHA-256 hashes recorded directly from frozen main (d668528 / v0.2.0-p2-export-fix)
_MAIN_D668528_BASELINE_HASHES: dict[tuple[str, str], str] = {
    ("game_screen_demo", "fixed"): "7b9c0c0618f26d14e0c466bfa2aef6aeb89c241bcc260f173ab6965d518962fe",
    ("game_screen_demo", "pixel_diff"): "abba0bae27af0ad14d701ae369973842d3b31fb909bb2ea2bf812cbd4bbcf39e",
    ("game_screen_demo", "noise_tolerant"): "a27bdae941575db274413140a42d06c427a6c47c78a5ef2dacc59c9e1396b63b",
    ("game_screen_demo", "adaptive_attention"): "50b1d506c7708f955cf83d69ad9cb31ec79c25290a186faf76c68a946d2d7f8d",
    ("game_screen_demo", "hybrid_attention_v1"): "1a878187644e6d44355da8469ab94818a056d52c1ca9fd7631f28d06b90dadf7",
    ("real_video_demo", "fixed"): "3c5acda1ba1c81422d88dc687636791906f94cfb69b8e48938f6fe9ecb1562f0",
    ("real_video_demo", "pixel_diff"): "6154d87678bbe94363878b4ac1899cf6890c0d5214d3d389102108d17bef7a05",
    ("real_video_demo", "noise_tolerant"): "2add90490890b6867a96d348ecd6cb163031922a1912eb5d7fcadd7e02ed4bb4",
    ("real_video_demo", "adaptive_attention"): "eb7faeb67426928476296c6261dfc8db8ae48c29865b3640a5c4e62c831f95d6",
    ("real_video_demo", "hybrid_attention_v1"): "f63e0b30e5cdbfab90141fc3b3cf84f3c7ca55e340e9b7647556f74341e382f2",
}


def test_p1_five_frozen_baselines_canonical_hash_matches_main_d668528() -> None:
    fixtures_root = Path(__file__).resolve().parents[2] / "fixtures"
    for (fixture_name, policy_name), expected_hash in _MAIN_D668528_BASELINE_HASHES.items():
        source = ImageSequenceSource(fixtures_root / fixture_name / "manifest.json")
        res = ReplayRunner(policy=build_trigger_policy(policy_name), clock=FakeClock(0)).run(source)
        actual_hash = canonical_json_hash(
            {
                "config_hash": res.functional.config_hash,
                "events": [e.model_dump() for e in res.functional.events],
                "packets": [p.model_dump() for p in res.functional.packets],
            }
        )
        assert actual_hash == expected_hash, f"Baseline drift detected for {fixture_name}/{policy_name}"


def test_p1_protected_ordinary_overlap_reports_dual_coverage_and_payload_ratios() -> None:
    # Overlapping protected ROI and ordinary ROI are exported as separate crops -> payload > unique coverage
    p_box = NormalizedBox(x1=0.10, y1=0.10, x2=0.30, y2=0.30, region_id="prot_overlap")
    o_box = NormalizedBox(x1=0.10, y1=0.10, x2=0.40, y2=0.40, region_id="ord_overlap")
    sentinel = ProtectedMicroROISentinel(
        [p_box], pixel_delta_threshold=1, min_changed_fraction=0.01, min_mean_delta=0.5
    )
    stub = _SequenceStub(
        "hybrid_attention_v1",
        [
            TriggerResult(False, 0.0, reason="init"),
            TriggerResult(True, 0.25, event_type="hybrid_focus_change", region=o_box, regions=[o_box]),
        ],
    )
    fusion = FusionTrigger(
        profile=SceneProfile.UI_STATEFUL,
        branches={"hybrid_attention_v1": stub},
        protected_branch=sentinel,
        budget_guard=ROIBudgetGuard(max_rois=2, budget_ratio=0.85, global_width=320, roi_pad_ratio=0.0),
    )
    f0 = np.zeros((540, 960, 3), dtype=np.uint8)
    f1 = f0.copy()
    f1[54:162, 96:288] = 220
    run = ReplayRunner(policy=fusion, clock=FakeClock(0)).run(_MemorySource([_loaded(0, f0), _loaded(1, f1)]))

    assert len(run.functional.packets) == 1
    ctx = run.functional.packets[0].task_context
    budget = ctx["trigger_metadata"]["budget"]
    assert budget["exported_payload_pixel_ratio"] > budget["unique_pixel_coverage_ratio"]
    assert ctx["exported_payload_pixel_ratio"] == pytest.approx(budget["exported_payload_pixel_ratio"], abs=1e-4)
    assert ctx["unique_pixel_coverage_ratio"] == pytest.approx(budget["unique_pixel_coverage_ratio"], abs=1e-4)


def test_p1_motion_global_discontinuity_resets_old_tracks() -> None:
    branch = MotionTrajectoryTrigger(min_samples=3, diff_threshold=0.08, max_active_fraction=0.35, cooldown_ms=0)
    # Build a track in frames 0..2
    for i in range(3):
        img = np.zeros((120, 200, 3), dtype=np.uint8)
        x = 20 + i * 16
        img[50:70, x : x + 20] = 240
        branch.evaluate(_loaded(i, img))
    assert len(branch._tracks) >= 1
    old_ids = {t.track_id for t in branch._tracks}

    # Frame 3: sudden full-frame flash / camera discontinuity (> 35% cells changed)
    flash = np.full((120, 200, 3), 230, dtype=np.uint8)
    r_cut = branch.evaluate(_loaded(3, flash))
    assert not r_cut.triggered
    assert r_cut.reason == "motion_global_discontinuity_reset"
    assert len(branch._tracks) == 0

    # Frame 4: back to a new scene with a small local box at the old coordinates -> must spawn a brand-new track_id
    new_img = flash.copy()
    new_img[50:70, 52:72] = 0
    branch.evaluate(_loaded(4, new_img))
    assert len(branch._tracks) == 1
    assert branch._tracks[0].track_id not in old_ids


def test_p1_fusion_fixture_smoke_on_demo_manifests() -> None:
    # Smoke/audit check on real repository fixture files (not a labeled hold-out generalization claim).
    fixtures_root = Path(__file__).resolve().parents[2] / "fixtures"
    for fixture_name, profile in (
        ("game_screen_demo", SceneProfile.UI_STATEFUL),
        ("real_video_demo", SceneProfile.FIXED_CAMERA_OUTDOOR),
    ):
        source = ImageSequenceSource(fixtures_root / fixture_name / "manifest.json")
        fusion = FusionTrigger(
            profile=profile,
            branches={
                "hybrid_attention_v1": HybridAttentionV1Trigger(),
                "motion_trajectory": MotionTrajectoryTrigger(),
            },
        )
        run = ReplayRunner(policy=fusion, clock=FakeClock(0)).run(source)
        assert run.functional.total_frames > 0
        assert run.trace_count == run.functional.total_frames
        for pkt in run.functional.packets:
            assert "trigger_metadata" in pkt.task_context
            assert "budget" in pkt.task_context["trigger_metadata"]


# ---------------------------------------------------------------------------
# Night-Diagnostic Hardening Acceptance Tests (Dual-Channel Protected ROI,
# Event Episode Throttling, Unified Update Gate, Read-Only Visibility Metrics)
# ---------------------------------------------------------------------------


def _draw_glowing_dot(
    img: np.ndarray,
    cy: int,
    cx: int,
    color: tuple[int, int, int],
    radius: int = 4,
) -> None:
    h, w = img.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    core = d2 <= radius**2
    halo = (d2 > radius**2) & (d2 <= (radius + 4) ** 2)
    for ch, val in enumerate(color):
        img[:, :, ch][halo] = np.clip(img[:, :, ch][halo].astype(np.int16) + int(val * 0.45), 0, 255).astype(np.uint8)
        img[:, :, ch][core] = val


def test_accept_1_protected_roi_micro_jitter_and_noise_zero_false_triggers() -> None:
    rng = np.random.default_rng(42)
    roi = NormalizedBox(x1=0.40, y1=0.30, x2=0.55, y2=0.50, region_id="night_led")
    sentinel = ProtectedMicroROISentinel([roi], max_shift_px=2, confirm_frames=2)

    triggers = 0
    for idx in range(10):
        img = np.full((200, 300, 3), 12, dtype=np.uint8)
        # Subtle textured night buildings in outer ring + glowing green dot inside ROI
        img[20:140, 80:220] = 28
        dx = 0 if idx == 0 else int(rng.integers(-2, 3))
        dy = 0 if idx == 0 else int(rng.integers(-2, 3))
        _draw_glowing_dot(img, 80 + dy, 142 + dx, (40, 245, 130), radius=4)
        noise = rng.normal(0.0, 4.0, size=img.shape)
        noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        res = sentinel.evaluate(_loaded(idx, noisy, step_ms=500))
        if res.triggered:
            triggers += 1

    assert triggers == 0


def test_accept_2_protected_roi_real_transitions_oscillation_and_same_color_spatial_move() -> None:
    roi = NormalizedBox(x1=0.40, y1=0.30, x2=0.55, y2=0.50, region_id="signal")
    sentinel = ProtectedMicroROISentinel([roi], max_shift_px=2, confirm_frames=2, oscillation_window_ms=4000)

    # Phase A: Green -> Yellow -> Red under +-2px micro-jitter
    sequence = [
        (0, (30, 245, 120), 0, 0),
        (1, (30, 245, 120), 1, -1),
        (2, (30, 245, 120), -1, 1),
        (3, (250, 195, 20), 1, 0),   # Yellow starts (t=1500ms)
        (4, (250, 195, 20), -1, 0),  # Yellow continues (t=2000ms)
        (5, (250, 195, 20), 0, 1),
        (6, (250, 35, 35), 1, 1),    # Red starts (t=3000ms)
        (7, (250, 35, 35), -1, -1),  # Red continues (t=3500ms)
        (8, (250, 35, 35), 0, 0),
    ]
    hit_frames: list[tuple[int, int]] = []
    for idx, color, dx, dy in sequence:
        img = np.full((200, 300, 3), 15, dtype=np.uint8)
        _draw_glowing_dot(img, 80 + dy, 142 + dx, color, radius=5)
        res = sentinel.evaluate(_loaded(idx, img, step_ms=500))
        if res.triggered:
            chk = res.metadata["protected_roi_checks"][0]
            hit_frames.append((idx, chk["candidate_start_timestamp"]))

    # Exactly 1 trigger for Yellow (backtracked to 1500ms) and 1 for Red (backtracked to 3000ms)
    assert len(hit_frames) == 2
    assert hit_frames[0][0] in (3, 4)
    assert hit_frames[0][1] == 1500
    assert hit_frames[1][0] in (6, 7)
    assert hit_frames[1][1] == 3000

    # Phase B: Blinking ON <-> OFF within oscillation window must not flood packets
    sentinel.reset()
    blink_hits = 0
    for idx in range(8):
        img = np.full((200, 300, 3), 15, dtype=np.uint8)
        if idx % 2 == 0:
            _draw_glowing_dot(img, 80, 142, (30, 245, 120), radius=6)
        res = sentinel.evaluate(_loaded(idx, img, step_ms=500))
        if res.triggered:
            blink_hits += 1
    assert blink_hits <= 2  # At most initial state flip, NOT 7/7 frame flood

    # Phase C: Same-color spatial move (> 3px) inside ROI must still be detected by Channel B (2x2+4x4)
    spatial_sentinel = ProtectedMicroROISentinel(
        [NormalizedBox(x1=0.20, y1=0.20, x2=0.50, y2=0.50, region_id="switch")],
        max_shift_px=2,
        confirm_frames=2,
    )
    img0 = np.full((200, 300, 3), 20, dtype=np.uint8)
    img0[48:68, 68:88] = 230  # white block at top-left quadrant of ROI
    spatial_sentinel.evaluate(_loaded(0, img0, step_ms=500))

    img1 = np.full((200, 300, 3), 20, dtype=np.uint8)
    img1[76:96, 122:142] = 230  # exact same white block moved to bottom-right quadrant of ROI
    r1 = spatial_sentinel.evaluate(_loaded(1, img1, step_ms=500))
    r2 = spatial_sentinel.evaluate(_loaded(2, img1, step_ms=500))
    assert r1.triggered or r2.triggered


def test_accept_3_protected_roi_slow_ramp_not_absorbed_by_reference() -> None:
    roi = NormalizedBox(x1=0.20, y1=0.20, x2=0.40, y2=0.40, region_id="gauge")
    sentinel = ProtectedMicroROISentinel([roi], confirm_frames=2)

    triggered = False
    for idx in range(10):
        # Gradual +10 RGB ramp per frame: must NOT be silently absorbed by reference updates
        val = min(255, 30 + idx * 10)
        img = np.full((120, 160, 3), val, dtype=np.uint8)
        res = sentinel.evaluate(_loaded(idx, img, step_ms=500))
        if res.triggered:
            triggered = True
            break
    assert triggered


def test_accept_4_motion_2fps_episode_throttling_and_trace_audit() -> None:
    from ava_core.trace.logger import TraceLogger

    frames = []
    for idx in range(10):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        x = 10 + idx * 24
        img[100:132, x : x + 28] = 240
        frames.append(_loaded(idx, img, step_ms=500))  # 2 FPS (500ms interval)

    fusion = FusionTrigger(
        profile=SceneProfile.FIXED_CAMERA_OUTDOOR,
        branches={
            "hybrid_attention_v1": _SequenceStub("hybrid_attention_v1", []),
            "motion_trajectory": MotionTrajectoryTrigger(min_samples=3, pad_cells=1),
        },
        budget_guard=ROIBudgetGuard(max_rois=3, global_width=160),
    )
    logger = TraceLogger()
    run = ReplayRunner(policy=fusion, clock=FakeClock(0)).run(_MemorySource(frames), trace_logger=logger)

    assert 1 <= len(run.functional.packets) <= 2
    assert any(
        any(ep.get("episode_action") == "suppressed_active_episode" for ep in r.resource_metrics.get("fusion_episodes", []))
        for r in logger.records
    )


def test_accept_5_independent_new_track_bypasses_while_overlapping_fragment_throttled() -> None:
    # Part A: Two spatially independent tracks -> track 2 emits even while track 1 is active/throttled
    frames = []
    for idx in range(9):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        # Track 1 moves across top-left starting frame 0
        x1 = 10 + idx * 18
        img[20:46, x1 : x1 + 24] = 235
        # Track 2 enters bottom-right starting frame 4
        if idx >= 4:
            x2 = 10 + (idx - 4) * 20
            img[185:211, x2 : x2 + 24] = 235
        frames.append(_loaded(idx, img, step_ms=500))

    fusion = FusionTrigger(
        profile=SceneProfile.FIXED_CAMERA_OUTDOOR,
        branches={
            "hybrid_attention_v1": _SequenceStub("hybrid_attention_v1", []),
            "motion_trajectory": MotionTrajectoryTrigger(min_samples=3, pad_cells=1),
        },
        budget_guard=ROIBudgetGuard(max_rois=3, global_width=160),
    )
    run = ReplayRunner(policy=fusion, clock=FakeClock(0)).run(_MemorySource(frames))
    emitted_ep_ids = set()
    for pkt in run.functional.packets:
        for ep in pkt.task_context["trigger_metadata"].get("episodes", []):
            if ep.get("episode_action") == "start":
                emitted_ep_ids.add(ep["episode_id"])
    assert len(emitted_ep_ids) >= 2

    # Part B: Overlapping fragment with different track_id within cooldown window is suppressed by guard
    guard = ROIBudgetGuard(max_rois=3, cooldown_ms=1000, cooldown_frames=2, global_width=160)
    b1 = NormalizedBox(x1=0.20, y1=0.20, x2=0.40, y2=0.40, region_id="motion_0")
    b_frag = NormalizedBox(x1=0.22, y1=0.22, x2=0.42, y2=0.42, region_id="motion_1")  # IoU > 0.35
    b_other = NormalizedBox(x1=0.70, y1=0.70, x2=0.88, y2=0.88, region_id="motion_2")  # IoU = 0.0

    r0 = guard.select([Candidate("motion_trajectory", "motion_trajectory_event", b1, 0.30, 0, "motion_0", track_id="0")], 640, 360)
    assert len(r0.selected) == 1
    r1 = guard.select(
        [
            Candidate("motion_trajectory", "motion_trajectory_event", b_frag, 0.30, 500, "motion_1", track_id="1"),
            Candidate("motion_trajectory", "motion_trajectory_event", b_other, 0.30, 500, "motion_2", track_id="2"),
        ],
        640,
        360,
    )
    assert [c.source_key for c in r1.selected] == ["motion_2"]
    assert any(a["source_key"] == "motion_1" and a["decision"] == "suppressed_cooldown" for a in r1.audit)


def test_accept_6_episode_close_reopen_and_cross_fps_determinism() -> None:
    for step_ms in (500, 200):  # 2 FPS and 5 FPS
        branch = MotionTrajectoryTrigger(min_samples=3, max_gap_ms=1500, close_missing_frames=2, pad_cells=1)
        blank = np.zeros((180, 240, 3), dtype=np.uint8)
        branch.evaluate(_loaded(0, blank, step_ms=step_ms))
        starts: list[str] = []
        # First car passes for 4 frames across static background
        for i in range(4):
            img = np.zeros((180, 240, 3), dtype=np.uint8)
            img[80:104, 15 + i * 20 : 39 + i * 20] = 240
            r = branch.evaluate(_loaded(1 + i, img, step_ms=step_ms))
            if r.triggered:
                starts.append(r.region_ids[0])
        # Quiet gap long enough to exceed BOTH close_missing_frames >= 2 AND max_gap_ms >= 1500ms
        quiet_frames = max(3, (2000 // step_ms) + 2)
        closed_seen = False
        for k in range(quiet_frames):
            r = branch.evaluate(_loaded(5 + k, blank, step_ms=step_ms))
            if r.metadata.get("closed_episodes"):
                closed_seen = True
        assert closed_seen
        # Second car appears at same region -> must open a brand-new episode and trigger again
        base_idx = 5 + quiet_frames
        for j in range(4):
            img = np.zeros((180, 240, 3), dtype=np.uint8)
            img[80:104, 15 + j * 20 : 39 + j * 20] = 240
            r = branch.evaluate(_loaded(base_idx + j, img, step_ms=step_ms))
            if r.triggered:
                starts.append(r.region_ids[0])
        assert len(starts) == 2
        assert starts[0] != starts[1]


def test_accept_7_unified_heartbeat_and_displacement_throttler() -> None:
    # Fast moving target triggers BOTH displacement >= 0.25 AND heartbeat within 10 frames at 2 FPS.
    # Unified throttler must cap total emits to <= 2 (start + at most 1 update) and reset both baselines.
    branch = MotionTrajectoryTrigger(
        min_samples=3,
        episode_update_min_ms=3500,
        episode_update_min_frames=4,
        episode_heartbeat_ms=4000,
        episode_displacement_threshold=0.25,
    )
    emits = []
    for idx in range(10):
        img = np.zeros((200, 320, 3), dtype=np.uint8)
        x = 8 + idx * 28
        img[80:110, x : x + 26] = 245
        r = branch.evaluate(_loaded(idx, img, step_ms=500))
        if r.triggered:
            emits.append((idx, r.metadata["per_region_metrics"][r.region_ids[0]]["episode_action"]))
    assert 1 <= len(emits) <= 2
    assert emits[0][1] == "start"
    if len(emits) == 2:
        assert emits[1][1] == "update"


def test_accept_8_visibility_dark_glare_blur_and_non_blocking_diagnostics() -> None:
    from ava_core.perception import assess_optical_quality

    # 1. Pitch-black low-contrast frame -> unobservable_dark_fraction >= 0.8 & unknowns populated, NEVER blocks trigger
    dark = np.full((240, 320, 3), 5, dtype=np.uint8)
    q_dark = assess_optical_quality(dark)
    assert q_dark["unobservable_dark_fraction"] >= 0.80
    assert q_dark["observation_status"] == "unobservable"
    assert "low_light_unobservable" in q_dark["flags"]

    box = NormalizedBox(x1=0.3, y1=0.3, x2=0.5, y2=0.5, region_id="dark_hit")
    fusion = FusionTrigger(
        profile=SceneProfile.UI_STATEFUL,
        branches={"hybrid_attention_v1": _SequenceStub("hybrid_attention_v1", [TriggerResult(True, 0.25, region=box, regions=[box])])},
    )
    run_dark = ReplayRunner(policy=fusion, clock=FakeClock(0)).run(_MemorySource([_loaded(0, dark)]))
    assert len(run_dark.functional.packets) == 1  # read-only diagnostic NEVER suppresses branch
    assert "low_light_unobservable" in run_dark.functional.packets[0].unknowns

    # 2. Clipped highlights + wide bright bloom -> optical_glare_or_blur_degraded
    glare = np.full((240, 320, 3), 60, dtype=np.uint8)
    glare[40:180, 40:280] = 215  # wide bloom halo
    glare[70:140, 90:230] = 255  # clipped highlights
    q_glare = assess_optical_quality(glare)
    assert q_glare["highlight_clipped_fraction"] >= 0.05
    assert "optical_glare_or_blur_degraded" in q_glare["flags"]

    # 3. Sharp solid-color wall -> low blur_indicator_confidence (NOT falsely labeled blurry!)
    wall = np.full((240, 320, 3), 140, dtype=np.uint8)
    q_wall = assess_optical_quality(wall)
    assert q_wall["blur_indicator"] is None
    assert q_wall["blur_indicator_confidence"] < 0.10
    assert q_wall["observation_status"] == "nominal"

    # 4. Crisp textured scene -> nominal
    rng = np.random.default_rng(7)
    crisp = rng.integers(40, 210, size=(240, 320, 3), dtype=np.uint8)
    q_crisp = assess_optical_quality(crisp)
    assert q_crisp["observation_status"] == "nominal"
    assert q_crisp["flags"] == []



