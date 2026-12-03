"""Dedicated scenario tests for hybrid_attention_v1 and ROI union pixel ratio calculation."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ava_core.clock import FakeClock
from ava_core.contracts import Frame, NormalizedBox
from ava_core.eval import evaluate_replay, load_annotation_bundle
from ava_core.perception import HybridAttentionV1Trigger, TriggerResult
from ava_core.replay import ReplayRunner
from ava_core.sources import ImageSequenceSource, LoadedFrame

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
W, H = 200, 120


def _frame(idx: int, arr: np.ndarray, step_ms: int = 250) -> LoadedFrame:
    return LoadedFrame(
        frame=Frame(
            frame_id=f"hyb:f{idx:06d}",
            recording_id="hyb_test",
            source_id="unit",
            domain="game_screen",
            source_frame_index=idx,
            timestamp_relative_ms=idx * step_ms,
            width=arr.shape[1],
            height=arr.shape[0],
            image_ref=f"f{idx}.png",
            image_sha256=f"h{idx}",
        ),
        image=arr,
    )


def _base_board() -> np.ndarray:
    arr = np.full((H, W, 3), [25, 30, 42], dtype=np.uint8)
    # 4 cards along bottom + enemy intent box on right
    for i in range(4):
        arr[84:116, 30 + i * 34 : 58 + i * 34] = [180, 170, 150]
    arr[20:42, 140:176] = [70, 140, 210]  # blue shield intent
    return arr


def test_consecutive_card_plays_produce_distinct_events() -> None:
    """Scenario 1: Playing two cards back-to-back produces 2 distinct settled triggers."""
    policy = HybridAttentionV1Trigger()
    b0 = _base_board()
    b1 = b0.copy()
    b1[84:116, 30:58] = [25, 30, 42]  # card 0 removed
    b1[46:76, 130:182] = [190, 70, 60]  # enemy damaged

    b2 = b1.copy()
    b2[84:116, 64:92] = [25, 30, 42]  # card 1 removed
    b2[46:76, 130:182] = [235, 190, 50]  # enemy damaged again

    seq = [b0, b1, b1, b2, b2]  # step_ms=500 -> 0, 500, 1000, 1500, 2000
    triggers = [
        idx for idx, img in enumerate(seq) if policy.evaluate(_frame(idx, img, step_ms=500)).triggered
    ]
    assert len(triggers) == 2
    assert triggers[0] == 2
    assert triggers[1] == 4


def test_single_action_multi_stage_animation_collapses_into_one_event() -> None:
    """Scenario 2: A single action with multi-frame flying VFX triggers once after settling."""
    policy = HybridAttentionV1Trigger(max_wait_frames=5)
    b0 = _base_board()
    anim1 = b0.copy()
    anim1[45:75, 40:95] = [250, 200, 60]  # stage 1 slash left
    anim2 = b0.copy()
    anim2[45:75, 95:155] = [250, 120, 40]  # stage 2 slash right
    settled = b0.copy()
    settled[84:116, 30:58] = [25, 30, 42]  # card gone
    settled[45:75, 135:180] = [180, 65, 65]  # final enemy damage state

    seq = [b0, anim1, anim2, settled, settled, settled]
    triggers = [
        idx for idx, img in enumerate(seq) if policy.evaluate(_frame(idx, img, step_ms=300)).triggered
    ]
    assert len(triggers) == 1
    assert triggers[0] == 4  # triggers right after settled stabilizes


def test_end_turn_then_rapid_draw_pile_open_and_close_use_fast_path() -> None:
    """Scenarios 3 & 4: Rapid draw pile overlay open & close MUST trigger immediately without miss."""
    policy = HybridAttentionV1Trigger()
    board = _base_board()
    overlay = np.full((H, W, 3), [18, 20, 26], dtype=np.uint8)
    for r in range(2):
        for c in range(4):
            overlay[16 + r * 48 : 56 + r * 48, 16 + c * 44 : 52 + c * 44] = [215, 195, 165]

    assert not policy.evaluate(_frame(0, board, step_ms=500)).triggered
    r_open = policy.evaluate(_frame(1, overlay, step_ms=500))
    assert r_open.triggered and r_open.is_global_shift is True
    r_close = policy.evaluate(_frame(2, board, step_ms=500))
    assert r_close.triggered and r_close.is_global_shift is True


def test_enemy_intent_change_triggers_tight_localized_roi() -> None:
    """Scenario 5: Localized enemy intent switch emits a focused ROI on the upper-right."""
    policy = HybridAttentionV1Trigger(min_changed_blocks=3)
    b0 = _base_board()
    b1 = b0.copy()
    b1[16:48, 136:184] = [240, 45, 45]  # enemy intent turns bright red attack

    assert not policy.evaluate(_frame(0, b0, step_ms=500)).triggered
    assert not policy.evaluate(_frame(1, b1, step_ms=500)).triggered
    res = policy.evaluate(_frame(2, b1, step_ms=500))
    assert res.triggered
    assert not res.is_global_shift
    assert len(res.regions) == 1
    assert res.regions[0].x1 >= 0.55 and res.regions[0].y2 <= 0.65


def test_map_and_reward_screen_transitions_trigger_immediately() -> None:
    """Scenario 6: Victory rewards modal -> map transition both trigger on fast path."""
    policy = HybridAttentionV1Trigger()
    board = _base_board()
    rewards = np.full((H, W, 3), [15, 18, 24], dtype=np.uint8)
    rewards[15:105, 55:145] = [65, 135, 165]
    map_screen = np.full((H, W, 3), [195, 185, 198], dtype=np.uint8)
    map_screen[:, 0:30] = [20, 20, 25]
    map_screen[:, 170:200] = [20, 20, 25]

    policy.evaluate(_frame(0, board, step_ms=500))
    r1 = policy.evaluate(_frame(1, rewards, step_ms=500))
    r2 = policy.evaluate(_frame(2, map_screen, step_ms=500))
    assert r1.triggered and r1.is_global_shift
    assert r2.triggered and r2.is_global_shift


def test_runner_roi_union_pixel_ratio_avoids_overlap_double_counting() -> None:
    """GPT review fix: overlapping ROIs must use boolean union area, not raw area sum."""

    class _OverlapPolicy:
        policy_id = "overlap_stub"

        def config_dict(self) -> dict:
            return {"policy_id": self.policy_id}

        def reset(self) -> None:
            pass

        def evaluate(self, loaded: LoadedFrame, attention=None) -> TriggerResult:
            # Two 50%x100% boxes overlapping by 50% (union = 0.75 of frame, raw sum = 1.00)
            b1 = NormalizedBox(x1=0.0, y1=0.0, x2=0.5, y2=1.0, region_id="r0")
            b2 = NormalizedBox(x1=0.25, y1=0.0, x2=0.75, y2=1.0, region_id="r1")
            return TriggerResult(
                triggered=True,
                change_score=0.5,
                event_type="test_overlap",
                reason="overlap",
                region=NormalizedBox(x1=0.0, y1=0.0, x2=0.75, y2=1.0),
                regions=[b1, b2],
            )

    class _OneFrameSource:
        recording_id = "rec_overlap"
        duration_ms = 500

        def frames(self) -> Iterator[LoadedFrame]:
            yield _frame(0, np.zeros((100, 200, 3), dtype=np.uint8))

    res = ReplayRunner(policy=_OverlapPolicy(), clock=FakeClock(0), foveated_global_width=50).run(
        _OneFrameSource()
    )
    ctx = res.functional.packets[0].task_context
    assert ctx["roi_union_pixel_ratio"] == 0.75
    assert ctx["roi_raw_sum_pixel_ratio"] == 1.0
    # thumb = 50x25 = 1250 px (0.0625 of 20000); union ROI = 0.75 -> total 0.8125 (NOT 1.0625!)
    assert abs(ctx["foveated_pixel_ratio"] - 0.8125) < 1e-4


def test_hybrid_attention_passes_both_golden_fixtures() -> None:
    g_src = ImageSequenceSource(FIXTURES / "game_screen_demo" / "manifest.json")
    g_bundle = load_annotation_bundle(FIXTURES / "game_screen_demo" / "annotations.json")
    g_rep = evaluate_replay(
        ReplayRunner(policy=HybridAttentionV1Trigger(), clock=FakeClock(0)).run(g_src), g_bundle
    )
    assert g_rep.functional.tp == 3
    assert g_rep.functional.fn == 0
    assert g_rep.functional.fp == 0

    v_src = ImageSequenceSource(FIXTURES / "real_video_demo" / "manifest.json")
    v_bundle = load_annotation_bundle(FIXTURES / "real_video_demo" / "annotations.json")
    v_rep = evaluate_replay(
        ReplayRunner(policy=HybridAttentionV1Trigger(), clock=FakeClock(0)).run(v_src), v_bundle
    )
    assert v_rep.functional.tp == 2
    assert v_rep.functional.fn == 0
    assert v_rep.functional.fp == 0
