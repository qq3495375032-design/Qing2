"""Unit & replay tests for AdaptiveAttentionTrigger and foveated global+ROI export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ava_core.clock import FakeClock
from ava_core.contracts import Frame
from ava_core.eval import evaluate_replay, load_annotation_bundle
from ava_core.perception import AdaptiveAttentionTrigger
from ava_core.replay import ReplayRunner
from ava_core.sources import ImageSequenceSource, LoadedFrame

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def _make_loaded(idx: int, arr: np.ndarray) -> LoadedFrame:
    h, w = arr.shape[:2]
    return LoadedFrame(
        frame=Frame(
            frame_id=f"syn:f{idx:06d}",
            recording_id="syn_att",
            source_id="unit",
            domain="game_screen",
            source_frame_index=idx,
            timestamp_relative_ms=idx * 250,
            width=w,
            height=h,
            image_ref=f"f{idx}.png",
            image_sha256=f"h{idx}",
        ),
        image=arr,
    )


def test_adaptive_attention_suppresses_transient_vfx_and_focuses_persistent_change() -> None:
    policy = AdaptiveAttentionTrigger(min_persist_frames=2, cooldown_ms=200)
    base = np.full((120, 200, 3), 40, dtype=np.uint8)
    assert not policy.evaluate(_make_loaded(0, base)).triggered

    # 1-frame transient VFX flash in center -> MUST NOT trigger
    vfx = base.copy()
    vfx[40:70, 80:120] = 240
    assert not policy.evaluate(_make_loaded(1, vfx)).triggered
    # Reverts immediately -> increments flicker heat map, still no trigger
    assert not policy.evaluate(_make_loaded(2, base)).triggered

    # Persistent state change in bottom-right corner across 2 consecutive frames -> triggers with tight ROI!
    changed = base.copy()
    changed[80:115, 140:195] = [230, 180, 50]
    assert not policy.evaluate(_make_loaded(3, changed)).triggered
    res = policy.evaluate(_make_loaded(4, changed))
    assert res.triggered
    assert not res.is_global_shift
    assert len(res.regions) >= 1
    # Focus ROI should be localized in bottom-right, NOT covering top-left
    box = res.regions[0]
    assert box.x1 >= 0.55 and box.y1 >= 0.50


def test_adaptive_attention_fast_path_on_global_layout_shift() -> None:
    policy = AdaptiveAttentionTrigger(min_persist_frames=3, global_shift_fraction=0.35)
    base = np.full((120, 200, 3), 30, dtype=np.uint8)
    policy.evaluate(_make_loaded(0, base))

    # Sudden full-screen overlay / map with structured blocks -> triggers on FIRST frame!
    overlay = np.full((120, 200, 3), 30, dtype=np.uint8)
    overlay[10:110, 10:100] = [220, 210, 190]
    overlay[10:110, 100:190] = [60, 120, 200]
    res = policy.evaluate(_make_loaded(1, overlay))
    assert res.triggered
    assert res.is_global_shift is True
    assert res.event_type == "global_layout_shift"


def test_adaptive_attention_foveated_crops_on_both_golden_fixtures(tmp_path: Path) -> None:
    # 1. Game screen fixture: suppresses transient hover, hits all 3 events with foveated crops
    g_src = ImageSequenceSource(FIXTURES / "game_screen_demo" / "manifest.json")
    g_bundle = load_annotation_bundle(FIXTURES / "game_screen_demo" / "annotations.json")
    g_out = tmp_path / "game_fov"
    g_run = ReplayRunner(
        policy=AdaptiveAttentionTrigger(),
        clock=FakeClock(0),
        save_foveated_crops=True,
        foveated_global_width=80,
    ).run(g_src, out_dir=g_out)
    g_rep = evaluate_replay(g_run, g_bundle)
    assert g_rep.functional.tp == 3
    assert g_rep.functional.fn == 0
    assert g_rep.functional.fp == 0
    assert (g_out / "foveated").exists()
    assert all(p.global_context_ref.startswith("foveated/") for p in g_run.functional.packets)

    # 2. Real video fixture: ignores sustained lighting flicker and catches both placed objects
    v_src = ImageSequenceSource(FIXTURES / "real_video_demo" / "manifest.json")
    v_bundle = load_annotation_bundle(FIXTURES / "real_video_demo" / "annotations.json")
    v_run = ReplayRunner(policy=AdaptiveAttentionTrigger(), clock=FakeClock(0)).run(v_src)
    v_rep = evaluate_replay(v_run, v_bundle)
    assert v_rep.functional.tp == 2
    assert v_rep.functional.fn == 0
    assert v_rep.functional.fp == 0
