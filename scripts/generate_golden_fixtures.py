"""Deterministic generator for built-in dual-domain lossless PNG golden fixtures.

Generates copyright-free, tiny, reproducible test clips committed in `fixtures/`
so Codex and local pytest can verify deterministic replay offline without raw MP4s.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ava_core import SCHEMA_VERSION
from ava_core.contracts.models import (
    Annotation,
    DatasetAnnotationBundle,
    ManifestFrameEntry,
    NormalizedBox,
    ProviderResponse,
    RecordingManifest,
    SpatialMatchRule,
    UsageMetadata,
)
from ava_core.hashing import sha256_bytes, sha256_file
from ava_core.providers.manual_handoff import DEFAULT_MANUAL_PROMPT
from ava_core.providers.recorded_provider import CassetteBundle, CassetteEntry

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "fixtures"
W, H = 160, 90
STEP_MS = 250


def _save_png(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    img.save(path, format="PNG", optimize=False)
    return sha256_file(path)


def generate_game_screen_demo() -> None:
    out_dir = FIXTURES_DIR / "game_screen_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    recording_id = "rec_game_screen_demo_001"

    def make_base() -> np.ndarray:
        canvas = np.full((H, W, 3), [24, 28, 38], dtype=np.uint8)
        # Top HUD bar
        canvas[0:10, :] = [40, 46, 62]
        # Player HP bar (green) & energy orb (amber)
        canvas[2:8, 6:46] = [46, 170, 95]
        canvas[58:72, 8:22] = [225, 165, 40]
        # Enemy sprite + intent box (blue shield initially)
        canvas[22:50, 108:142] = [90, 82, 110]
        canvas[12:22, 116:134] = [60, 145, 220]
        # Four hand cards along bottom
        for i in range(4):
            x0 = 32 + i * 28
            canvas[64:86, x0 : x0 + 22] = [185, 175, 155]
        return canvas

    frames_entries: list[ManifestFrameEntry] = []
    for idx in range(24):
        arr = make_base()
        # Transient hover shimmer on frame 4 ONLY (reverts at frame 5)
        if idx == 4:
            arr[54:86, 32:54] = [245, 235, 190]
            arr[14:52, 24:64] = [210, 200, 150]

        # Event 1 (frames 7..12): Card 1 played -> card removed, enemy damaged, energy spent
        if idx >= 7:
            arr[64:86, 32:54] = [24, 28, 38]  # card 0 gone
            arr[22:50, 108:142] = [175, 65, 65]  # enemy flash/damaged state
            arr[58:72, 8:22] = [90, 80, 60]  # energy reduced
            if idx == 7:
                # brief attack slash animation on transition frame 7
                arr[28:46, 56:106] = [250, 210, 90]

        # Event 2 (frames 13..18): Enemy intent switches to heavy red attack + buff banner
        if idx >= 13:
            arr[12:26, 100:146] = [235, 55, 55]  # large red intent warning
            arr[22:50, 108:142] = [135, 45, 65]
            arr[2:8, 6:34] = [210, 85, 60]  # player took damage
            arr[2:8, 34:46] = [40, 46, 62]

        # Event 3 (frames 19..23): New turn — fresh colorful hand drawn + full energy
        if idx >= 19:
            arr[58:72, 8:22] = [245, 190, 45]
            card_colors = [
                [220, 110, 75],
                [75, 175, 220],
                [130, 210, 115],
                [215, 180, 95],
            ]
            for i, col in enumerate(card_colors):
                x0 = 32 + i * 28
                arr[60:86, x0 : x0 + 22] = col

        fname = f"frame_{idx:04d}.png"
        sha = _save_png(out_dir / fname, arr)
        frames_entries.append(
            ManifestFrameEntry(
                source_frame_index=idx,
                timestamp_relative_ms=idx * STEP_MS,
                file_name=fname,
                width=W,
                height=H,
                image_sha256=sha,
                pixel_format="RGB",
            )
        )

    manifest = RecordingManifest(
        recording_id=recording_id,
        domain="game_screen",
        source_id="synthetic_sts2_demo",
        decoder_name_version="synthetic_png_generator_v1",
        sampling_rule="fixed_250ms_step",
        color_conversion="RGB",
        duration_ms=23 * STEP_MS,
        frames=frames_entries,
    )
    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    bundle = DatasetAnnotationBundle(
        dataset_id="ava_golden_game_screen",
        dataset_version="0.2.0",
        recording_id=recording_id,
        domain="game_screen",
        annotation_coverage="exhaustive",
        temporal_tolerance_ms=500,
        spatial_match_rule=SpatialMatchRule(mode="none", threshold=0.1),
        merge_gap_ms=300,
        merge_gap_scope="annotation_protocol_only",
        annotations=[
            Annotation(
                annotation_id="gs_neg_hover_01",
                recording_id=recording_id,
                domain="game_screen",
                annotator_source="synthetic_gt_v1",
                frame_start=4,
                frame_end=5,
                timestamp_start_ms=4 * STEP_MS,
                timestamp_end_ms=5 * STEP_MS,
                event_type="transient_hover_noise",
                expected_detection=False,
                importance="low",
                ground_truth_summary="Transient card hover highlight that immediately reverts.",
            ),
            Annotation(
                annotation_id="gs_pos_card_play_01",
                recording_id=recording_id,
                domain="game_screen",
                annotator_source="synthetic_gt_v1",
                frame_start=7,
                frame_end=9,
                timestamp_start_ms=7 * STEP_MS,
                timestamp_end_ms=9 * STEP_MS,
                event_type="card_played_state_change",
                expected_detection=True,
                importance="high",
                ground_truth_summary="Player plays first card; enemy damaged and energy drops.",
            ),
            Annotation(
                annotation_id="gs_neg_idle_02",
                recording_id=recording_id,
                domain="game_screen",
                annotator_source="synthetic_gt_v1",
                frame_start=10,
                frame_end=12,
                timestamp_start_ms=10 * STEP_MS,
                timestamp_end_ms=12 * STEP_MS,
                event_type="silent_window",
                expected_detection=False,
                importance="low",
                ground_truth_summary="Static board between actions.",
            ),
            Annotation(
                annotation_id="gs_pos_intent_02",
                recording_id=recording_id,
                domain="game_screen",
                annotator_source="synthetic_gt_v1",
                frame_start=13,
                frame_end=15,
                timestamp_start_ms=13 * STEP_MS,
                timestamp_end_ms=15 * STEP_MS,
                event_type="enemy_intent_change",
                expected_detection=True,
                importance="critical",
                ground_truth_summary="Enemy switches intent to heavy attack and player HP drops.",
            ),
            Annotation(
                annotation_id="gs_pos_new_turn_03",
                recording_id=recording_id,
                domain="game_screen",
                annotator_source="synthetic_gt_v1",
                frame_start=19,
                frame_end=21,
                timestamp_start_ms=19 * STEP_MS,
                timestamp_end_ms=21 * STEP_MS,
                event_type="new_turn_hand_draw",
                expected_detection=True,
                importance="high",
                ground_truth_summary="New turn begins with fresh hand drawn and energy refilled.",
            ),
        ],
    )
    (out_dir / "annotations.json").write_text(bundle.model_dump_json(indent=2), encoding="utf-8")


def generate_real_video_demo() -> None:
    out_dir = FIXTURES_DIR / "real_video_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    recording_id = "rec_real_video_demo_001"
    rng = np.random.default_rng(seed=42)

    # Textured warm wooden tabletop base
    base = np.zeros((H, W, 3), dtype=np.int16)
    for y in range(H):
        grain = int(6 * np.sin(y * 0.35))
        base[y, :, 0] = 128 + grain
        base[y, :, 1] = 104 + grain
        base[y, :, 2] = 82 + grain
    # Stationary ceramic mug on top-left
    base[16:40, 14:36] = [195, 198, 205]

    frames_entries: list[ManifestFrameEntry] = []
    # Sustained ~1s global lighting/auto-exposure shifts (frames 1..4, 10..13, 20..23)
    flicker_offsets = {
        1: 24,
        2: 24,
        3: 24,
        4: 24,
        10: -22,
        11: -22,
        12: -22,
        13: -22,
        20: 22,
        21: 22,
        22: 22,
        23: 22,
    }

    for idx in range(24):
        frame = base.copy()
        # Event 1 (frames 6+): bright blue notebook placed on right tabletop
        if idx >= 6:
            frame[20:54, 100:144] = [45, 125, 225]
            frame[24:50, 106:138] = [235, 238, 242]

        # Event 2 (frames 15+): dark tool box placed on lower-center tabletop
        if idx >= 15:
            frame[54:82, 46:92] = [32, 36, 42]
            frame[60:66, 56:82] = [220, 175, 50]

        # Global ambient lighting flicker (uniform shift) + sensor noise
        frame += flicker_offsets.get(idx, 0)
        sensor_noise = rng.integers(-3, 4, size=(H, W, 3), dtype=np.int16)
        frame = np.clip(frame + sensor_noise, 0, 255).astype(np.uint8)

        fname = f"frame_{idx:04d}.png"
        sha = _save_png(out_dir / fname, frame)
        frames_entries.append(
            ManifestFrameEntry(
                source_frame_index=idx,
                timestamp_relative_ms=idx * STEP_MS,
                file_name=fname,
                width=W,
                height=H,
                image_sha256=sha,
                pixel_format="RGB",
            )
        )

    manifest = RecordingManifest(
        recording_id=recording_id,
        domain="real_video",
        source_id="synthetic_tabletop_camera",
        decoder_name_version="synthetic_png_generator_v1",
        sampling_rule="fixed_250ms_step",
        color_conversion="RGB",
        duration_ms=23 * STEP_MS,
        frames=frames_entries,
    )
    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    bundle = DatasetAnnotationBundle(
        dataset_id="ava_golden_real_video",
        dataset_version="0.2.0",
        recording_id=recording_id,
        domain="real_video",
        annotation_coverage="exhaustive",
        temporal_tolerance_ms=500,
        spatial_match_rule=SpatialMatchRule(mode="iou", threshold=0.25),
        merge_gap_ms=300,
        merge_gap_scope="annotation_protocol_only",
        annotations=[
            Annotation(
                annotation_id="rv_neg_flicker_01",
                recording_id=recording_id,
                domain="real_video",
                annotator_source="synthetic_gt_v1",
                frame_start=1,
                frame_end=4,
                timestamp_start_ms=1 * STEP_MS,
                timestamp_end_ms=4 * STEP_MS,
                event_type="global_lighting_flicker",
                expected_detection=False,
                importance="low",
                ground_truth_summary="Sustained 1s global exposure/lighting shift without object motion.",
            ),
            Annotation(
                annotation_id="rv_pos_notebook_01",
                recording_id=recording_id,
                domain="real_video",
                annotator_source="synthetic_gt_v1",
                frame_start=6,
                frame_end=7,
                timestamp_start_ms=6 * STEP_MS,
                timestamp_end_ms=7 * STEP_MS,
                event_type="object_placed",
                region=NormalizedBox(x1=100 / W, y1=20 / H, x2=144 / W, y2=54 / H),
                expected_detection=True,
                importance="high",
                ground_truth_summary="Notebook placed on right side of desk.",
            ),
            Annotation(
                annotation_id="rv_neg_flicker_02",
                recording_id=recording_id,
                domain="real_video",
                annotator_source="synthetic_gt_v1",
                frame_start=10,
                frame_end=13,
                timestamp_start_ms=10 * STEP_MS,
                timestamp_end_ms=13 * STEP_MS,
                event_type="global_lighting_flicker",
                expected_detection=False,
                importance="low",
                ground_truth_summary="Sustained 1s global dimming with stationary objects.",
            ),
            Annotation(
                annotation_id="rv_pos_toolbox_02",
                recording_id=recording_id,
                domain="real_video",
                annotator_source="synthetic_gt_v1",
                frame_start=15,
                frame_end=16,
                timestamp_start_ms=15 * STEP_MS,
                timestamp_end_ms=16 * STEP_MS,
                event_type="object_placed",
                region=NormalizedBox(x1=46 / W, y1=54 / H, x2=92 / W, y2=82 / H),
                expected_detection=True,
                importance="high",
                ground_truth_summary="Dark toolbox placed on lower-center desk.",
            ),
            Annotation(
                annotation_id="rv_neg_flicker_03",
                recording_id=recording_id,
                domain="real_video",
                annotator_source="synthetic_gt_v1",
                frame_start=20,
                frame_end=23,
                timestamp_start_ms=20 * STEP_MS,
                timestamp_end_ms=23 * STEP_MS,
                event_type="global_lighting_flicker",
                expected_detection=False,
                importance="low",
                ground_truth_summary="Sustained 1s global brightening near end of clip.",
            ),
        ],
    )
    (out_dir / "annotations.json").write_text(bundle.model_dump_json(indent=2), encoding="utf-8")


def generate_sample_cassette() -> None:
    out_dir = FIXTURES_DIR / "cassettes"
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_hash = sha256_bytes(DEFAULT_MANUAL_PROMPT.encode("utf-8"))

    bundle = CassetteBundle(
        cassette_id="golden_sample_cassette_v1",
        schema_version=SCHEMA_VERSION,
        provider_id="recorded_manual_subscription",
        model_id="gemini-pro-manual-sample",
        entries=[
            CassetteEntry(
                match_request_id="req:rec_game_screen_demo_001:pkt000001",
                match_prompt_hash=prompt_hash,
                match_input_refs=["frame_0009.png"],
                response=ProviderResponse(
                    provider_id="recorded_manual_subscription",
                    model_id="gemini-pro-manual-sample",
                    request_id="req:rec_game_screen_demo_001:pkt000001",
                    schema_version=SCHEMA_VERSION,
                    prompt_hash=prompt_hash,
                    input_refs=["frame_0009.png"],
                    output_text="First card removed from hand and enemy changed color.",
                    output_structured={
                        "observed_facts": ["card_slot_0_empty", "energy_orb_dimmed"],
                        "inferred_state": {"turn_action": "attack_played"},
                        "unknowns": ["exact_damage_number"],
                    },
                    usage_metadata=UsageMetadata(estimated_cost_usd=0.0, notes="recorded_fixture"),
                    is_recorded_replay=True,
                ),
            )
        ],
    )
    (out_dir / "sample_cassette.json").write_text(
        json.dumps(bundle.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    generate_game_screen_demo()
    generate_real_video_demo()
    generate_sample_cassette()
    print("Generated golden fixtures under:", FIXTURES_DIR)
