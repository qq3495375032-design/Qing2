"""Deterministic headless replay and dual-domain evaluation regression tests."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from ava_core.cli import main as cli_main
from ava_core.clock import FakeClock
from ava_core.eval import evaluate_replay, load_annotation_bundle
from ava_core.perception import (
    FixedIntervalTrigger,
    NoiseTolerantMotionTrigger,
    PixelDiffStabilityTrigger,
)
from ava_core.providers import MockProvider, RecordedProvider
from ava_core.replay import ReplayRunner
from ava_core.sources import ImageSequenceSource

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
GAME_MANIFEST = FIXTURES / "game_screen_demo" / "manifest.json"
GAME_ANNOTATIONS = FIXTURES / "game_screen_demo" / "annotations.json"
VIDEO_MANIFEST = FIXTURES / "real_video_demo" / "manifest.json"
VIDEO_ANNOTATIONS = FIXTURES / "real_video_demo" / "annotations.json"
SAMPLE_CASSETTE = FIXTURES / "cassettes" / "sample_cassette.json"


def test_functional_determinism_identical_across_repeated_runs(tmp_path: Path) -> None:
    source = ImageSequenceSource(GAME_MANIFEST)
    bundle = load_annotation_bundle(GAME_ANNOTATIONS)

    r1 = ReplayRunner(policy=PixelDiffStabilityTrigger(), clock=FakeClock(0), seed=7).run(
        source, run_id="run_a", out_dir=tmp_path / "run_a"
    )
    r2 = ReplayRunner(policy=PixelDiffStabilityTrigger(), clock=FakeClock(0), seed=7).run(
        source, run_id="run_b", out_dir=tmp_path / "run_b"
    )

    rep1 = evaluate_replay(r1, bundle)
    rep2 = evaluate_replay(r2, bundle)

    # Functional outputs MUST be bit-for-bit identical across runs
    assert r1.functional.events == r2.functional.events
    assert r1.functional.packets == r2.functional.packets
    assert r1.functional.config_hash == r2.functional.config_hash
    assert rep1.functional == rep2.functional

    # Trace artifacts (JSONL + SQLite) exist and match count
    jsonl_lines = (tmp_path / "run_a" / "trace.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == r1.trace_count == 24
    conn = sqlite3.connect(str(tmp_path / "run_a" / "trace.sqlite"))
    try:
        db_count = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
        assert db_count == 24
    finally:
        conn.close()


def test_game_screen_pixel_diff_suppresses_transient_hover_and_hits_all_events() -> None:
    source = ImageSequenceSource(GAME_MANIFEST)
    bundle = load_annotation_bundle(GAME_ANNOTATIONS)

    run = ReplayRunner(policy=PixelDiffStabilityTrigger(), clock=FakeClock(0)).run(source)
    report = evaluate_replay(run, bundle)

    assert report.functional.tp == 3
    assert report.functional.fn == 0
    assert report.functional.fp == 0
    assert report.functional.recall == 1.0
    assert report.functional.precision == 1.0
    assert report.functional.trigger_compression_ratio > 0.8


def test_real_video_noise_tolerant_outperforms_pixel_diff_under_lighting_flicker() -> None:
    source = ImageSequenceSource(VIDEO_MANIFEST)
    bundle = load_annotation_bundle(VIDEO_ANNOTATIONS)

    naive_run = ReplayRunner(policy=PixelDiffStabilityTrigger(), clock=FakeClock(0)).run(source)
    naive_report = evaluate_replay(naive_run, bundle)

    robust_run = ReplayRunner(policy=NoiseTolerantMotionTrigger(), clock=FakeClock(0)).run(source)
    robust_report = evaluate_replay(robust_run, bundle)

    # Robust illumination-normalized motion trigger cleanly catches both placed objects with 0 FP
    assert robust_report.functional.tp == 2
    assert robust_report.functional.fn == 0
    assert robust_report.functional.fp == 0
    assert robust_report.functional.f1 == 1.0

    # Naive pixel diff suffers false positives from global lighting flicker
    assert naive_report.functional.fp > robust_report.functional.fp


def test_image_sequence_source_detects_tampered_frame_hash(tmp_path: Path) -> None:
    # Copy manifest and mutate one frame hash
    raw = json.loads(GAME_MANIFEST.read_text(encoding="utf-8"))
    raw["frames"][0]["image_sha256"] = "0" * 64
    bad_manifest = tmp_path / "manifest.json"
    bad_manifest.write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / raw["frames"][0]["file_name"]).write_bytes(
        (GAME_MANIFEST.parent / raw["frames"][0]["file_name"]).read_bytes()
    )

    src = ImageSequenceSource(bad_manifest, verify_hashes=True)
    with pytest.raises(ValueError, match="hash mismatch"):
        list(src.frames())


def test_replay_with_mock_and_recorded_providers() -> None:
    source = ImageSequenceSource(GAME_MANIFEST)

    mock_run = ReplayRunner(
        policy=FixedIntervalTrigger(interval_ms=2000),
        clock=FakeClock(0),
        provider=MockProvider(),
    ).run(source)
    assert len(mock_run.functional.provider_responses) == len(mock_run.functional.packets)
    assert all(r.error is None for r in mock_run.functional.provider_responses)

    rec_run = ReplayRunner(
        policy=PixelDiffStabilityTrigger(),
        clock=FakeClock(0),
        provider=RecordedProvider(SAMPLE_CASSETTE),
    ).run(source)
    assert len(rec_run.functional.provider_responses) == 3
    assert rec_run.functional.provider_responses[0].error is None
    assert rec_run.functional.provider_responses[0].is_recorded_replay is True
    # Subsequent packets not in the single-entry sample cassette return clean cassette_miss
    assert rec_run.functional.provider_responses[1].error is not None
    assert rec_run.functional.provider_responses[1].error.code == "cassette_miss"


def test_cli_compare_and_schemas_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "compare_out"
    rc = cli_main(
        [
            "compare",
            "--manifest",
            str(GAME_MANIFEST),
            "--annotations",
            str(GAME_ANNOTATIONS),
            "--policies",
            "fixed,pixel_diff,noise_tolerant",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "comparison.md").exists()
    assert (out_dir / "comparison.json").exists()
    stdout = capsys.readouterr().out
    assert "Functional Determinism Metrics" in stdout
    assert "Performance Measurements" in stdout

    schema_dir = tmp_path / "schemas"
    rc2 = cli_main(["schemas", "--out", str(schema_dir)])
    assert rc2 == 0
    assert (schema_dir / "Frame.schema.json").exists()
    assert (schema_dir / "EvalReport.schema.json").exists()


def test_custom_syncable_clock_is_synced_without_inheriting_fake_clock() -> None:
    class CustomReplayClock:
        origin = "custom_replay_clock"

        def __init__(self) -> None:
            self.synced_timestamps: list[int] = []
            self._now = 0

        def now_ms(self) -> int:
            return self._now

        def sync_ms(self, timestamp_ms: int) -> int:
            self._now = timestamp_ms
            self.synced_timestamps.append(timestamp_ms)
            return self._now

    clock = CustomReplayClock()
    source = ImageSequenceSource(GAME_MANIFEST)
    ReplayRunner(policy=FixedIntervalTrigger(interval_ms=2000), clock=clock).run(source)
    assert len(clock.synced_timestamps) == 24
    assert clock.synced_timestamps[0] == 0
    assert clock.synced_timestamps[-1] == 5750
    assert clock.now_ms() == 5750
