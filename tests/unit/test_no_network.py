"""Runtime no-network regression guard proving ava_core makes zero outbound calls."""

from __future__ import annotations

import socket
import urllib.request
from pathlib import Path

import pytest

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


def test_core_replay_and_eval_make_zero_network_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _forbid_network(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("Outbound network call is strictly forbidden in ava_core headless tests")

    monkeypatch.setattr(socket.socket, "connect", _forbid_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _forbid_network)
    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    game_src = ImageSequenceSource(FIXTURES / "game_screen_demo" / "manifest.json")
    game_bundle = load_annotation_bundle(FIXTURES / "game_screen_demo" / "annotations.json")
    video_src = ImageSequenceSource(FIXTURES / "real_video_demo" / "manifest.json")
    video_bundle = load_annotation_bundle(FIXTURES / "real_video_demo" / "annotations.json")
    cassette = RecordedProvider(FIXTURES / "cassettes" / "sample_cassette.json")

    for policy, prov in [
        (FixedIntervalTrigger(), MockProvider()),
        (PixelDiffStabilityTrigger(), cassette),
    ]:
        res = ReplayRunner(policy=policy, clock=FakeClock(0), provider=prov).run(
            game_src, out_dir=tmp_path / policy.policy_id
        )
        rep = evaluate_replay(res, game_bundle)
        assert rep.functional.total_frames == 24

    res_v = ReplayRunner(policy=NoiseTolerantMotionTrigger(), clock=FakeClock(0)).run(video_src)
    rep_v = evaluate_replay(res_v, video_bundle)
    assert rep_v.functional.f1 == 1.0
