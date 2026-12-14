# AVA — Adaptive Vision Agent (v0.2 Phase 1)

> **Windows desktop research branch** · [AVA 5.14.4.2 使用说明](src/ava_platform/windows/ava_desktop/README.md) · [架构与历史实验](src/ava_platform/windows/ava_desktop/ARCHITECTURE.md) · Offline by default. Run the desktop app from its own directory.

AVA is a lightweight, headless, replayable visual-event and cognitive-architecture experiment platform. Its long-term path starts from computer screen captures (e.g., strategy games) and continuous real-world videos, gradually evolving toward persistent real-world visual cognition.

Full frozen specification: [`docs/SPEC_v0.2_FROZEN.md`](docs/SPEC_v0.2_FROZEN.md).

## Phase 1 Scope (Implemented)

- **OS-agnostic core (`ava_core`)**: Zero desktop/OS capture dependencies, runs headlessly on Linux/Windows.
- **7 frozen Pydantic v2 contracts**: `Frame`, `Event`, `AttentionDecision`, `EvidencePacket`, `ProviderRequest`/`ProviderResponse`, `TraceRecord`, `Annotation` (+ `DatasetAnnotationBundle`, `RecordingManifest`, `EvalReport`).
- **Deterministic Replay & Trace**: Normalized PNG sequence loader (`ImageSequenceSource` + `manifest.json`), `FakeClock`, JSONL & SQLite `TraceLogger`, explicit separation of functional determinism from wall-clock performance metrics.
- **Pluggable Perception & Triggers**: `PrivacyMask`, `StaticROI`, `FixedIntervalTrigger`, `PixelDiffStabilityTrigger`, `NoiseTolerantMotionTrigger`.
- **Zero-Cost Provider & Manual Handoff**: `MockProvider`, sanitized `RecordedProvider` (Cassette), and `export-packet` / `import-review` helpers for manual Gemini/ChatGPT subscription spot checks.
- **Strict 1-to-1 Event Evaluator**: Precision / Recall / F1, `FP per minute`, detection latency (mean/median/P95), and full FN/FP audit listings.
- **Built-in Dual-Domain Golden Fixtures**: `fixtures/game_screen_demo/` (UI/turn-based game with animation shimmer) and `fixtures/real_video_demo/` (fixed-camera tabletop with global lighting flicker and sensor noise).

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

### CLI Usage

```bash
# Compare three trigger policies on the game-screen golden fixture
ava compare \
  --manifest fixtures/game_screen_demo/manifest.json \
  --annotations fixtures/game_screen_demo/annotations.json \
  --policies fixed,pixel_diff,noise_tolerant

# Compare on the real-video golden fixture
ava compare \
  --manifest fixtures/real_video_demo/manifest.json \
  --annotations fixtures/real_video_demo/annotations.json \
  --policies fixed,pixel_diff,noise_tolerant

# Export frozen JSON Schemas for all Phase-1 contracts
ava schemas --out runs/schemas
```
