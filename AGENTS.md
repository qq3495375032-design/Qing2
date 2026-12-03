# AGENTS.md — AVA Repository Rules (For Codex & AI Collaborators)

This repository implements **AVA (Adaptive Vision Agent)** following `docs/SPEC_v0.2_FROZEN.md`.

## Hard Engineering Boundaries

1. **OS-Agnostic Headless Core (`src/ava_core/`)**:
   - `ava_core` MUST NOT import Windows/macOS/Linux desktop capture APIs (`win32*`, `ctypes.windll`, `mss`, `dxcam`, `keyring`, etc.).
   - Platform-specific code belongs strictly under `src/ava_platform/<os>/`.
   - All default tests MUST run cleanly on headless Linux (`DISPLAY` unset), with no outbound network access and no API keys.

2. **Zero Default Paid API Calls**:
   - Cloud model APIs are OFF by default. Never embed API keys, OAuth tokens, cookies, or consumer subscription scrapers.
   - Use `MockProvider` and sanitized `RecordedProvider` cassettes in tests.

3. **Functional Determinism vs. Performance Metrics**:
   - Inject `Clock` (`FakeClock` in tests) instead of calling `time.time()` / `time.monotonic()` directly inside core logic.
   - Pass explicit `seed` for any stochastic logic and sort events/traces by `(timestamp_relative_ms, seq)`.
   - Golden regression tests MUST assert exact **functional determinism** (same event sequence, triggers, 1-to-1 match counts, TP/FP/FN).
   - Real wall-clock `latency_ms`, CPU, and memory belong in the separate `PerformanceReport` and MUST NOT be compared for byte-exact equality across runs.

4. **Normalized Golden Regression Inputs**:
   - Headless deterministic regression uses normalized lossless PNG frame sequences + `manifest.json` under `fixtures/`.
   - Raw video decoding (`VideoFrameSource`) is isolated behind `@pytest.mark.live_video` and optional `[video]` dependencies.

5. **Phase-1 Scope Discipline**:
   - Only implement the 7 frozen Phase-1 contracts (`Frame`, `Event`, `AttentionDecision`, `EvidencePacket`, `ProviderRequest/Response`, `TraceRecord`, `Annotation`/`DatasetAnnotationBundle`).
   - Do not add unused scaffolding for Phase-3/4 features (desktop GUI, TS SDK, live streaming, online calibration, auto rule-downgrade).

6. **Mandatory Change Tracking & Rollback Discipline**:
   - Keep commits atomic (one logical feature or fix per commit, using clear prefixes like `feat:`, `fix:`, `test:`, `docs:`).
   - Every behavioral change (add / edit / delete) MUST append an entry to `CHANGELOG.md` listing Motivation/Source, exact Added/Changed/Removed files, verification command output, and rollback anchor.
   - Never rewrite or force-push `main` history; prefer feature/fix branches or PRs for larger changes and tag verified milestones (`v0.2.x-...`) so any regression can be rolled back cleanly.

## Single-Command Verification

```bash
# Install editable package + dev test deps
pip install -e ".[dev]"

# Run default headless regression suite (unit + deterministic replay)
pytest

# Run a CLI strategy comparison on built-in golden fixtures
python -m ava_core.cli compare \
  --manifest fixtures/game_screen_demo/manifest.json \
  --annotations fixtures/game_screen_demo/annotations.json \
  --policies fixed,pixel_diff,noise_tolerant
```
