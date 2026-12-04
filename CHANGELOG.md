# CHANGELOG — AVA Change & Rollback Ledger

Every change to this repository MUST append an entry here with:
- Date & Git Commit / Tag anchor
- Motivation / Reviewer source
- Exact **Added / Changed / Removed** file list
- Verification evidence & rollback target

---

## [feat/pluggable-fusion-v1] — 2026-12-04 (feature branch; first night hold-out failed on c62edf3 -> hardened; new unseen hold-out pending)

- **Motivation / Source**: Project owner approved bounded fusion integration on a feature branch (keeping `main` frozen). First strict nighttime hold-out test on `c62edf3` (8 sealed 2 FPS 960x540 night clips) failed acceptance due to (1) 50/50 micro-jitter false-alarm flood in `ProtectedMicroROISentinel` and (2) 2 FPS cooldown bypass causing 80%–92% frame-by-frame packets on continuous traffic. Those 8 clips were reclassified as a diagnostic set, and Gemini × GPT aligned on a targeted hardening specification without expanding into full ASR.
- **Added**:
  - `src/ava_core/perception/visibility.py`: lightweight read-only optical & luminance quality diagnostics (`assess_optical_quality`: mean luminance, local contrast, `unobservable_dark_fraction`, `target_roi_dark_fraction`, `highlight_clipped_fraction`, textured-only `blur_indicator` + `blur_indicator_confidence`, `glare_or_bloom_indicator`, `observation_status`; never blocks perception branches).
  - `src/ava_core/perception/fusion.py`: explicit three-profile configuration (`ui_stateful`, `fixed_camera_outdoor`, `handheld_moving`), cross-branch IoU clustering, heuristic priority ranking, time+frame dual cooldown with fragment-overlap guard, deterministic `max_rois=1` streak yielding, peripheral ranking, single authoritative export-plan budgeting (`unique_pixel_coverage_ratio` + `exported_payload_pixel_ratio`), `global_shift_full` / `full_frame_fallback` separation, and read-only optical quality metadata.
  - `src/ava_core/perception/motion.py`: 8-connected BFS directional-motion branch with deterministic short tracks, global-discontinuity track reset, per-track Event Episode state machine (`building -> active -> closed`), and unified heartbeat/displacement update throttler.
  - `src/ava_core/perception/protected_roi.py`: dual-channel micro-ROI sentinel (Channel A shift-invariant salient chromaticity + luma quantiles; Channel B +-2px context-aligned multi-scale 2x2 + 4x4 RGB spatial diffs), dual-threshold hysteresis, locked reference updates (no slow-ramp-absorbing EMA), `candidate_start_timestamp` backtracking, and short-window oscillation episode suppression.
  - `tests/unit/test_fusion.py`: 26 deterministic unit and end-to-end tests covering P0/P1 boundaries, 9 night-hardening acceptance criteria, and 10 pinned `main` (`d668528`) canonical SHA-256 baseline golden hashes.
- **Changed**:
  - `src/ava_core/perception/triggers.py`: extended `TriggerResult` with optional `metadata` and `protected_regions`, preserving all five frozen baseline triggers unchanged.
  - `src/ava_core/perception/__init__.py`: exported fusion components, branches, and `assess_optical_quality`.
  - `src/ava_core/replay/runner.py`: consumes authoritative `export_plan` when provided, preserves `export_roi_mapping` & `protected_regions`, logs lightweight episode & optical-integrity summaries to `TraceRecord.resource_metrics` and `EvidencePacket.unknowns` only when `result.metadata` is non-empty, keeping all 5 frozen baselines byte-identical to `main`.
- **Removed**: None.
- **Verification**:
  - Local & CI headless regression: `66/66 pytest` passed (including 10 pinned `main d668528` canonical SHA-256 golden hashes) + both `ava compare` fixture steps passed.
  - Night diagnostic before/after (8 clips, reclassified from hold-out to diagnostic set): `traffic_light` ProtectedMicroROI dropped from `50/50 -> 8/50` (catching blink-OFF, yellow, and red transitions; 4 hits remain under >2px cumulative handheld drift); continuous traffic packets dropped 39%–49% (`41/51 -> 21/51`, `47/51 -> 24/51`); `assess_optical_quality` measured `p50=1.096ms / p95=1.468ms` on 414 real 960x540 frames and accurately flagged `rooftop_glare_blur` (41/50 glare/blur) and `obstacle` (57.5% dark unobservable).
  - **Next unseen strict hold-out validation is PENDING.** PR #1 remains Draft and unmerged.
- **Rollback Anchor**: `d668528b6afa0a51efa6418acb7f753c2d76f58a` / tag `v0.2.0-p2-export-fix`.
 
---
 
## [v0.2.0-p2-export-fix] — 2026-12-03

- **Motivation / Source**: Gemini × GPT 8-pair double-blind reading test on `sts2_combat_02` uncovered two concrete foveated export bugs in `ReplayRunner` (while keeping `hybrid_attention_v1` trigger parameters frozen): (1) E05 (`is_global_shift=True`) reported `foveated_pixel_ratio=1.0` yet still exported a 320px thumbnail (`0/10` cards readable by both models), and high-coverage ROI frames (`>=85%`) wasted up to `111.1%` pixels exporting both a 320px thumb and near-full ROIs; (2) tight grid-aligned ROIs clipped edge numbers (`5/`, `4/`) and split E07's central card description across a 1-row gap between `roi0` and `roi1`.
- **Added**:
  - `_prepare_export_rois()` in `src/ava_core/replay/runner.py`: post-trigger export-only ROI safety padding (`foveated_roi_pad_ratio=0.025`) and narrow-gap neighbor merging (`foveated_roi_merge_gap_ratio=0.04`).
  - `export_mode` (`global_shift_full`, `full_frame_fallback`, `foveated_thumb_plus_rois`, `full_frame_default`) and `export_rois` fields in packet `task_context`.
  - 3 dedicated regression tests in `tests/unit/test_hybrid_attention.py` (`test_runner_global_shift_exports_native_full_res_not_320px`, `test_runner_high_roi_coverage_falls_back_to_native_full_frame`, `test_runner_export_roi_padding_and_narrow_gap_merge`).
- **Changed**:
  - `src/ava_core/replay/runner.py`: Export native full-resolution frames (`_global_full.png`, `roi_refs=[]`, `foveated_pixel_ratio=1.0`) whenever `is_global_shift=True` or exported ROI union exceeds `foveated_full_frame_fallback_ratio` (`0.85`) / `thumb+union >= full_px`, guaranteeing `foveated_pixel_ratio <= 1.0`. Trigger policy detection logic (`hybrid_attention_v1`) remains 100% untouched/frozen.
  - `tests/unit/test_hybrid_attention.py`: Isolated raw overlap union test with explicit `pad=0.0, merge_gap=-1.0`.
  - `CHANGELOG.md`: Recorded export-layer bugfix milestone.
- **Removed**:
  - None.
- **Verification**: Local `pytest -v` (40/40 passed in 3.81s); `sts2_combat_02` replay verified identical frozen trigger metrics (`hybrid_attention_v1`: 36 triggers, 25/25 TP, 0 FN, 7 FP, F1=0.877) with visual verification of E04 (`5/5` intact), E05 (native 960x600 Draw Pile), E07 (merged `roi0` capturing Anger full text + player block `10` + enemy `4/4`), and `max(foveated_pixel_ratio)=1.0000` (down from `1.1111`); GitHub Actions Ubuntu CI verified.
- **Rollback Anchor**: Check out tag `v0.2.0-p2-hybrid` (`30c3c24`) or revert this commit.

---

## [v0.2.0-p2-hybrid] — 2026-12-03

- **Motivation / Source**: GPT Stage-2 review requested a 5th pluggable strategy (`hybrid_attention_v1`) combining Adaptive Attention's flicker suppression + global fast path with PixelDiff's local stability debounce + nearby ROI merging, plus fixing overlapping ROI pixel double-counting in `ReplayRunner`.
- **Added**:
  - `HybridAttentionV1Trigger` (`hybrid_attention_v1`) and `_merge_nearby_boxes` in `src/ava_core/perception/triggers.py`.
  - `tests/unit/test_hybrid_attention.py`: 7 tests covering GPT's 6 scenarios (consecutive card plays, multi-stage animation collapse, rapid draw-pile open/close fast path, enemy intent ROI, map/reward transitions, both golden fixtures) + ROI overlap union pixel ratio check.
- **Changed**:
  - `src/ava_core/replay/runner.py`: Computed exact ROI pixel footprint via `(H, W)` boolean union mask (`roi_union_pixel_ratio` alongside `roi_raw_sum_pixel_ratio`) so overlapping ROIs are never double-counted in `foveated_pixel_ratio`.
  - `src/ava_core/perception/__init__.py`, `src/ava_core/cli.py`, `.github/workflows/ci.yml`: Registered `hybrid_attention_v1` in CLI and CI 5-way comparison.
  - `CHANGELOG.md`: Recorded `hybrid_attention_v1` milestone.
- **Removed**:
  - None.
- **Verification**: Local `pytest -v` (37/37 passed); real `sts2_combat_02` 5-way benchmark recorded (`hybrid_attention_v1`: 36 triggers / 79.1% compression / 25/25 TP / 0 FN / 7 FP / F1=0.877 / 1000ms median latency / 70.8% avg foveated pixel ratio via union mask); GitHub Actions Ubuntu CI verified.
- **Rollback Anchor**: Check out tag `v0.2.0-p2-adaptive-attention` (`ce32c00`) or revert this commit.

---

## [v0.2.0-p2-adaptive-attention] — 2026-12-03

- **Motivation / Source**: Pull forward user's core foveated-vision / VFX-suppression mechanism as a pluggable 4th policy (`adaptive_attention`) and benchmark it head-to-head against `fixed`, `pixel_diff`, and `noise_tolerant` on real STS2 combat (`sts2_combat_02`, 172 frames) plus built-in dual-domain golden fixtures.
- **Added**:
  - `AdaptiveAttentionTrigger` and `_extract_grid_components` in `src/ava_core/perception/triggers.py` (mean-centered RGB structure grid, unsupervised transient-flicker heat map, persistence filter, global layout-shift fast path, and clustered multi-ROI extraction).
  - Foveated evidence export (`--save-foveated`) in `src/ava_core/replay/runner.py` & `src/ava_core/cli.py`, exporting low-res global thumbnails (`global_context_ref`), native-res local ROI crops (`roi_refs`), and measured `foveated_pixel_ratio`.
  - `tests/unit/test_adaptive_attention.py`: 3 unit/replay tests verifying VFX suppression, global-shift fast path, foveated crop export, and 1.000 F1 on both synthetic golden fixtures.
- **Changed**:
  - `src/ava_core/events/packet_builder.py`: Supported explicit `global_context_ref` and `extra_context` for foveated packets.
  - `src/ava_core/perception/__init__.py` & `src/ava_core/cli.py`: Registered `adaptive_attention` policy.
  - `.github/workflows/ci.yml`: Added `adaptive_attention` to both CI `ava compare` runs.
  - `CHANGELOG.md`: Recorded `adaptive_attention` milestone.
- **Removed**:
  - None.
- **Verification**: Local `pytest -v` (30/30 passed); real `sts2_combat_02` 4-way benchmark recorded (1.000 Recall / 0ms median latency / 40.6% avg pixel ratio, while exposing 31 duplicate-in-turn triggers vs `pixel_diff`'s 6 FPs); GitHub Actions Ubuntu CI verified.
- **Rollback Anchor**: Check out tag `v0.2.0-p2-dpi-fix` (`a2e0878`) or revert this commit.

---

## [v0.2.0-p2-dpi-fix] — 2026-12-03

- **Motivation / Source**: First live STS2 capture on Windows 2560x1600 (150% DPI scaling) revealed that `GetWindowRect` without DPI awareness returned logical coordinates, cropping the bottom hand cards and right-side enemies.
- **Added**:
  - `_ensure_dpi_aware()` calling `SetProcessDpiAwarenessContext(PER_MONITOR_AWARE_V2)` (with `SetProcessDPIAware()` fallback) in `src/ava_platform/windows/live_capture.py`.
- **Changed**:
  - `src/ava_platform/windows/live_capture.py`: Enabled Per-Monitor V2 DPI awareness before window enumeration and capture so full physical window frames are captured on high-DPI displays.
  - `CHANGELOG.md`: Recorded High-DPI capture fix.
- **Removed**:
  - None.
- **Verification**: Local `pytest -v` (27/27 passed) and GitHub Actions Ubuntu CI verified; ready for full-frame STS2 recapture.
- **Rollback Anchor**: Check out tag `v0.2.0-p2-win-tools` (`d7eb0b0`) or revert this commit.

---

## [v0.2.0-p2-win-tools] — 2026-12-03

- **Motivation / Source**: Stage 2 kickoff following Phase 1 CI sign-off (v0.2.0-p1-ci): add isolated Windows capture/recording/normalization/labeling tools and hardware probe (Revision 3), plus close GPT's Stage-1 no-network runtime verification debt.
- **Added**:
  - `src/ava_platform/windows/hardware_probe.py`: GPU VRAM, driver, RAM, CPU, and local inference runtime probe.
  - `src/ava_platform/windows/live_capture.py`: Zero-injection Win32 `PrintWindow(PW_RENDERFULLCONTENT)` `LiveWindowSource` implementing `FrameSource` with resize and `PrivacyMask`.
  - `src/ava_platform/windows/recorder.py`: Records any Windows desktop window directly into normalized PNGs + `manifest.json`.
  - `src/ava_platform/windows/video_normalizer.py`: Converts raw MP4/MOV/MKV videos into normalized PNGs + `manifest.json` (`ffmpeg` or optional OpenCV backend).
  - `src/ava_platform/windows/labeler.py`: Zero-extra-dependency Tkinter keyboard-shortcut sparse/exhaustive annotation tool.
  - `src/ava_platform/windows/cli.py`: `python -m ava_platform.windows.cli` (`probe`, `list-windows`, `record`, `normalize-video`, `label`).
  - `tests/unit/test_no_network.py`: Runtime socket/urllib guard proving `ava_core` replay/providers/evaluator perform zero outbound network calls.
- **Changed**:
  - `src/ava_platform/windows/__init__.py`: Exported hardware probe helpers.
  - `CHANGELOG.md`: Recorded Stage 2 Step 2.1 additions.
- **Removed**:
  - None.
- **Verification**: Local `pytest -v` (27/27 passed), live `ava_platform.windows.cli probe` & `list-windows` verified on Windows + RTX 5060 Laptop GPU (8151 MiB VRAM), and GitHub Actions Ubuntu CI verified.
- **Rollback Anchor**: Check out tag `v0.2.0-p1-ci` (`64cae22`) or revert this commit.

---

## [v0.2.0-p1-ci] — 2026-12-03

- **Motivation / Source**: Agreed between user, GPT, and Gemini to run automated headless Linux regression (`ubuntu-24.04`, Python 3.11, `permissions: contents: read`) on GitHub Actions and preserve dual-domain `ava compare` reports on every push/PR without paid APIs.
- **Added**:
  - `.github/workflows/ci.yml`: Headless Linux CI executing `pip install -e ".[dev]"`, `pytest -v`, dual-domain `ava compare` (`game_screen_demo` & `real_video_demo`), `$GITHUB_STEP_SUMMARY` tables, and artifact upload (`ci_reports/`).
- **Changed**:
  - `CHANGELOG.md`: Recorded CI addition.
- **Removed**:
  - None.
- **Verification**: Verified via GitHub Actions `AVA Headless CI` workflow run on `main`.
- **Rollback Anchor**: Check out tag `v0.2.0-p1-eval-fix` (`dcecd11`) or revert this commit.

---

## [v0.2.0-p1-eval-fix] — 2026-12-03 (Commit `dcecd11`)

- **Motivation / Source**: Independent static review by GPT on `7a62c00` identified P0 evaluation correctness bugs (greedy matching false misses, unlabeled regions counted as FP under sparse labels, zero-duration `FP/min=0`) and P1 reliability items (`isinstance(..., FakeClock)`, `merge_gap_ms` clarity, duplicate ID / cross-recording checks).
- **Added**:
  - `SyncableClock` protocol in `src/ava_core/clock.py`.
  - `AnnotationCoverageMode` (`sparse` / `exhaustive`), `MergeGapScope` (`annotation_protocol_only` / `merge_detections`), `UnscoredDetectionDetail`, and `fp_category` / `scored_duration_ms` in `src/ava_core/contracts/models.py`.
  - Exact minimum-cost maximum-cardinality bipartite matching (`_min_cost_max_bipartite_matching`) and `merge_consecutive_detections` in `src/ava_core/eval/matcher.py`.
  - 7 new edge-case tests across `tests/unit/test_matcher.py`, `tests/unit/test_contracts.py`, and `tests/replay/test_deterministic_replay.py`.
- **Changed**:
  - `src/ava_core/eval/matcher.py`: replaced greedy 1-to-1 matching with optimal bipartite matching; separated `TP`, `FP` (duplicate on positive / explicit negative window / exhaustive unmatched), and `Unscored` (sparse unlabeled regions); added duplicate `event_id` / `annotation_id` and cross-recording rejection.
  - `src/ava_core/eval/evaluator.py`: rejected non-positive `duration_ms` / `scored_duration_ms` with `ValueError`; normalized sparse `FP/min` over union of labeled windows (`scored_duration_ms`); updated markdown report with `Unscored` column and `fp_category`.
  - `src/ava_core/contracts/models.py`: enforced `RecordingManifest.duration_ms >= last_frame.timestamp_relative_ms` and unique/same-recording annotations in `DatasetAnnotationBundle`.
  - `src/ava_core/events/bus.py`: rejected duplicate `event_id` on publish.
  - `src/ava_core/replay/runner.py`: replaced `isinstance(self.clock, FakeClock)` with `isinstance(self.clock, SyncableClock)`.
  - `scripts/generate_golden_fixtures.py` and `fixtures/*/annotations.json`: explicitly marked synthetic 24-frame smoke clips as `annotation_coverage="exhaustive"`.
- **Removed**:
  - None.
- **Verification**: Local headless `pytest -v` -> **26/26 passed (9.53s)**; CLI `ava compare` verified on both golden fixtures.
- **Rollback Anchor**: To roll back strictly before this fix, check out tag `v0.2.0-p1-init` (`git checkout v0.2.0-p1-init` or `git revert dcecd11`).

---

## [v0.2.0-p1-init] — 2026-12-03 (Commit `7a62c00`)

- **Motivation / Source**: Initial Phase-1 build following frozen spec `docs/SPEC_v0.2_FROZEN.md` (merging GPT final review Revisions 1, 2, and 3).
- **Added**:
  - Repo scaffolding: `pyproject.toml`, `README.md`, `AGENTS.md`, `.gitignore`, `docs/SPEC_v0.2_FROZEN.md`.
  - Core package `src/ava_core/`: `clock.py`, `hashing.py`, `contracts/models.py` (7 frozen Phase-1 contracts + JSON Schema export), `sources/` (`ImageSequenceSource`, optional `VideoFrameSource`), `perception/` (`PrivacyMask`, `FixedIntervalTrigger`, `PixelDiffStabilityTrigger`, `NoiseTolerantMotionTrigger`), `events/` (`EventBus`, `EvidencePacketBuilder`), `providers/` (`MockProvider`, `RecordedProvider`, `manual_handoff`), `trace/logger.py`, `replay/runner.py`, `eval/` (`matcher.py`, `evaluator.py`), `cli.py`.
  - Isolated platform placeholder: `src/ava_platform/windows/__init__.py`.
  - Deterministic golden fixtures: `scripts/generate_golden_fixtures.py`, `fixtures/game_screen_demo/` (24 PNGs + manifest + annotations), `fixtures/real_video_demo/` (24 PNGs + manifest + annotations), `fixtures/cassettes/sample_cassette.json`.
  - Headless test suite: `tests/unit/` and `tests/replay/` (19 tests).
- **Changed / Removed**: None (initial commit).
- **Verification**: Local headless `pytest -v` -> **19/19 passed**; CLI `ava compare` verified on both golden fixtures.
- **Rollback Anchor**: Initial baseline tag `v0.2.0-p1-init`.
