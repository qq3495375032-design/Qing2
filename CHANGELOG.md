# CHANGELOG — AVA Change & Rollback Ledger

Every change to this repository MUST append an entry here with:
- Date & Git Commit / Tag anchor
- Motivation / Reviewer source
- Exact **Added / Changed / Removed** file list
- Verification evidence & rollback target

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
