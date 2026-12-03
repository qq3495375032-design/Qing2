"""Pluggable deterministic visual trigger policies (Phase 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ava_core.contracts.models import AttentionDecision, NormalizedBox
from ava_core.sources.base import LoadedFrame


@dataclass(frozen=True)
class TriggerResult:
    """Output of a TriggerPolicy evaluation on a single frame."""

    triggered: bool
    change_score: float
    event_type: str = "visual_change"
    reason: str = ""
    region: NormalizedBox | None = None
    region_ids: list[str] = field(default_factory=list)
    attribution_candidates: list[str] = field(default_factory=list)


@runtime_checkable
class TriggerPolicy(Protocol):
    """Pluggable local visual trigger strategy."""

    @property
    def policy_id(self) -> str:
        """Stable identifier of the trigger policy."""

    def config_dict(self) -> dict[str, Any]:
        """Serializable configuration dict included in config_hash."""

    def reset(self) -> None:
        """Reset internal state between recordings."""

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        """Inspect one frame and decide whether to trigger an Event."""


def _box_from_mask(mask: np.ndarray) -> NormalizedBox | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = mask.shape[:2]
    x1 = float(xs.min()) / float(w)
    y1 = float(ys.min()) / float(h)
    x2 = float(xs.max() + 1) / float(w)
    y2 = float(ys.max() + 1) / float(h)
    if x2 <= x1 or y2 <= y1:
        return None
    return NormalizedBox(
        x1=max(0.0, min(1.0, x1)),
        y1=max(0.0, min(1.0, y1)),
        x2=max(0.0, min(1.0, x2)),
        y2=max(0.0, min(1.0, y2)),
    )


def _rgb_to_luma(image: np.ndarray) -> np.ndarray:
    arr = image.astype(np.float32) / 255.0
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _box_blur_3x3(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, pad_width=1, mode="edge")
    return (
        padded[0:-2, 0:-2]
        + padded[0:-2, 1:-1]
        + padded[0:-2, 2:]
        + padded[1:-1, 0:-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, 0:-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 9.0


class FixedIntervalTrigger:
    """Baseline A: fixed time-interval sampling regardless of visual change."""

    def __init__(self, interval_ms: int = 1000, trigger_first: bool = True) -> None:
        if interval_ms <= 0:
            raise ValueError("interval_ms must be > 0")
        self.interval_ms = int(interval_ms)
        self.trigger_first = bool(trigger_first)
        self._last_trigger_ms: int | None = None

    @property
    def policy_id(self) -> str:
        return "fixed"

    def config_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "interval_ms": self.interval_ms,
            "trigger_first": self.trigger_first,
        }

    def reset(self) -> None:
        self._last_trigger_ms = None

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        ts = loaded.frame.timestamp_relative_ms
        if self._last_trigger_ms is None:
            if self.trigger_first:
                self._last_trigger_ms = ts
                return TriggerResult(
                    triggered=True,
                    change_score=1.0,
                    event_type="fixed_interval_sample",
                    reason="initial_fixed_sample",
                )
            self._last_trigger_ms = ts
            return TriggerResult(triggered=False, change_score=0.0, reason="baseline_initialized")

        elapsed = ts - self._last_trigger_ms
        if elapsed >= self.interval_ms:
            self._last_trigger_ms = ts
            return TriggerResult(
                triggered=True,
                change_score=1.0,
                event_type="fixed_interval_sample",
                reason=f"interval_elapsed_{elapsed}ms",
            )
        return TriggerResult(triggered=False, change_score=0.0, reason="within_interval")


class PixelDiffStabilityTrigger:
    """Baseline B: pixel difference + stabilization debounce (suited to screens/games)."""

    def __init__(
        self,
        change_threshold: float = 0.025,
        stable_threshold: float = 0.008,
        stability_frames: int = 1,
        max_wait_frames: int = 4,
        cooldown_ms: int = 200,
        pixel_delta_threshold: int = 20,
    ) -> None:
        self.change_threshold = float(change_threshold)
        self.stable_threshold = float(stable_threshold)
        self.stability_frames = int(stability_frames)
        self.max_wait_frames = int(max_wait_frames)
        self.cooldown_ms = int(cooldown_ms)
        self.pixel_delta_threshold = int(pixel_delta_threshold)
        self.reset()

    @property
    def policy_id(self) -> str:
        return "pixel_diff"

    def config_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "change_threshold": self.change_threshold,
            "stable_threshold": self.stable_threshold,
            "stability_frames": self.stability_frames,
            "max_wait_frames": self.max_wait_frames,
            "cooldown_ms": self.cooldown_ms,
            "pixel_delta_threshold": self.pixel_delta_threshold,
        }

    def reset(self) -> None:
        self._ref_image: np.ndarray | None = None
        self._prev_image: np.ndarray | None = None
        self._pending: bool = False
        self._stable_streak: int = 0
        self._wait_frames: int = 0
        self._last_trigger_ms: int | None = None

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        img = loaded.image.astype(np.int16)
        ts = loaded.frame.timestamp_relative_ms

        if self._ref_image is None or self._prev_image is None:
            self._ref_image = img
            self._prev_image = img
            return TriggerResult(triggered=False, change_score=0.0, reason="reference_initialized")

        if img.shape != self._ref_image.shape:
            # Handle resolution/window resize cleanly as a layout change event
            self._ref_image = img
            self._prev_image = img
            self._pending = False
            self._last_trigger_ms = ts
            return TriggerResult(
                triggered=True,
                change_score=1.0,
                event_type="layout_resize",
                reason="frame_dimension_changed",
            )

        step_abs = np.abs(img - self._prev_image)
        ref_abs = np.abs(img - self._ref_image)
        step_diff = float(step_abs.mean() / 255.0)
        ref_diff = float(ref_abs.mean() / 255.0)
        self._prev_image = img

        if not self._pending:
            if ref_diff >= self.change_threshold:
                self._pending = True
                self._wait_frames = 1
                self._stable_streak = 0
                if self.stability_frames <= 0:
                    return self._emit(ts, img, ref_abs, ref_diff, "immediate_change")
                return TriggerResult(
                    triggered=False,
                    change_score=ref_diff,
                    reason="change_detected_waiting_stabilize",
                )
            return TriggerResult(triggered=False, change_score=ref_diff, reason="below_threshold")

        # Already pending stabilization
        self._wait_frames += 1
        if ref_diff < self.change_threshold:
            # Transient hover/animation reverted back to the reference state -> suppress FP
            self._pending = False
            self._stable_streak = 0
            self._wait_frames = 0
            return TriggerResult(
                triggered=False,
                change_score=ref_diff,
                reason="transient_change_reverted",
            )

        if step_diff <= self.stable_threshold:
            self._stable_streak += 1
        else:
            self._stable_streak = 0

        ready = self._stable_streak >= self.stability_frames or self._wait_frames >= self.max_wait_frames
        if ready:
            if self._last_trigger_ms is not None and (ts - self._last_trigger_ms) < self.cooldown_ms:
                return TriggerResult(
                    triggered=False,
                    change_score=ref_diff,
                    reason="cooldown_active",
                )
            reason = (
                "stabilized_state_change"
                if self._stable_streak >= self.stability_frames
                else "max_wait_change_flush"
            )
            return self._emit(ts, img, ref_abs, ref_diff, reason)

        return TriggerResult(
            triggered=False,
            change_score=ref_diff,
            reason="waiting_for_stability",
        )

    def _emit(
        self,
        ts: int,
        img: np.ndarray,
        ref_abs: np.ndarray,
        ref_diff: float,
        reason: str,
    ) -> TriggerResult:
        changed_mask = ref_abs.max(axis=2) >= self.pixel_delta_threshold
        region = _box_from_mask(changed_mask)
        self._ref_image = img
        self._pending = False
        self._stable_streak = 0
        self._wait_frames = 0
        self._last_trigger_ms = ts
        return TriggerResult(
            triggered=True,
            change_score=round(ref_diff, 6),
            event_type="visual_state_change",
            reason=reason,
            region=region,
            attribution_candidates=["ui_or_screen_state_change"],
        )


class NoiseTolerantMotionTrigger:
    """Strategy C: illumination-normalized smoothed block-change detector for real video."""

    def __init__(
        self,
        grid_rows: int = 9,
        grid_cols: int = 16,
        block_change_threshold: float = 0.09,
        min_changed_blocks: int = 2,
        cooldown_ms: int = 300,
        normalize_luminance: bool = True,
        reference_alpha: float = 0.04,
    ) -> None:
        if grid_rows < 1 or grid_cols < 1:
            raise ValueError("grid dimensions must be >= 1")
        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.block_change_threshold = float(block_change_threshold)
        self.min_changed_blocks = int(min_changed_blocks)
        self.cooldown_ms = int(cooldown_ms)
        self.normalize_luminance = bool(normalize_luminance)
        self.reference_alpha = float(reference_alpha)
        self.reset()

    @property
    def policy_id(self) -> str:
        return "noise_tolerant"

    def config_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "block_change_threshold": self.block_change_threshold,
            "min_changed_blocks": self.min_changed_blocks,
            "cooldown_ms": self.cooldown_ms,
            "normalize_luminance": self.normalize_luminance,
            "reference_alpha": self.reference_alpha,
        }

    def reset(self) -> None:
        self._ref_grid: np.ndarray | None = None
        self._last_trigger_ms: int | None = None

    def _compute_grid(self, image: np.ndarray) -> np.ndarray:
        luma = _rgb_to_luma(image)
        smooth = _box_blur_3x3(luma)
        if self.normalize_luminance:
            # Subtract global mean to suppress whole-frame lighting / exposure flicker
            smooth = smooth - float(smooth.mean())

        h, w = smooth.shape
        r_edges = np.linspace(0, h, self.grid_rows + 1, dtype=int)
        c_edges = np.linspace(0, w, self.grid_cols + 1, dtype=int)
        grid = np.zeros((self.grid_rows, self.grid_cols), dtype=np.float32)
        for r in range(self.grid_rows):
            r0, r1 = int(r_edges[r]), max(int(r_edges[r]) + 1, int(r_edges[r + 1]))
            for c in range(self.grid_cols):
                c0, c1 = int(c_edges[c]), max(int(c_edges[c]) + 1, int(c_edges[c + 1]))
                grid[r, c] = float(smooth[r0:r1, c0:c1].mean())
        return grid

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        ts = loaded.frame.timestamp_relative_ms
        grid = self._compute_grid(loaded.image)

        if self._ref_grid is None:
            self._ref_grid = grid
            return TriggerResult(triggered=False, change_score=0.0, reason="reference_initialized")

        diff_grid = np.abs(grid - self._ref_grid)
        active = diff_grid >= self.block_change_threshold
        active_count = int(active.sum())
        score = float(diff_grid[active].mean()) if active_count > 0 else float(diff_grid.max())

        if active_count >= self.min_changed_blocks:
            if self._last_trigger_ms is not None and (ts - self._last_trigger_ms) < self.cooldown_ms:
                return TriggerResult(
                    triggered=False,
                    change_score=round(score, 6),
                    reason="cooldown_active",
                )
            ys, xs = np.nonzero(active)
            region = NormalizedBox(
                x1=float(xs.min()) / float(self.grid_cols),
                y1=float(ys.min()) / float(self.grid_rows),
                x2=float(xs.max() + 1) / float(self.grid_cols),
                y2=float(ys.max() + 1) / float(self.grid_rows),
            )
            self._ref_grid = grid
            self._last_trigger_ms = ts
            return TriggerResult(
                triggered=True,
                change_score=round(score, 6),
                event_type="localized_motion_change",
                reason=f"changed_blocks={active_count}",
                region=region,
                attribution_candidates=["localized_object_or_scene_change"],
            )

        # Slowly adapt reference to gentle ambient drift when no event occurred
        if self.reference_alpha > 0.0:
            self._ref_grid = (1.0 - self.reference_alpha) * self._ref_grid + self.reference_alpha * grid
        return TriggerResult(
            triggered=False,
            change_score=round(score, 6),
            reason=f"below_block_threshold(active={active_count})",
        )


def build_trigger_policy(name: str, **kwargs: Any) -> TriggerPolicy:
    """Factory creating a named trigger policy for CLI and experiments."""
    key = name.strip().lower()
    if key == "fixed":
        return FixedIntervalTrigger(**kwargs)
    if key == "pixel_diff":
        return PixelDiffStabilityTrigger(**kwargs)
    if key == "noise_tolerant":
        return NoiseTolerantMotionTrigger(**kwargs)
    raise ValueError(f"Unknown trigger policy: {name!r}. Choose from: fixed, pixel_diff, noise_tolerant")
