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
    regions: list[NormalizedBox] = field(default_factory=list)
    region_ids: list[str] = field(default_factory=list)
    attribution_candidates: list[str] = field(default_factory=list)
    is_global_shift: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    protected_regions: list[NormalizedBox] = field(default_factory=list)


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


def _merge_nearby_boxes(
    boxes: list[NormalizedBox],
    merge_margin: float = 0.06,
    max_rois: int = 3,
) -> list[NormalizedBox]:
    """Iteratively merge overlapping or nearby NormalizedBoxes to avoid fragmented crops."""
    if len(boxes) <= 1:
        return list(boxes)

    current = [(b.x1, b.y1, b.x2, b.y2) for b in boxes]
    merged_any = True
    while merged_any:
        merged_any = False
        next_list: list[tuple[float, float, float, float]] = []
        used = [False] * len(current)
        for i in range(len(current)):
            if used[i]:
                continue
            x1, y1, x2, y2 = current[i]
            used[i] = True
            for j in range(i + 1, len(current)):
                if used[j]:
                    continue
                ox1, oy1, ox2, oy2 = current[j]
                if (
                    x1 - merge_margin <= ox2
                    and ox1 <= x2 + merge_margin
                    and y1 - merge_margin <= oy2
                    and oy1 <= y2 + merge_margin
                ):
                    x1 = min(x1, ox1)
                    y1 = min(y1, oy1)
                    x2 = max(x2, ox2)
                    y2 = max(y2, oy2)
                    used[j] = True
                    merged_any = True
            next_list.append((x1, y1, x2, y2))
        current = next_list

    current.sort(key=lambda b: (-((b[2] - b[0]) * (b[3] - b[1])), b[1], b[0]))
    return [
        NormalizedBox(
            x1=round(b[0], 6),
            y1=round(b[1], 6),
            x2=round(b[2], 6),
            y2=round(b[3], 6),
            region_id=f"hybrid_roi_{idx}",
        )
        for idx, b in enumerate(current[:max_rois])
    ]


def _extract_grid_components(
    active: np.ndarray,
    max_rois: int = 3,
    pad_cells: int = 1,
    min_component_cells: int = 1,
) -> list[NormalizedBox]:
    """Group active grid cells into up to max_rois tight padded NormalizedBox ROIs (8-connected)."""
    rows, cols = active.shape
    visited = np.zeros_like(active, dtype=bool)
    components: list[tuple[int, int, int, int, int]] = []  # (cell_count, r0, c0, r1, c1)

    for r in range(rows):
        for c in range(cols):
            if not active[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            r_min = r_max = r
            c_min = c_max = c
            count = 0
            while stack:
                cr, cc = stack.pop()
                count += 1
                if cr < r_min:
                    r_min = cr
                if cr > r_max:
                    r_max = cr
                if cc < c_min:
                    c_min = cc
                if cc > c_max:
                    c_max = cc
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and active[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
            components.append((count, r_min, c_min, r_max, c_max))

    components.sort(key=lambda item: (-item[0], item[1], item[2]))
    filtered = [c for c in components if c[0] >= min_component_cells]
    if not filtered and components:
        filtered = [components[0]]

    boxes: list[NormalizedBox] = []
    for idx, (_cnt, r0, c0, r1, c1) in enumerate(filtered[: max_rois * 2]):
        pr0 = max(0, r0 - pad_cells)
        pc0 = max(0, c0 - pad_cells)
        pr1 = min(rows, r1 + 1 + pad_cells)
        pc1 = min(cols, c1 + 1 + pad_cells)
        boxes.append(
            NormalizedBox(
                x1=round(pc0 / float(cols), 6),
                y1=round(pr0 / float(rows), 6),
                x2=round(pc1 / float(cols), 6),
                y2=round(pr1 / float(rows), 6),
                region_id=f"focus_roi_{idx}",
            )
        )
    return boxes[:max_rois]


class AdaptiveAttentionTrigger:
    """Strategy D: unsupervised transient-VFX suppression + persistent-change multi-ROI focus.

    - Mean-centers block RGB structure to ignore uniform lighting/exposure flicker.
    - Tracks a per-block transient flicker heat map: regions that repeatedly deviate and
      revert (character breathing, sparks, hover highlights, swaying foliage) get down-weighted.
    - Requires localized changes to persist across `min_persist_frames` to reject 1-frame VFX,
      while allowing immediate fast-path triggers on large global layout shifts (overlays/maps).
    - Emits clustered focus ROIs so downstream EvidencePackets can pair a low-res global
      context thumbnail with high-res local crops of only the meaningfully changed areas.
    """

    def __init__(
        self,
        grid_rows: int = 12,
        grid_cols: int = 20,
        block_diff_threshold: float = 0.085,
        min_changed_blocks: int = 3,
        min_persist_frames: int = 2,
        global_shift_fraction: float = 0.35,
        cooldown_ms: int = 400,
        heat_increment: float = 0.30,
        heat_decay: float = 0.94,
        heat_suppression: float = 0.65,
        max_rois: int = 3,
        roi_pad_cells: int = 1,
    ) -> None:
        if grid_rows < 2 or grid_cols < 2:
            raise ValueError("grid dimensions must be >= 2")
        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.block_diff_threshold = float(block_diff_threshold)
        self.min_changed_blocks = int(min_changed_blocks)
        self.min_persist_frames = int(min_persist_frames)
        self.global_shift_fraction = float(global_shift_fraction)
        self.cooldown_ms = int(cooldown_ms)
        self.heat_increment = float(heat_increment)
        self.heat_decay = float(heat_decay)
        self.heat_suppression = float(heat_suppression)
        self.max_rois = int(max_rois)
        self.roi_pad_cells = int(roi_pad_cells)
        self.reset()

    @property
    def policy_id(self) -> str:
        return "adaptive_attention"

    def config_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "block_diff_threshold": self.block_diff_threshold,
            "min_changed_blocks": self.min_changed_blocks,
            "min_persist_frames": self.min_persist_frames,
            "global_shift_fraction": self.global_shift_fraction,
            "cooldown_ms": self.cooldown_ms,
            "heat_increment": self.heat_increment,
            "heat_decay": self.heat_decay,
            "heat_suppression": self.heat_suppression,
            "max_rois": self.max_rois,
            "roi_pad_cells": self.roi_pad_cells,
        }

    def reset(self) -> None:
        self._ref_grid: np.ndarray | None = None
        self._prev_deviated: np.ndarray | None = None
        self._persist_count: np.ndarray | None = None
        self._flicker_heat: np.ndarray | None = None
        self._last_trigger_ms: int | None = None

    def _compute_structure_grid(self, image: np.ndarray) -> np.ndarray:
        arr = image.astype(np.float32) / 255.0
        h, w = arr.shape[:2]
        r_edges = np.linspace(0, h, self.grid_rows + 1, dtype=int)
        c_edges = np.linspace(0, w, self.grid_cols + 1, dtype=int)
        grid = np.zeros((self.grid_rows, self.grid_cols, 3), dtype=np.float32)
        for r in range(self.grid_rows):
            r0, r1 = int(r_edges[r]), max(int(r_edges[r]) + 1, int(r_edges[r + 1]))
            for c in range(self.grid_cols):
                c0, c1 = int(c_edges[c]), max(int(c_edges[c]) + 1, int(c_edges[c + 1]))
                grid[r, c] = arr[r0:r1, c0:c1].mean(axis=(0, 1))
        # Mean-center per channel across the frame to cancel uniform global lighting flicker
        return grid - grid.mean(axis=(0, 1), keepdims=True)

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        ts = loaded.frame.timestamp_relative_ms
        cur = self._compute_structure_grid(loaded.image)

        if self._ref_grid is None:
            self._ref_grid = cur
            self._prev_deviated = np.zeros((self.grid_rows, self.grid_cols), dtype=bool)
            self._persist_count = np.zeros((self.grid_rows, self.grid_cols), dtype=np.int32)
            self._flicker_heat = np.zeros((self.grid_rows, self.grid_cols), dtype=np.float32)
            return TriggerResult(triggered=False, change_score=0.0, reason="reference_initialized")

        assert self._prev_deviated is not None
        assert self._persist_count is not None
        assert self._flicker_heat is not None

        raw_diff = np.abs(cur - self._ref_grid).mean(axis=2)
        raw_deviated = raw_diff >= self.block_diff_threshold
        total_cells = self.grid_rows * self.grid_cols
        raw_fraction = float(raw_deviated.sum()) / float(total_cells)

        # Update transient flicker heat map: blocks that deviated last frame and reverted now
        reverted = self._prev_deviated & (~raw_deviated)
        self._flicker_heat = np.clip(
            self._flicker_heat * self.heat_decay + reverted.astype(np.float32) * self.heat_increment,
            0.0,
            1.0,
        )
        weights = np.clip(1.0 - self.heat_suppression * self._flicker_heat, 0.25, 1.0)
        weighted_diff = raw_diff * weights
        weighted_deviated = weighted_diff >= self.block_diff_threshold

        # Increment persistence count for sustained changes; reset reverted blocks
        self._persist_count = np.where(weighted_deviated, self._persist_count + 1, 0)
        self._prev_deviated = raw_deviated

        # Fast path: global layout shift (overlay, reward modal, map transition) triggers immediately
        if raw_fraction >= self.global_shift_fraction:
            score = float(raw_diff[raw_deviated].mean()) if raw_deviated.any() else float(raw_diff.max())
            if self._last_trigger_ms is not None and (ts - self._last_trigger_ms) < self.cooldown_ms:
                return TriggerResult(
                    triggered=False,
                    change_score=round(score, 6),
                    reason="global_shift_cooldown_active",
                )
            self._ref_grid = cur
            self._persist_count.fill(0)
            self._prev_deviated.fill(False)
            self._last_trigger_ms = ts
            full_box = NormalizedBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0, region_id="global_frame")
            return TriggerResult(
                triggered=True,
                change_score=round(score, 6),
                event_type="global_layout_shift",
                reason=f"global_shift_fraction={raw_fraction:.2f}",
                region=full_box,
                regions=[full_box],
                region_ids=["global_frame"],
                attribution_candidates=["overlay_or_scene_transition"],
                is_global_shift=True,
            )

        # Localized persistent focus check (suppresses 1-frame VFX & heated breathing zones)
        persistent_mask = self._persist_count >= self.min_persist_frames
        persistent_count = int(persistent_mask.sum())
        score = (
            float(weighted_diff[persistent_mask].mean())
            if persistent_count > 0
            else float(weighted_diff.max())
        )

        if persistent_count >= self.min_changed_blocks:
            if self._last_trigger_ms is not None and (ts - self._last_trigger_ms) < self.cooldown_ms:
                return TriggerResult(
                    triggered=False,
                    change_score=round(score, 6),
                    reason="cooldown_active",
                )
            rois = _extract_grid_components(
                persistent_mask, max_rois=self.max_rois, pad_cells=self.roi_pad_cells
            )
            union_box = NormalizedBox(
                x1=min(b.x1 for b in rois),
                y1=min(b.y1 for b in rois),
                x2=max(b.x2 for b in rois),
                y2=max(b.y2 for b in rois),
            )
            self._ref_grid = cur
            self._persist_count.fill(0)
            self._prev_deviated.fill(False)
            self._last_trigger_ms = ts
            return TriggerResult(
                triggered=True,
                change_score=round(score, 6),
                event_type="persistent_focus_change",
                reason=f"persistent_blocks={persistent_count},rois={len(rois)}",
                region=union_box,
                regions=rois,
                region_ids=[b.region_id or f"focus_roi_{i}" for i, b in enumerate(rois)],
                attribution_candidates=["persistent_state_or_object_change"],
                is_global_shift=False,
            )

        return TriggerResult(
            triggered=False,
            change_score=round(score, 6),
            reason=f"waiting_or_transient(persistent={persistent_count},raw={int(raw_deviated.sum())})",
        )


class HybridAttentionV1Trigger:
    """Strategy E (hybrid_attention_v1): 4-layer hybrid combining Adaptive Attention + PixelDiff stability.

    Layer 1: Illumination-normalized structure grid + 0-delay global layout shift fast path.
    Layer 2: Unsupervised transient flicker heat map suppressing breathing/VFX noise.
    Layer 3: Local frame-to-frame stabilization debounce preventing multi-stage animation repeats
             without inflating cooldown to suppress genuinely rapid consecutive actions.
    Layer 4: Min-area component filtering + nearby/overlapping ROI box merging + compact cooldown.
    """

    def __init__(
        self,
        grid_rows: int = 12,
        grid_cols: int = 20,
        block_diff_threshold: float = 0.085,
        step_stable_threshold: float = 0.045,
        max_moving_blocks_when_stable: int = 3,
        min_changed_blocks: int = 4,
        stability_frames: int = 1,
        max_wait_frames: int = 4,
        global_shift_fraction: float = 0.35,
        cooldown_ms: int = 400,
        global_cooldown_ms: int = 250,
        heat_increment: float = 0.30,
        heat_decay: float = 0.94,
        heat_suppression: float = 0.65,
        min_component_cells: int = 2,
        roi_merge_margin: float = 0.06,
        max_rois: int = 3,
        roi_pad_cells: int = 1,
    ) -> None:
        if grid_rows < 2 or grid_cols < 2:
            raise ValueError("grid dimensions must be >= 2")
        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.block_diff_threshold = float(block_diff_threshold)
        self.step_stable_threshold = float(step_stable_threshold)
        self.max_moving_blocks_when_stable = int(max_moving_blocks_when_stable)
        self.min_changed_blocks = int(min_changed_blocks)
        self.stability_frames = int(stability_frames)
        self.max_wait_frames = int(max_wait_frames)
        self.global_shift_fraction = float(global_shift_fraction)
        self.cooldown_ms = int(cooldown_ms)
        self.global_cooldown_ms = int(global_cooldown_ms)
        self.heat_increment = float(heat_increment)
        self.heat_decay = float(heat_decay)
        self.heat_suppression = float(heat_suppression)
        self.min_component_cells = int(min_component_cells)
        self.roi_merge_margin = float(roi_merge_margin)
        self.max_rois = int(max_rois)
        self.roi_pad_cells = int(roi_pad_cells)
        self.reset()

    @property
    def policy_id(self) -> str:
        return "hybrid_attention_v1"

    def config_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "block_diff_threshold": self.block_diff_threshold,
            "step_stable_threshold": self.step_stable_threshold,
            "max_moving_blocks_when_stable": self.max_moving_blocks_when_stable,
            "min_changed_blocks": self.min_changed_blocks,
            "stability_frames": self.stability_frames,
            "max_wait_frames": self.max_wait_frames,
            "global_shift_fraction": self.global_shift_fraction,
            "cooldown_ms": self.cooldown_ms,
            "global_cooldown_ms": self.global_cooldown_ms,
            "heat_increment": self.heat_increment,
            "heat_decay": self.heat_decay,
            "heat_suppression": self.heat_suppression,
            "min_component_cells": self.min_component_cells,
            "roi_merge_margin": self.roi_merge_margin,
            "max_rois": self.max_rois,
            "roi_pad_cells": self.roi_pad_cells,
        }

    def reset(self) -> None:
        self._ref_grid: np.ndarray | None = None
        self._prev_grid: np.ndarray | None = None
        self._prev_deviated: np.ndarray | None = None
        self._flicker_heat: np.ndarray | None = None
        self._pending: bool = False
        self._wait_frames: int = 0
        self._stable_streak: int = 0
        self._last_trigger_ms: int | None = None

    def _compute_structure_grid(self, image: np.ndarray) -> np.ndarray:
        arr = image.astype(np.float32) / 255.0
        h, w = arr.shape[:2]
        r_edges = np.linspace(0, h, self.grid_rows + 1, dtype=int)
        c_edges = np.linspace(0, w, self.grid_cols + 1, dtype=int)
        grid = np.zeros((self.grid_rows, self.grid_cols, 3), dtype=np.float32)
        for r in range(self.grid_rows):
            r0, r1 = int(r_edges[r]), max(int(r_edges[r]) + 1, int(r_edges[r + 1]))
            for c in range(self.grid_cols):
                c0, c1 = int(c_edges[c]), max(int(c_edges[c]) + 1, int(c_edges[c + 1]))
                grid[r, c] = arr[r0:r1, c0:c1].mean(axis=(0, 1))
        return grid - grid.mean(axis=(0, 1), keepdims=True)

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        ts = loaded.frame.timestamp_relative_ms
        cur = self._compute_structure_grid(loaded.image)

        if self._ref_grid is None or self._prev_grid is None:
            self._ref_grid = cur
            self._prev_grid = cur
            self._prev_deviated = np.zeros((self.grid_rows, self.grid_cols), dtype=bool)
            self._flicker_heat = np.zeros((self.grid_rows, self.grid_cols), dtype=np.float32)
            return TriggerResult(triggered=False, change_score=0.0, reason="reference_initialized")

        assert self._prev_deviated is not None
        assert self._flicker_heat is not None

        raw_diff = np.abs(cur - self._ref_grid).mean(axis=2)
        step_diff = np.abs(cur - self._prev_grid).mean(axis=2)
        self._prev_grid = cur

        raw_deviated = raw_diff >= self.block_diff_threshold
        total_cells = self.grid_rows * self.grid_cols
        raw_fraction = float(raw_deviated.sum()) / float(total_cells)

        # Layer 2: Update transient flicker heat map
        reverted = self._prev_deviated & (~raw_deviated)
        self._flicker_heat = np.clip(
            self._flicker_heat * self.heat_decay + reverted.astype(np.float32) * self.heat_increment,
            0.0,
            1.0,
        )
        self._prev_deviated = raw_deviated

        # Layer 1 Fast Path: Global layout shift bypasses stability wait immediately
        if raw_fraction >= self.global_shift_fraction:
            score = float(raw_diff[raw_deviated].mean()) if raw_deviated.any() else float(raw_diff.max())
            if self._last_trigger_ms is not None and (ts - self._last_trigger_ms) < self.global_cooldown_ms:
                return TriggerResult(
                    triggered=False,
                    change_score=round(score, 6),
                    reason="global_shift_cooldown_active",
                )
            self._ref_grid = cur
            self._pending = False
            self._wait_frames = 0
            self._stable_streak = 0
            self._prev_deviated.fill(False)
            self._last_trigger_ms = ts
            full_box = NormalizedBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0, region_id="global_frame")
            return TriggerResult(
                triggered=True,
                change_score=round(score, 6),
                event_type="global_layout_shift",
                reason=f"global_fast_path(fraction={raw_fraction:.2f})",
                region=full_box,
                regions=[full_box],
                region_ids=["global_frame"],
                attribution_candidates=["overlay_or_scene_transition"],
                is_global_shift=True,
            )

        weights = np.clip(1.0 - self.heat_suppression * self._flicker_heat, 0.25, 1.0)
        weighted_diff = raw_diff * weights
        active_mask = weighted_diff >= self.block_diff_threshold
        active_count = int(active_mask.sum())
        moving_count = int((step_diff >= self.step_stable_threshold).sum())
        score = float(weighted_diff[active_mask].mean()) if active_count > 0 else float(weighted_diff.max())

        # Layer 3: Localized stabilization debounce
        if not self._pending:
            if active_count >= self.min_changed_blocks:
                self._pending = True
                self._wait_frames = 1
                self._stable_streak = 0
                if self.stability_frames <= 0:
                    return self._emit_local(ts, cur, active_mask, active_count, score, "immediate_local")
                return TriggerResult(
                    triggered=False,
                    change_score=round(score, 6),
                    reason=f"local_change_pending(blocks={active_count})",
                )
            return TriggerResult(
                triggered=False,
                change_score=round(score, 6),
                reason=f"below_threshold(blocks={active_count})",
            )

        # Already pending local stabilization
        self._wait_frames += 1
        if active_count < self.min_changed_blocks:
            # Reverted to reference before settling -> transient VFX/hover suppressed
            self._pending = False
            self._wait_frames = 0
            self._stable_streak = 0
            return TriggerResult(
                triggered=False,
                change_score=round(score, 6),
                reason="transient_vfx_reverted",
            )

        if moving_count <= self.max_moving_blocks_when_stable:
            self._stable_streak += 1
        else:
            self._stable_streak = 0

        ready = self._stable_streak >= self.stability_frames or self._wait_frames >= self.max_wait_frames
        if ready:
            if self._last_trigger_ms is not None and (ts - self._last_trigger_ms) < self.cooldown_ms:
                return TriggerResult(
                    triggered=False,
                    change_score=round(score, 6),
                    reason="cooldown_active",
                )
            reason = (
                f"hybrid_stabilized(blocks={active_count},wait={self._wait_frames})"
                if self._stable_streak >= self.stability_frames
                else f"hybrid_max_wait_flush(blocks={active_count},wait={self._wait_frames})"
            )
            return self._emit_local(ts, cur, active_mask, active_count, score, reason)

        return TriggerResult(
            triggered=False,
            change_score=round(score, 6),
            reason=f"waiting_local_stability(moving={moving_count},wait={self._wait_frames})",
        )

    def _emit_local(
        self,
        ts: int,
        cur: np.ndarray,
        active_mask: np.ndarray,
        active_count: int,
        score: float,
        reason: str,
    ) -> TriggerResult:
        # Layer 4: Min-area component filter + nearby/overlapping ROI merge
        raw_rois = _extract_grid_components(
            active_mask,
            max_rois=self.max_rois * 2,
            pad_cells=self.roi_pad_cells,
            min_component_cells=self.min_component_cells,
        )
        merged_rois = _merge_nearby_boxes(
            raw_rois, merge_margin=self.roi_merge_margin, max_rois=self.max_rois
        )
        union_box = NormalizedBox(
            x1=min(b.x1 for b in merged_rois),
            y1=min(b.y1 for b in merged_rois),
            x2=max(b.x2 for b in merged_rois),
            y2=max(b.y2 for b in merged_rois),
        )
        self._ref_grid = cur
        self._pending = False
        self._wait_frames = 0
        self._stable_streak = 0
        assert self._prev_deviated is not None
        self._prev_deviated.fill(False)
        self._last_trigger_ms = ts
        return TriggerResult(
            triggered=True,
            change_score=round(score, 6),
            event_type="hybrid_focus_change",
            reason=f"{reason},rois={len(merged_rois)}",
            region=union_box,
            regions=merged_rois,
            region_ids=[b.region_id or f"hybrid_roi_{i}" for i, b in enumerate(merged_rois)],
            attribution_candidates=["stabilized_persistent_focus_change"],
            is_global_shift=False,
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
    if key == "adaptive_attention":
        return AdaptiveAttentionTrigger(**kwargs)
    if key == "hybrid_attention_v1":
        return HybridAttentionV1Trigger(**kwargs)
    raise ValueError(
        f"Unknown trigger policy: {name!r}. "
        "Choose from: fixed, pixel_diff, noise_tolerant, adaptive_attention, hybrid_attention_v1"
    )
