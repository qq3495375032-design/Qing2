"""Explicitly configured protected micro-ROI change sentinel with micro-jitter robustness."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ava_core.contracts.models import AttentionDecision, NormalizedBox
from ava_core.perception.triggers import TriggerResult
from ava_core.sources.base import LoadedFrame


def union_area(boxes: list[NormalizedBox]) -> float:
    """Compute exact normalized geometric union area of axis-aligned boxes."""
    if not boxes:
        return 0.0
    xs = sorted({v for b in boxes for v in (b.x1, b.x2)})
    total = 0.0
    for x1, x2 in zip(xs, xs[1:]):
        spans = sorted((b.y1, b.y2) for b in boxes if b.x1 < x2 and b.x2 > x1)
        covered = 0.0
        if spans:
            a, z = spans[0]
            for y1, y2 in spans[1:]:
                if y1 > z:
                    covered += z - a
                    a, z = y1, y2
                else:
                    z = max(z, y2)
            covered += z - a
        total += (x2 - x1) * covered
    return total


@dataclass(frozen=True)
class _ChannelAFeatures:
    chroma: np.ndarray  # shape (3,), normalized RGB chromaticity of salient pixels
    sat_top: float
    luma_p50: float
    luma_p95: float


@dataclass
class _RegionState:
    ref_crop: np.ndarray
    ref_ctx: np.ndarray
    ref_ctx_offset: tuple[int, int]  # (roi_y_in_ctx, roi_x_in_ctx)
    ref_a: _ChannelAFeatures
    ref_2x2: np.ndarray
    ref_4x4: np.ndarray
    ref_version: int = 1
    prev_ref_a: _ChannelAFeatures | None = None
    prev_ref_2x2: np.ndarray | None = None
    prev_ref_4x4: np.ndarray | None = None
    prev_confirmed_ts: int | None = None
    pending_count: int = 0
    candidate_start_ts: int | None = None
    last_emit_ts: int | None = None
    episode_seq: int = 0
    oscillating_count: int = 0


def _to_float_rgb(crop: np.ndarray) -> np.ndarray:
    arr = crop.astype(np.float32) / 255.0
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=2)
    return arr[:, :, :3]


def _extract_channel_a(crop: np.ndarray) -> _ChannelAFeatures:
    """Shift-invariant local chromaticity & luminance-quantile features."""
    rgb = _to_float_rgb(crop)
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = cmax - cmin

    luma_p50 = float(np.quantile(luma, 0.50))
    luma_p95 = float(np.quantile(luma, 0.95))

    # Select salient emitter pixels (high-saturation emitters relative to peak, else top-5% brightest)
    sat_max = float(sat.max()) if sat.size else 0.0
    if sat_max >= 0.18:
        mask = sat >= max(0.15, sat_max * 0.50)
    else:
        luma_q90 = float(np.quantile(luma, 0.90))
        mask = luma >= luma_q90

    sel_rgb = rgb[mask]
    if sel_rgb.size == 0:
        sel_rgb = rgb.reshape(-1, 3)
    mean_rgb = sel_rgb.mean(axis=0)
    rgb_sum = float(mean_rgb.sum())
    if rgb_sum > 1e-4:
        chroma = mean_rgb / rgb_sum
    else:
        chroma = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
    sat_top = float(sat[mask].mean()) if mask.any() else float(sat.mean())
    return _ChannelAFeatures(
        chroma=chroma.astype(np.float32),
        sat_top=sat_top,
        luma_p50=luma_p50,
        luma_p95=luma_p95,
    )


def _channel_a_distance(cur: _ChannelAFeatures, ref: _ChannelAFeatures) -> tuple[float, float, float, float]:
    # Weight chromaticity difference by salience so near-black noise does not cause chroma jumps
    sat_weight = min(1.0, max(cur.sat_top, ref.sat_top) / 0.18)
    luma_gate = min(1.0, max(cur.luma_p95, ref.luma_p95) / 0.15)
    chroma_dist = float(np.abs(cur.chroma - ref.chroma).sum()) * sat_weight * luma_gate
    p50_delta = abs(cur.luma_p50 - ref.luma_p50)
    p95_delta = abs(cur.luma_p95 - ref.luma_p95)
    combined = min(1.0, max(chroma_dist * 0.55, p95_delta * 1.05, p50_delta * 1.15))
    return combined, chroma_dist, p50_delta, p95_delta


def _grid_rgb_means(crop: np.ndarray, grid_n: int) -> np.ndarray:
    rgb = _to_float_rgb(crop)
    h, w = rgb.shape[:2]
    rn = min(grid_n, max(1, h))
    cn = min(grid_n, max(1, w))
    re = np.linspace(0, h, rn + 1, dtype=int)
    ce = np.linspace(0, w, cn + 1, dtype=int)
    out = np.zeros((rn, cn, 3), dtype=np.float32)
    for r in range(rn):
        r0, r1 = int(re[r]), max(int(re[r]) + 1, int(re[r + 1]))
        for c in range(cn):
            c0, c1 = int(ce[c]), max(int(ce[c]) + 1, int(ce[c + 1]))
            out[r, c] = rgb[r0:r1, c0:c1].mean(axis=(0, 1))
    return out


def _block_distance(cur_grid: np.ndarray, ref_grid: np.ndarray) -> float:
    if cur_grid.shape != ref_grid.shape:
        return 1.0
    per_cell = np.abs(cur_grid - ref_grid).mean(axis=2)
    return float(min(1.0, 0.45 * float(per_cell.mean()) + 0.55 * float(per_cell.max())))


def _extract_context(
    image: np.ndarray,
    y1: int,
    y2: int,
    x1: int,
    x2: int,
    pad: int,
) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = image.shape[:2]
    cy1 = max(0, y1 - pad)
    cy2 = min(h, y2 + pad)
    cx1 = max(0, x1 - pad)
    cx2 = min(w, x2 + pad)
    return image[cy1:cy2, cx1:cx2], (y1 - cy1, x1 - cx1)


def _align_crop_from_context(
    cur_ctx: np.ndarray,
    cur_off: tuple[int, int],
    ref_ctx: np.ndarray,
    ref_off: tuple[int, int],
    roi_h: int,
    roi_w: int,
    max_shift: int,
) -> tuple[np.ndarray, int, int, float, str]:
    """Estimate bounded micro-jitter (dx, dy) using outer background ring when textured,
    falling back to bounded RGB ROI alignment only within [-max_shift, +max_shift].
    """
    ch, cw = cur_ctx.shape[:2]
    ry0, rx0 = ref_off
    cy0, cx0 = cur_off
    unshifted = cur_ctx[cy0 : cy0 + roi_h, cx0 : cx0 + roi_w]

    if max_shift <= 0 or cur_ctx.shape != ref_ctx.shape:
        return unshifted, 0, 0, 0.0, "disabled_or_shape_mismatch"

    cur_f = _to_float_rgb(cur_ctx)
    ref_f = _to_float_rgb(ref_ctx)

    # Check if outer background border ring has enough texture for independent camera-jitter alignment
    ring_mask = np.ones((ch, cw), dtype=bool)
    ring_mask[ry0 : ry0 + roi_h, rx0 : rx0 + roi_w] = False
    # Shrink valid ring by max_shift so shifted comparisons stay inside context without zero padding
    inner_valid = np.zeros((ch, cw), dtype=bool)
    if ch > 2 * max_shift and cw > 2 * max_shift:
        inner_valid[max_shift : ch - max_shift, max_shift : cw - max_shift] = True
    eval_ring = ring_mask & inner_valid

    use_ring = bool(eval_ring.sum() >= 16 and float(ref_f[eval_ring].std()) >= 0.03)

    best_dx = 0
    best_dy = 0
    best_err = float("inf")
    zero_err = float("inf")

    if use_ring:
        ys_r, xs_r = np.nonzero(eval_ring)
        ref_vals = ref_f[ys_r, xs_r]
        for dy in range(-max_shift, max_shift + 1):
            for dx in range(-max_shift, max_shift + 1):
                cur_vals = cur_f[ys_r + dy, xs_r + dx]
                err = float(np.abs(cur_vals - ref_vals).mean())
                if dx == 0 and dy == 0:
                    zero_err = err
                if err < best_err - 1e-7 or (
                    abs(err - best_err) <= 1e-7 and (abs(dx) + abs(dy)) < (abs(best_dx) + abs(best_dy))
                ):
                    best_err = err
                    best_dx = dx
                    best_dy = dy
        source = "outer_background_ring"
        conf = min(1.0, max(0.0, (zero_err - best_err) / max(zero_err, 1e-4))) if (best_dx or best_dy) else 1.0
    else:
        # Low-texture background (e.g. pitch-black night sky): bounded RGB match strictly within +-max_shift,
        # ONLY if the reference ROI itself has internal texture (never shift a flat uniform reference).
        ref_inner = ref_f[ry0 : ry0 + roi_h, rx0 : rx0 + roi_w]
        if float(ref_inner.std()) < 0.03:
            return unshifted, 0, 0, 0.0, "flat_reference_unshifted"
        for dy in range(-max_shift, max_shift + 1):
            for dx in range(-max_shift, max_shift + 1):
                ny = cy0 + dy
                nx = cx0 + dx
                if ny < 0 or nx < 0 or ny + roi_h > ch or nx + roi_w > cw:
                    continue
                cand = cur_f[ny : ny + roi_h, nx : nx + roi_w]
                err = float(np.abs(cand - ref_inner).mean())
                if dx == 0 and dy == 0:
                    zero_err = err
                if err < best_err - 1e-7 or (
                    abs(err - best_err) <= 1e-7 and (abs(dx) + abs(dy)) < (abs(best_dx) + abs(best_dy))
                ):
                    best_err = err
                    best_dx = dx
                    best_dy = dy
        source = "bounded_rgb_inner_fallback"
        conf = round(0.5 * min(1.0, max(0.0, (zero_err - best_err) / max(zero_err, 1e-4))), 4)

    ny = cy0 + best_dy
    nx = cx0 + best_dx
    if ny < 0 or nx < 0 or ny + roi_h > ch or nx + roi_w > cw:
        return unshifted, 0, 0, 0.0, "out_of_bounds_unshifted"
    return cur_ctx[ny : ny + roi_h, nx : nx + roi_w], best_dx, best_dy, float(conf), source


class ProtectedMicroROISentinel:
    """Detect changes in user/template configured micro-ROIs with micro-jitter resilience.

    Uses two complementary, object-agnostic channels:
    - Channel A: shift-invariant salient RGB chromaticity + luminance quantiles (p50, p95).
    - Channel B: +-max_shift_px context-aligned multi-scale (2x2 + 4x4) RGB spatial block diffs.
    Guarded by dual-threshold hysteresis, locked reference updates (no slow-ramp-absorbing EMA),
    candidate start timestamp backtracking, and short-window oscillation episode suppression.
    """

    def __init__(
        self,
        regions: list[NormalizedBox],
        pixel_delta_threshold: int = 24,
        min_changed_fraction: float = 0.01,
        min_mean_delta: float = 3.0,
        cooldown_ms: int = 0,
        max_total_area_ratio: float = 0.15,
        enter_threshold: float = 0.14,
        exit_threshold: float = 0.085,
        strong_enter_threshold: float = 0.35,
        confirm_frames: int = 2,
        max_shift_px: int = 2,
        oscillation_window_ms: int = 4000,
    ) -> None:
        if not regions:
            raise ValueError("at least one protected ROI is required")
        if pixel_delta_threshold < 0 or pixel_delta_threshold > 255:
            raise ValueError("pixel_delta_threshold must be in [0, 255]")
        if not 0.0 <= min_changed_fraction <= 1.0:
            raise ValueError("min_changed_fraction must be in [0.0, 1.0]")
        if min_mean_delta < 0.0:
            raise ValueError("min_mean_delta must be >= 0.0")
        if cooldown_ms < 0:
            raise ValueError("cooldown_ms must be >= 0")
        if not 0.0 < max_total_area_ratio <= 1.0:
            raise ValueError("max_total_area_ratio must be in (0.0, 1.0]")
        if not 0.0 < enter_threshold <= 1.0 or not 0.0 <= exit_threshold <= enter_threshold:
            raise ValueError("invalid hysteresis thresholds")
        if not enter_threshold <= strong_enter_threshold <= 1.0:
            raise ValueError("strong_enter_threshold must be in [enter_threshold, 1.0]")
        if confirm_frames < 1 or max_shift_px < 0 or oscillation_window_ms < 0:
            raise ValueError("invalid confirmation/alignment/oscillation parameters")
        if union_area(regions) > max_total_area_ratio + 1e-12:
            raise ValueError("protected ROI area cap exceeded")

        normalized: list[NormalizedBox] = []
        seen_ids: set[str] = set()
        for idx, box in enumerate(regions):
            rid = box.region_id or f"protected_{idx}"
            if rid in seen_ids:
                raise ValueError(f"duplicate protected ROI region_id: {rid!r}")
            seen_ids.add(rid)
            normalized.append(box.model_copy(update={"region_id": rid}))

        self.regions = normalized
        self.pixel_delta_threshold = int(pixel_delta_threshold)
        self.min_changed_fraction = float(min_changed_fraction)
        self.min_mean_delta = float(min_mean_delta)
        self.cooldown_ms = int(cooldown_ms)
        self.max_total_area_ratio = float(max_total_area_ratio)
        self.enter_threshold = float(enter_threshold)
        self.exit_threshold = float(exit_threshold)
        self.strong_enter_threshold = float(strong_enter_threshold)
        self.confirm_frames = int(confirm_frames)
        self.max_shift_px = int(max_shift_px)
        self.oscillation_window_ms = int(oscillation_window_ms)
        self.reset()

    @property
    def policy_id(self) -> str:
        return "protected_micro_roi"

    def config_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "regions": [b.model_dump() for b in self.regions],
            "pixel_delta_threshold": self.pixel_delta_threshold,
            "min_changed_fraction": self.min_changed_fraction,
            "min_mean_delta": self.min_mean_delta,
            "cooldown_ms": self.cooldown_ms,
            "max_total_area_ratio": self.max_total_area_ratio,
            "enter_threshold": self.enter_threshold,
            "exit_threshold": self.exit_threshold,
            "strong_enter_threshold": self.strong_enter_threshold,
            "confirm_frames": self.confirm_frames,
            "max_shift_px": self.max_shift_px,
            "oscillation_window_ms": self.oscillation_window_ms,
        }

    def reset(self) -> None:
        self._states: dict[str, _RegionState] = {}

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        del attention
        image = loaded.image
        h, w = image.shape[:2]
        ts = loaded.frame.timestamp_relative_ms
        hits: list[NormalizedBox] = []
        audit: list[dict[str, Any]] = []
        per_region_scores: dict[str, float] = {}
        per_region_raw: dict[str, float] = {}
        context_pad = self.max_shift_px + 4

        for box in self.regions:
            x1 = max(0, min(w - 1, int(round(box.x1 * w))))
            x2 = max(x1 + 1, min(w, int(round(box.x2 * w))))
            y1 = max(0, min(h - 1, int(round(box.y1 * h))))
            y2 = max(y1 + 1, min(h, int(round(box.y2 * h))))
            roi_h, roi_w = y2 - y1, x2 - x1
            crop = image[y1:y2, x1:x2]
            ctx, ctx_off = _extract_context(image, y1, y2, x1, x2, context_pad)
            key = box.region_id or ""
            state = self._states.get(key)

            if state is None or state.ref_crop.shape != crop.shape:
                self._states[key] = _RegionState(
                    ref_crop=crop.copy(),
                    ref_ctx=ctx.copy(),
                    ref_ctx_offset=ctx_off,
                    ref_a=_extract_channel_a(crop),
                    ref_2x2=_grid_rgb_means(crop, 2),
                    ref_4x4=_grid_rgb_means(crop, 4),
                    ref_version=1,
                )
                audit.append(
                    {
                        "region_id": key,
                        "status": "initialized",
                        "reference_version": 1,
                        "reference_update_reason": "initial_frame",
                    }
                )
                continue

            # Channel B: context-aligned multi-scale 2x2 + 4x4 RGB spatial block distance
            aligned_crop, dx, dy, align_conf, align_src = _align_crop_from_context(
                cur_ctx=ctx,
                cur_off=ctx_off,
                ref_ctx=state.ref_ctx,
                ref_off=state.ref_ctx_offset,
                roi_h=roi_h,
                roi_w=roi_w,
                max_shift=self.max_shift_px,
            )
            cur_2x2 = _grid_rgb_means(aligned_crop, 2)
            cur_4x4 = _grid_rgb_means(aligned_crop, 4)
            dist_2x2 = _block_distance(cur_2x2, state.ref_2x2)
            dist_4x4 = _block_distance(cur_4x4, state.ref_4x4)
            channel_b_dist = max(dist_2x2, dist_4x4)

            # Channel A: shift-invariant salient chromaticity + luma quantiles (computed on aligned crop)
            cur_a = _extract_channel_a(aligned_crop)
            channel_a_dist, chroma_dist, p50_delta, p95_delta = _channel_a_distance(cur_a, state.ref_a)

            # Raw aligned pixel mean delta preserved for audit telemetry
            raw_delta = np.abs(aligned_crop.astype(np.int16) - state.ref_crop.astype(np.int16))
            raw_mean_delta = float(raw_delta.mean())

            combined = min(1.0, max(channel_a_dist, channel_b_dist))

            # Dual-threshold hysteresis state machine (NEVER uses unconditional EMA on ref!)
            strong_trigger = combined >= self.strong_enter_threshold
            if combined >= self.enter_threshold:
                if state.pending_count == 0:
                    state.candidate_start_ts = ts
                state.pending_count += 1
            elif combined < self.exit_threshold:
                state.pending_count = 0
                state.candidate_start_ts = None

            confirmed = strong_trigger or (state.pending_count >= self.confirm_frames)

            # Check if confirmed state is merely oscillating back to previous steady state within window
            is_oscillating = False
            if (
                confirmed
                and self.oscillation_window_ms > 0
                and state.prev_ref_a is not None
                and state.prev_ref_2x2 is not None
                and state.prev_ref_4x4 is not None
                and state.prev_confirmed_ts is not None
                and (ts - state.prev_confirmed_ts) <= self.oscillation_window_ms
            ):
                prev_a_d, _, _, _ = _channel_a_distance(cur_a, state.prev_ref_a)
                prev_b_d = max(
                    _block_distance(cur_2x2, state.prev_ref_2x2),
                    _block_distance(cur_4x4, state.prev_ref_4x4),
                )
                if max(prev_a_d, prev_b_d) < self.enter_threshold:
                    is_oscillating = True

            cooldown_ok = state.last_emit_ts is None or (ts - state.last_emit_ts) >= self.cooldown_ms
            cand_start = state.candidate_start_ts if state.candidate_start_ts is not None else ts

            if confirmed and is_oscillating:
                # Blinking back and forth between two recent steady states -> same episode, no packet flood
                state.oscillating_count += 1
                state.prev_ref_a, state.prev_ref_2x2, state.prev_ref_4x4 = (
                    state.ref_a,
                    state.ref_2x2,
                    state.ref_4x4,
                )
                state.prev_confirmed_ts = ts
                state.ref_crop = aligned_crop.copy()
                state.ref_ctx = ctx.copy()
                state.ref_ctx_offset = ctx_off
                state.ref_a = cur_a
                state.ref_2x2 = cur_2x2
                state.ref_4x4 = cur_4x4
                state.ref_version += 1
                state.pending_count = 0
                state.candidate_start_ts = None
                audit.append(
                    {
                        "region_id": key,
                        "status": "oscillating_same_episode",
                        "episode_id": f"{key}:ep{state.episode_seq}",
                        "episode_action": "oscillating_same_episode",
                        "oscillating_same_episode_count": state.oscillating_count,
                        "alignment_dx": dx,
                        "alignment_dy": dy,
                        "alignment_confidence": round(align_conf, 4),
                        "alignment_source": align_src,
                        "channel_a_chroma_distance": round(chroma_dist, 6),
                        "channel_a_luma_p50_delta": round(p50_delta, 6),
                        "channel_a_luma_p95_delta": round(p95_delta, 6),
                        "channel_b_spatial_2x2_distance": round(dist_2x2, 6),
                        "channel_b_spatial_4x4_distance": round(dist_4x4, 6),
                        "normalized_score": round(combined, 6),
                        "raw_mean_delta": round(raw_mean_delta, 4),
                        "reference_version": state.ref_version,
                        "reference_update_reason": "oscillation_state_flip",
                    }
                )
            elif confirmed and cooldown_ok:
                state.episode_seq += 1
                state.oscillating_count = 0
                state.prev_ref_a, state.prev_ref_2x2, state.prev_ref_4x4 = (
                    state.ref_a,
                    state.ref_2x2,
                    state.ref_4x4,
                )
                state.prev_confirmed_ts = ts
                state.ref_crop = aligned_crop.copy()
                state.ref_ctx = ctx.copy()
                state.ref_ctx_offset = ctx_off
                state.ref_a = cur_a
                state.ref_2x2 = cur_2x2
                state.ref_4x4 = cur_4x4
                state.ref_version += 1
                confirm_used = state.pending_count
                state.pending_count = 0
                state.candidate_start_ts = None
                state.last_emit_ts = ts

                hits.append(box)
                per_region_scores[key] = round(combined, 6)
                per_region_raw[key] = round(raw_mean_delta, 4)
                audit.append(
                    {
                        "region_id": key,
                        "status": "triggered",
                        "episode_id": f"{key}:ep{state.episode_seq}",
                        "episode_action": "start",
                        "candidate_start_timestamp": cand_start,
                        "confirm_count": confirm_used,
                        "strong_trigger_reason": "strong_enter_threshold" if strong_trigger else None,
                        "enter_threshold": self.enter_threshold,
                        "exit_threshold": self.exit_threshold,
                        "alignment_dx": dx,
                        "alignment_dy": dy,
                        "alignment_confidence": round(align_conf, 4),
                        "alignment_source": align_src,
                        "channel_a_chroma_distance": round(chroma_dist, 6),
                        "channel_a_luma_p50_delta": round(p50_delta, 6),
                        "channel_a_luma_p95_delta": round(p95_delta, 6),
                        "channel_b_spatial_2x2_distance": round(dist_2x2, 6),
                        "channel_b_spatial_4x4_distance": round(dist_4x4, 6),
                        "normalized_score": round(combined, 6),
                        "raw_mean_delta": round(raw_mean_delta, 4),
                        "reference_version": state.ref_version,
                        "reference_update_reason": "confirmed_state_transition",
                    }
                )
            else:
                status = (
                    "cooldown"
                    if confirmed
                    else ("pending_confirmation" if state.pending_count > 0 else "unchanged")
                )
                audit.append(
                    {
                        "region_id": key,
                        "status": status,
                        "candidate_start_timestamp": state.candidate_start_ts,
                        "confirm_count": state.pending_count,
                        "enter_threshold": self.enter_threshold,
                        "exit_threshold": self.exit_threshold,
                        "alignment_dx": dx,
                        "alignment_dy": dy,
                        "alignment_confidence": round(align_conf, 4),
                        "alignment_source": align_src,
                        "channel_a_chroma_distance": round(chroma_dist, 6),
                        "channel_a_luma_p50_delta": round(p50_delta, 6),
                        "channel_a_luma_p95_delta": round(p95_delta, 6),
                        "channel_b_spatial_2x2_distance": round(dist_2x2, 6),
                        "channel_b_spatial_4x4_distance": round(dist_4x4, 6),
                        "normalized_score": round(combined, 6),
                        "raw_mean_delta": round(raw_mean_delta, 4),
                        "reference_version": state.ref_version,
                        "reference_update_reason": "none",
                    }
                )

        if not hits:
            max_norm = max((a.get("normalized_score", 0.0) for a in audit), default=0.0)
            max_raw = max((a.get("raw_mean_delta", 0.0) for a in audit), default=0.0)
            reason = (
                "protected_roi_oscillating_suppressed"
                if any(a.get("status") == "oscillating_same_episode" for a in audit)
                else (
                    "protected_roi_pending_confirmation"
                    if any(a.get("status") == "pending_confirmation" for a in audit)
                    else "protected_roi_no_change"
                )
            )
            return TriggerResult(
                triggered=False,
                change_score=round(max_norm, 6),
                reason=reason,
                metadata={
                    "protected_roi_checks": audit,
                    "raw_mean_delta": round(max_raw, 4),
                },
            )

        union_box = NormalizedBox(
            x1=min(b.x1 for b in hits),
            y1=min(b.y1 for b in hits),
            x2=max(b.x2 for b in hits),
            y2=max(b.y2 for b in hits),
            region_id="protected_union",
        )
        best_norm = max(per_region_scores.values())
        best_raw = max(per_region_raw.values())
        return TriggerResult(
            triggered=True,
            change_score=round(best_norm, 6),
            event_type="protected_micro_roi_change",
            reason=f"protected_regions={len(hits)}",
            region=union_box,
            regions=hits,
            protected_regions=hits,
            region_ids=[b.region_id or "" for b in hits],
            attribution_candidates=["protected_micro_roi"],
            metadata={
                "protected_roi_checks": audit,
                "raw_mean_delta": round(best_raw, 4),
                "per_region_scores": per_region_scores,
                "per_region_raw_mean_delta": per_region_raw,
            },
        )
