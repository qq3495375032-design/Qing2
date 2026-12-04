"""Lightweight, object-agnostic visibility and optical quality diagnostics (read-only)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ava_core.contracts.models import NormalizedBox


def _to_luma(rgb: np.ndarray) -> np.ndarray:
    arr = rgb.astype(np.float32) / 255.0
    if arr.ndim == 3:
        return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return arr


def assess_optical_quality(
    image: np.ndarray,
    target_boxes: list[NormalizedBox] | None = None,
    dark_luma_threshold: float = 0.08,
    dark_std_threshold: float = 0.025,
    highlight_threshold: int = 250,
    grid_rows: int = 8,
    grid_cols: int = 12,
) -> dict[str, Any]:
    """Compute deterministic luminance, contrast, dark unobservability, highlight, and blur diagnostics.

    Read-only diagnostic helper: NEVER blocks or suppresses perception branches, and NEVER
    equates low visibility with "no object / scene safe".
    """
    h, w = image.shape[:2]
    step = 4 if (h >= 240 and w >= 320) else (2 if (h >= 120 and w >= 160) else 1)
    sub = image[::step, ::step]
    luma = _to_luma(sub)
    sh, sw = luma.shape

    mean_luminance = float(luma.mean()) if luma.size else 0.0

    # Block-level luminance and local contrast (trim to clean multiples for vectorized reshape)
    rows = min(grid_rows, max(1, sh))
    cols = min(grid_cols, max(1, sw))
    bh = max(1, sh // rows)
    bw = max(1, sw // cols)
    cropped = luma[: rows * bh, : cols * bw]
    blocks = cropped.reshape(rows, bh, cols, bw).transpose(0, 2, 1, 3)
    block_means = blocks.mean(axis=(2, 3))
    block_stds = blocks.std(axis=(2, 3))

    local_contrast = float(block_stds.mean())
    dark_blocks = (block_means < dark_luma_threshold) & (block_stds < dark_std_threshold)
    unobservable_dark_fraction = float(dark_blocks.mean())

    # Highlight clipping & bright bloom / glare indicator
    if sub.ndim == 3:
        max_chan = sub.max(axis=2)
    else:
        max_chan = sub
    highlight_clipped_fraction = float((max_chan >= highlight_threshold).mean())
    bright_halo_fraction = float((luma >= 0.72).mean())

    # Edge strength (first-order gradient)
    if sh >= 3 and sw >= 3:
        dx = np.abs(luma[:, 1:] - luma[:, :-1]).mean()
        dy = np.abs(luma[1:, :] - luma[:-1, :]).mean()
        edge_strength = float(0.5 * (dx + dy))
        lap = np.abs(
            4.0 * luma[1:-1, 1:-1]
            - luma[:-2, 1:-1]
            - luma[2:, 1:-1]
            - luma[1:-1, :-2]
            - luma[1:-1, 2:]
        )
        # Assess blur ONLY on textured blocks so a sharp solid-color wall is not mislabeled blurry
        textured_mask = block_stds >= 0.04
        blur_confidence = float(textured_mask.mean())
        if blur_confidence >= 0.10:
            lap_crop = lap[: rows * max(1, (sh - 2) // rows), : cols * max(1, (sw - 2) // cols)]
            if lap_crop.size > 0 and (sh - 2) >= rows and (sw - 2) >= cols:
                lbh = (sh - 2) // rows
                lbw = (sw - 2) // cols
                lap_blocks = lap_crop.reshape(rows, lbh, cols, lbw).transpose(0, 2, 1, 3)
                lap_block_energy = lap_blocks.mean(axis=(2, 3))
                blur_indicator = float(lap_block_energy[textured_mask].mean())
            else:
                blur_indicator = float(lap.mean())
        else:
            blur_indicator = -1.0  # not_assessable due to low scene texture
    else:
        edge_strength = 0.0
        blur_indicator = -1.0
        blur_confidence = 0.0

    # Glare / bloom indicator: significant clipped highlights combined with wide bright halo spread
    # or clipped highlights accompanied by soft/smeared edges
    if highlight_clipped_fraction >= 0.015:
        sharpness_ratio = edge_strength / max(local_contrast, 0.02)
        bloom_penalty = max(0.0, bright_halo_fraction - highlight_clipped_fraction)
        glare_or_bloom_indicator = min(
            1.0,
            highlight_clipped_fraction * 2.0 + bloom_penalty * 0.8 + (0.20 if sharpness_ratio < 0.22 else 0.0),
        )
    else:
        glare_or_bloom_indicator = 0.0

    # Optional per-target-ROI dark check
    target_roi_dark_fraction = 0.0
    if target_boxes:
        dark_hits = 0
        for box in target_boxes:
            x1 = max(0, min(w - 1, int(round(box.x1 * w))))
            x2 = max(x1 + 1, min(w, int(round(box.x2 * w))))
            y1 = max(0, min(h - 1, int(round(box.y1 * h))))
            y2 = max(y1 + 1, min(h, int(round(box.y2 * h))))
            roi_luma = _to_luma(image[y1:y2, x1:x2])
            if float(roi_luma.mean()) < dark_luma_threshold and float(roi_luma.std()) < dark_std_threshold:
                dark_hits += 1
        target_roi_dark_fraction = dark_hits / float(len(target_boxes))

    flags: list[str] = []
    if unobservable_dark_fraction >= 0.65:
        flags.append("low_light_unobservable")
    elif unobservable_dark_fraction >= 0.45:
        flags.append("low_light_partial_unobservable")
    if target_roi_dark_fraction > 0.0:
        flags.append("target_roi_in_dark_zone")
    if highlight_clipped_fraction >= 0.04 or glare_or_bloom_indicator >= 0.18:
        flags.append("optical_glare_or_blur_degraded")
    elif blur_confidence >= 0.20 and 0.0 <= blur_indicator < 0.014:
        flags.append("optical_glare_or_blur_degraded")

    if "low_light_unobservable" in flags:
        status = "unobservable"
    elif flags:
        status = "degraded"
    else:
        status = "nominal"

    return {
        "mean_luminance": round(mean_luminance, 6),
        "local_contrast": round(local_contrast, 6),
        "unobservable_dark_fraction": round(unobservable_dark_fraction, 6),
        "target_roi_dark_fraction": round(target_roi_dark_fraction, 6),
        "highlight_clipped_fraction": round(highlight_clipped_fraction, 6),
        "edge_strength": round(edge_strength, 6),
        "blur_indicator": round(blur_indicator, 6) if blur_indicator >= 0.0 else None,
        "blur_indicator_confidence": round(blur_confidence, 6),
        "glare_or_bloom_indicator": round(glare_or_bloom_indicator, 6),
        "observation_status": status,
        "flags": flags,
    }
