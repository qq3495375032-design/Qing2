"""Explicitly configured protected micro-ROI change sentinel."""

from __future__ import annotations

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


class ProtectedMicroROISentinel:
    """Detect changes only in user/template configured regions; does not infer semantics."""

    def __init__(
        self,
        regions: list[NormalizedBox],
        pixel_delta_threshold: int = 24,
        min_changed_fraction: float = 0.01,
        min_mean_delta: float = 3.0,
        cooldown_ms: int = 0,
        max_total_area_ratio: float = 0.15,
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
        }

    def reset(self) -> None:
        self.refs: dict[str, np.ndarray] = {}
        self.last: dict[str, int] = {}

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

        for box in self.regions:
            x1 = max(0, min(w - 1, int(round(box.x1 * w))))
            x2 = max(x1 + 1, min(w, int(round(box.x2 * w))))
            y1 = max(0, min(h - 1, int(round(box.y1 * h))))
            y2 = max(y1 + 1, min(h, int(round(box.y2 * h))))
            crop = image[y1:y2, x1:x2]
            key = box.region_id or ""
            ref = self.refs.get(key)
            if ref is None or ref.shape != crop.shape:
                self.refs[key] = crop.copy()
                audit.append({"region_id": key, "status": "initialized"})
                continue

            delta = np.abs(crop.astype(np.int16) - ref.astype(np.int16))
            pixel_max = delta.max(axis=2) if delta.ndim == 3 else delta
            fraction = float((pixel_max >= self.pixel_delta_threshold).mean())
            raw_mean = float(delta.mean())
            norm_score = min(1.0, max(0.0, raw_mean / 255.0))
            changed = (
                fraction >= self.min_changed_fraction
                and raw_mean >= self.min_mean_delta
            )

            if changed and ts - self.last.get(key, -(10**12)) >= self.cooldown_ms:
                hits.append(box)
                self.refs[key] = crop.copy()
                self.last[key] = ts
                per_region_scores[key] = round(norm_score, 6)
                per_region_raw[key] = round(raw_mean, 4)
                audit.append(
                    {
                        "region_id": key,
                        "status": "triggered",
                        "changed_fraction": round(fraction, 6),
                        "raw_mean_delta": round(raw_mean, 4),
                        "normalized_score": round(norm_score, 6),
                    }
                )
            else:
                audit.append(
                    {
                        "region_id": key,
                        "status": "cooldown" if changed else "unchanged",
                        "changed_fraction": round(fraction, 6),
                        "raw_mean_delta": round(raw_mean, 4),
                        "normalized_score": round(norm_score, 6),
                    }
                )

        if not hits:
            max_norm = max((a.get("normalized_score", 0.0) for a in audit), default=0.0)
            max_raw = max((a.get("raw_mean_delta", 0.0) for a in audit), default=0.0)
            return TriggerResult(
                triggered=False,
                change_score=round(max_norm, 6),
                reason="protected_roi_no_change",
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
