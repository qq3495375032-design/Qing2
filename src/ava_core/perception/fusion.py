"""Experimental pluggable perception fusion layer (feature branch only)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from ava_core.contracts.models import AttentionDecision, NormalizedBox
from ava_core.perception.protected_roi import union_area
from ava_core.perception.triggers import TriggerPolicy, TriggerResult
from ava_core.perception.visibility import assess_optical_quality
from ava_core.sources.base import LoadedFrame


class SceneProfile(str, Enum):
    UI_STATEFUL = "ui_stateful"
    FIXED_CAMERA_OUTDOOR = "fixed_camera_outdoor"
    HANDHELD_MOVING = "handheld_moving"


DEFAULT_BRANCHES: dict[SceneProfile, dict[str, bool]] = {
    SceneProfile.UI_STATEFUL: {
        "hybrid_attention_v1": True,
        "motion_trajectory": False,
        "protected_micro_roi": True,  # auto-disabled if no protected_branch configured
    },
    SceneProfile.FIXED_CAMERA_OUTDOOR: {
        "hybrid_attention_v1": True,
        "motion_trajectory": True,
        "protected_micro_roi": True,  # auto-disabled if no protected_branch configured
    },
    SceneProfile.HANDHELD_MOVING: {
        "hybrid_attention_v1": True,
        "motion_trajectory": True,
        # Static-coordinate protected ROI is unsafe under camera motion unless explicitly overridden.
        "protected_micro_roi": False,
    },
}

# Initial heuristic weights for cross-branch priority ranking; NOT yet statistically calibrated on hold-out data.
DEFAULT_PRIORITY_WEIGHTS: dict[str, float] = {
    "hybrid_attention_v1": 2.5,
    "motion_trajectory": 1.5,
    "protected_micro_roi": 3.0,
}


@dataclass(frozen=True)
class Candidate:
    branch: str
    event_type: str
    box: NormalizedBox | None
    score: float
    timestamp_ms: int
    source_key: str
    protected: bool = False
    global_shift: bool = False
    priority_score: float = 0.0
    track_id: str | None = None
    supporting_branches: tuple[str, ...] = ()
    source_keys: tuple[str, ...] = ()
    source_event_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class BudgetResult:
    selected: tuple[Candidate, ...]
    suppressed: tuple[Candidate, ...]
    full_frame_fallback: bool
    pixel_ratio: float
    protected_area_ratio: float
    audit: tuple[dict[str, Any], ...]
    export_mode: str = "foveated_thumb_plus_rois"
    export_boxes: tuple[NormalizedBox, ...] = ()
    export_roi_mapping: tuple[dict[str, Any], ...] = ()
    global_shift_full: bool = False
    global_width: int = 320
    unique_pixel_coverage_ratio: float = 0.0
    exported_payload_pixel_ratio: float = 0.0


@dataclass(frozen=True)
class _ServedRecord:
    branch: str
    event_type: str
    track_id: str | None
    box: NormalizedBox | None
    timestamp_ms: int
    frame_seq: int = 0


def _union_pixels(boxes: list[NormalizedBox], width: int, height: int) -> int:
    if not boxes:
        return 0
    mask = np.zeros((height, width), dtype=bool)
    for b in boxes:
        x1 = max(0, min(width - 1, int(round(b.x1 * width))))
        x2 = max(x1 + 1, min(width, int(round(b.x2 * width))))
        y1 = max(0, min(height - 1, int(round(b.y1 * height))))
        y2 = max(y1 + 1, min(height, int(round(b.y2 * height))))
        mask[y1:y2, x1:x2] = True
    return int(mask.sum())


def _payload_pixels(boxes: list[NormalizedBox], width: int, height: int) -> int:
    """Sum of individual cropped ROI pixel areas (counts overlap across separately exported crops)."""
    total = 0
    for b in boxes:
        x1 = max(0, min(width - 1, int(round(b.x1 * width))))
        x2 = max(x1 + 1, min(width, int(round(b.x2 * width))))
        y1 = max(0, min(height - 1, int(round(b.y1 * height))))
        y2 = max(y1 + 1, min(height, int(round(b.y2 * height))))
        total += (x2 - x1) * (y2 - y1)
    return int(total)


def _spatial_identity_key(c: Candidate) -> tuple[str, str, str]:
    if c.track_id is not None:
        return (c.branch, c.event_type, f"track:{c.track_id}")
    if c.box is not None:
        cx, cy = c.box.center
        return (c.branch, c.event_type, f"cell:{int(cx * 6)}:{int(cy * 6)}")
    return (c.branch, c.event_type, c.source_key)


def _prepare_group_export_boxes(
    candidates: list[Candidate],
    pad_ratio: float,
    merge_gap_ratio: float,
    id_prefix: str,
    protected: bool,
) -> tuple[list[NormalizedBox], list[dict[str, Any]]]:
    """Pad and merge ROI boxes strictly within a single group while preserving candidate mapping."""
    if not candidates:
        return [], []
    pad = max(0.0, float(pad_ratio))
    work: list[dict[str, Any]] = []
    for c in candidates:
        if c.box is None:
            continue
        x1 = max(0.0, c.box.x1 - pad)
        y1 = max(0.0, c.box.y1 - pad)
        x2 = min(1.0, c.box.x2 + pad)
        y2 = min(1.0, c.box.y2 + pad)
        if x2 <= x1 or y2 <= y1:
            continue
        branches = set(c.supporting_branches or (c.branch,))
        keys = set(c.source_keys or (c.source_key,))
        ev_types = set(c.source_event_types or (c.event_type,))
        work.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "branches": branches,
                "keys": keys,
                "ev_types": ev_types,
            }
        )

    if merge_gap_ratio >= 0.0 and len(work) > 1:
        gap = float(merge_gap_ratio)
        merged = True
        while merged and len(work) > 1:
            merged = False
            next_work: list[dict[str, Any]] = []
            used = [False] * len(work)
            for i in range(len(work)):
                if used[i]:
                    continue
                cur = dict(work[i])
                cur["branches"] = set(cur["branches"])
                cur["keys"] = set(cur["keys"])
                cur["ev_types"] = set(cur["ev_types"])
                used[i] = True
                changed = True
                while changed:
                    changed = False
                    for j in range(i + 1, len(work)):
                        if used[j]:
                            continue
                        other = work[j]
                        if not (
                            cur["x2"] + gap < other["x1"]
                            or other["x2"] + gap < cur["x1"]
                            or cur["y2"] + gap < other["y1"]
                            or other["y2"] + gap < cur["y1"]
                        ):
                            cur["x1"] = min(cur["x1"], other["x1"])
                            cur["y1"] = min(cur["y1"], other["y1"])
                            cur["x2"] = max(cur["x2"], other["x2"])
                            cur["y2"] = max(cur["y2"], other["y2"])
                            cur["branches"] |= other["branches"]
                            cur["keys"] |= other["keys"]
                            cur["ev_types"] |= other["ev_types"]
                            used[j] = True
                            changed = True
                            merged = True
                next_work.append(cur)
            work = next_work

    boxes: list[NormalizedBox] = []
    mapping: list[dict[str, Any]] = []
    for idx, item in enumerate(work):
        rid = f"{id_prefix}_{idx}"
        box = NormalizedBox(
            x1=round(item["x1"], 6),
            y1=round(item["y1"], 6),
            x2=round(item["x2"], 6),
            y2=round(item["y2"], 6),
            region_id=rid,
        )
        boxes.append(box)
        mapping.append(
            {
                "export_region_id": rid,
                "protected": protected,
                "box": box.model_dump(),
                "supporting_branches": sorted(item["branches"]),
                "source_keys": sorted(item["keys"]),
                "source_event_types": sorted(item["ev_types"]),
            }
        )
    return boxes, mapping


class ROIBudgetGuard:
    """Single authoritative ROI arbitration, cooldown, and export pixel budget guard."""

    def __init__(
        self,
        max_rois: int = 3,
        budget_ratio: float = 0.85,
        protected_area_cap: float = 0.15,
        global_width: int = 320,
        cooldown_ms: int = 1000,
        cooldown_frames: int | None = None,
        breakthrough: float = 0.90,
        yield_after_frames: int = 2,
        cooldown_iou_threshold: float = 0.40,
        fragment_overlap_iou_threshold: float = 0.35,
        dedup_iou_threshold: float = 0.50,
        roi_pad_ratio: float = 0.025,
        roi_merge_gap_ratio: float = 0.04,
        branch_priority_weights: dict[str, float] | None = None,
    ) -> None:
        resolved_cooldown_frames = 0 if cooldown_frames is None else int(cooldown_frames)
        if (
            max_rois < 1
            or not 0.0 < budget_ratio <= 1.0
            or not 0.0 <= protected_area_cap <= 1.0
            or global_width < 1
            or cooldown_ms < 0
            or resolved_cooldown_frames < 0
            or not 0.0 <= breakthrough <= 1.0
            or yield_after_frames < 1
            or not 0.0 <= cooldown_iou_threshold <= 1.0
            or not 0.0 <= fragment_overlap_iou_threshold <= 1.0
            or not 0.0 <= dedup_iou_threshold <= 1.0
            or roi_pad_ratio < 0.0
        ):
            raise ValueError("invalid ROI budget settings")
        self.max_rois = int(max_rois)
        self.budget_ratio = float(budget_ratio)
        self.protected_area_cap = float(protected_area_cap)
        self.global_width = int(global_width)
        self.cooldown_ms = int(cooldown_ms)
        self.cooldown_frames = resolved_cooldown_frames
        self.breakthrough = float(breakthrough)
        self.yield_after_frames = int(yield_after_frames)
        self.cooldown_iou_threshold = float(cooldown_iou_threshold)
        self.fragment_overlap_iou_threshold = float(fragment_overlap_iou_threshold)
        self.dedup_iou_threshold = float(dedup_iou_threshold)
        self.roi_pad_ratio = float(roi_pad_ratio)
        self.roi_merge_gap_ratio = float(roi_merge_gap_ratio)
        self.branch_priority_weights = dict(DEFAULT_PRIORITY_WEIGHTS)
        if branch_priority_weights:
            self.branch_priority_weights.update(
                {str(k): float(v) for k, v in branch_priority_weights.items()}
            )
        self.reset()

    def reset(self) -> None:
        self._served_records: list[_ServedRecord] = []
        self._served_spatial_keys: set[tuple[str, str, str]] = set()
        self._leader_key: tuple[str, str, str] | None = None
        self._leader_streak: int = 0
        self._frame_seq: int = 0

    def config_dict(self) -> dict[str, Any]:
        return {
            "max_rois": self.max_rois,
            "budget_ratio": self.budget_ratio,
            "protected_area_cap": self.protected_area_cap,
            "global_width": self.global_width,
            "cooldown_ms": self.cooldown_ms,
            "cooldown_frames": self.cooldown_frames,
            "breakthrough": self.breakthrough,
            "yield_after_frames": self.yield_after_frames,
            "cooldown_iou_threshold": self.cooldown_iou_threshold,
            "fragment_overlap_iou_threshold": self.fragment_overlap_iou_threshold,
            "dedup_iou_threshold": self.dedup_iou_threshold,
            "roi_pad_ratio": self.roi_pad_ratio,
            "roi_merge_gap_ratio": self.roi_merge_gap_ratio,
            "branch_priority_weights": dict(sorted(self.branch_priority_weights.items())),
        }

    def calibrate_priority(self, branch: str, normalized_score: float) -> float:
        weight = self.branch_priority_weights.get(branch, 1.0)
        return round(min(1.0, max(0.0, float(normalized_score) * weight)), 6)

    def _with_priority(self, c: Candidate) -> Candidate:
        prio = c.priority_score if c.priority_score > 0.0 else self.calibrate_priority(c.branch, c.score)
        return Candidate(
            branch=c.branch,
            event_type=c.event_type,
            box=c.box,
            score=min(1.0, max(0.0, float(c.score))),
            timestamp_ms=c.timestamp_ms,
            source_key=c.source_key,
            protected=c.protected,
            global_shift=c.global_shift,
            priority_score=prio,
            track_id=c.track_id,
            supporting_branches=c.supporting_branches or (c.branch,),
            source_keys=c.source_keys or (c.source_key,),
            source_event_types=c.source_event_types or (c.event_type,),
        )

    def _in_cooldown(self, c: Candidate) -> bool:
        if self.cooldown_ms <= 0 and self.cooldown_frames <= 0:
            return False
        for rec in self._served_records:
            elapsed_ms = c.timestamp_ms - rec.timestamp_ms
            frames_since = self._frame_seq - rec.frame_seq
            in_window = (
                (self.cooldown_ms > 0 and elapsed_ms <= self.cooldown_ms)
                or (self.cooldown_frames > 0 and frames_since < self.cooldown_frames)
            )
            if not in_window:
                continue
            if rec.branch != c.branch or rec.event_type != c.event_type:
                continue
            if c.track_id is not None and rec.track_id is not None:
                if c.track_id == rec.track_id:
                    return True
                # Different track_id only bypasses cooldown when spatially distinct (blocks split fragments)
                if c.box is not None and rec.box is not None:
                    if c.box.iou(rec.box) >= self.fragment_overlap_iou_threshold:
                        return True
                continue
            if c.box is not None and rec.box is not None:
                if c.box.iou(rec.box) >= self.cooldown_iou_threshold:
                    return True
        return False

    def _cluster_ordinary(
        self,
        eligible: list[Candidate],
        audit: list[dict[str, Any]],
    ) -> list[Candidate]:
        ordered = sorted(eligible, key=lambda c: (-c.priority_score, -c.score, c.branch, c.source_key))
        clusters: list[Candidate] = []
        for c in ordered:
            merged_idx: int | None = None
            if c.box is not None:
                for idx, existing in enumerate(clusters):
                    if existing.box is not None and c.box.iou(existing.box) >= self.dedup_iou_threshold:
                        merged_idx = idx
                        break
            if merged_idx is None:
                clusters.append(c)
            else:
                ex = clusters[merged_idx]
                assert ex.box is not None and c.box is not None
                merged_box = NormalizedBox(
                    x1=min(ex.box.x1, c.box.x1),
                    y1=min(ex.box.y1, c.box.y1),
                    x2=max(ex.box.x2, c.box.x2),
                    y2=max(ex.box.y2, c.box.y2),
                    region_id=ex.box.region_id,
                )
                clusters[merged_idx] = Candidate(
                    branch=ex.branch,
                    event_type=ex.event_type,
                    box=merged_box,
                    score=max(ex.score, c.score),
                    timestamp_ms=ex.timestamp_ms,
                    source_key=ex.source_key,
                    protected=False,
                    global_shift=ex.global_shift or c.global_shift,
                    priority_score=max(ex.priority_score, c.priority_score),
                    track_id=ex.track_id or c.track_id,
                    supporting_branches=tuple(sorted(set(ex.supporting_branches) | set(c.supporting_branches))),
                    source_keys=tuple(sorted(set(ex.source_keys) | set(c.source_keys))),
                    source_event_types=tuple(sorted(set(ex.source_event_types) | set(c.source_event_types))),
                )
                audit.append(
                    {
                        "branch": c.branch,
                        "event_type": c.event_type,
                        "source_key": c.source_key,
                        "score": round(c.score, 6),
                        "priority_score": round(c.priority_score, 6),
                        "decision": "merged_cross_branch",
                        "merged_into": ex.source_key,
                    }
                )
        return clusters

    def _build_export_plan(
        self,
        selected_protected: list[Candidate],
        selected_ordinary: list[Candidate],
    ) -> tuple[list[NormalizedBox], list[dict[str, Any]]]:
        p_boxes, p_map = _prepare_group_export_boxes(
            selected_protected,
            pad_ratio=self.roi_pad_ratio,
            merge_gap_ratio=self.roi_merge_gap_ratio,
            id_prefix="protected_export",
            protected=True,
        )
        o_boxes, o_map = _prepare_group_export_boxes(
            selected_ordinary,
            pad_ratio=self.roi_pad_ratio,
            merge_gap_ratio=self.roi_merge_gap_ratio,
            id_prefix="ordinary_export",
            protected=False,
        )
        return p_boxes + o_boxes, p_map + o_map

    def select(self, candidates: list[Candidate], width: int, height: int) -> BudgetResult:
        self._frame_seq += 1
        prepared = [self._with_priority(c) for c in candidates]
        protected = [c for c in prepared if c.protected]
        global_shifts = [c for c in prepared if c.global_shift]
        regionless = [c for c in prepared if not c.protected and not c.global_shift and c.box is None]
        ordinary = [c for c in prepared if not c.protected and not c.global_shift and c.box is not None]

        p_boxes_raw = [c.box for c in protected if c.box is not None]
        p_area = union_area(p_boxes_raw)
        if p_area > self.protected_area_cap + 1e-12:
            raise ValueError("protected ROI area cap exceeded")

        audit: list[dict[str, Any]] = []
        full_px = width * height

        # P0: Global layout shifts must NEVER be dropped by the ordinary ROI budget trimming loop.
        if global_shifts:
            selected_all = sorted(
                global_shifts + protected,
                key=lambda c: (0 if c.global_shift else 1, -c.priority_score, c.branch, c.source_key),
            )
            suppressed = tuple(c for c in prepared if c not in selected_all)
            for c in selected_all:
                audit.append(
                    {
                        "branch": c.branch,
                        "event_type": c.event_type,
                        "source_key": c.source_key,
                        "score": round(c.score, 6),
                        "priority_score": round(c.priority_score, 6),
                        "decision": "selected_global_shift",
                    }
                )
            for c in suppressed:
                audit.append(
                    {
                        "branch": c.branch,
                        "event_type": c.event_type,
                        "source_key": c.source_key,
                        "score": round(c.score, 6),
                        "priority_score": round(c.priority_score, 6),
                        "decision": "superseded_by_global_shift",
                    }
                )
            return BudgetResult(
                selected=tuple(selected_all),
                suppressed=suppressed,
                full_frame_fallback=False,
                pixel_ratio=1.0,
                protected_area_ratio=round(p_area, 6),
                audit=tuple(audit),
                export_mode="global_shift_full",
                export_boxes=(),
                export_roi_mapping=(),
                global_shift_full=True,
                global_width=self.global_width,
            )

        # Prune expired cooldown records relative to current frame timestamp and frame counter
        if prepared:
            now_ts = max(c.timestamp_ms for c in prepared)
            if self.cooldown_ms > 0 or self.cooldown_frames > 0:
                self._served_records = [
                    r
                    for r in self._served_records
                    if (self.cooldown_ms > 0 and (now_ts - r.timestamp_ms) <= self.cooldown_ms)
                    or (self.cooldown_frames > 0 and (self._frame_seq - r.frame_seq) < self.cooldown_frames)
                ]

        thumb_w = min(width, self.global_width)
        thumb_h = max(1, int(round(height * (thumb_w / float(width)))))
        global_px = thumb_w * thumb_h
        budget_px = int(full_px * self.budget_ratio)

        selected_protected = sorted(protected, key=lambda c: (-c.priority_score, -c.score, c.source_key))
        eligible: list[Candidate] = []
        suppressed_by_cooldown: list[Candidate] = []

        for c in ordinary:
            if self._in_cooldown(c) and c.priority_score < self.breakthrough:
                suppressed_by_cooldown.append(c)
                audit.append(
                    {
                        "branch": c.branch,
                        "event_type": c.event_type,
                        "source_key": c.source_key,
                        "score": round(c.score, 6),
                        "priority_score": round(c.priority_score, 6),
                        "decision": "suppressed_cooldown",
                    }
                )
                continue
            eligible.append(c)

        clustered = self._cluster_ordinary(eligible, audit)
        selected_ordinary: list[Candidate] = []

        if self.max_rois == 1:
            if clustered:
                leader = clustered[0]
                assert leader.box is not None
                leader_skey = _spatial_identity_key(leader)
                peripherals = [
                    c for c in clustered[1:] if c.box is not None and c.box.iou(leader.box) < 0.35
                ]
                if peripherals:
                    peripherals.sort(
                        key=lambda c: (
                            1 if _spatial_identity_key(c) in self._served_spatial_keys else 0,
                            -c.box.center_distance(leader.box),  # type: ignore[union-attr]
                            -c.priority_score,
                            c.branch,
                            c.source_key,
                        )
                    )
                    peripheral = peripherals[0]
                    if self._leader_key == leader_skey and self._leader_streak >= self.yield_after_frames:
                        selected_ordinary.append(peripheral)
                        self._leader_streak = 0
                        self._leader_key = _spatial_identity_key(peripheral)
                    else:
                        selected_ordinary.append(leader)
                        self._leader_streak = (
                            self._leader_streak + 1 if self._leader_key == leader_skey else 1
                        )
                        self._leader_key = leader_skey
                else:
                    selected_ordinary.append(leader)
                    self._leader_streak = (
                        self._leader_streak + 1 if self._leader_key == leader_skey else 1
                    )
                    self._leader_key = leader_skey
        elif clustered:
            leader = clustered[0]
            assert leader.box is not None
            selected_ordinary.append(leader)
            peripherals = [
                c for c in clustered[1:] if c.box is not None and c.box.iou(leader.box) < 0.35
            ]
            if peripherals:
                peripherals.sort(
                    key=lambda c: (
                        1 if _spatial_identity_key(c) in self._served_spatial_keys else 0,
                        -c.box.center_distance(leader.box),  # type: ignore[union-attr]
                        -c.priority_score,
                        c.branch,
                        c.source_key,
                    )
                )
                selected_ordinary.append(peripherals[0])
            for c in clustered[1:]:
                if len(selected_ordinary) >= self.max_rois:
                    break
                if c in selected_ordinary or c.box is None:
                    continue
                if all(s.box is not None and c.box.iou(s.box) < 0.35 for s in selected_ordinary):
                    selected_ordinary.append(c)
            selected_ordinary = selected_ordinary[: self.max_rois]

        # Handle regionless triggers (e.g. FixedIntervalTrigger) when no ROI candidates exist
        if not selected_protected and not selected_ordinary and regionless:
            for c in regionless:
                audit.append(
                    {
                        "branch": c.branch,
                        "event_type": c.event_type,
                        "source_key": c.source_key,
                        "score": round(c.score, 6),
                        "priority_score": round(c.priority_score, 6),
                        "decision": "selected_regionless_full",
                    }
                )
            return BudgetResult(
                selected=tuple(regionless),
                suppressed=tuple(suppressed_by_cooldown),
                full_frame_fallback=False,
                pixel_ratio=1.0,
                protected_area_ratio=round(p_area, 6),
                audit=tuple(audit),
                export_mode="full_frame_default",
                export_boxes=(),
                export_roi_mapping=(),
                global_shift_full=False,
                global_width=self.global_width,
            )

        # If everything was suppressed by cooldown and nothing remains
        if not selected_protected and not selected_ordinary:
            return BudgetResult(
                selected=(),
                suppressed=tuple(prepared),
                full_frame_fallback=False,
                pixel_ratio=0.0,
                protected_area_ratio=round(p_area, 6),
                audit=tuple(audit),
                export_mode="suppressed",
                export_boxes=(),
                export_roi_mapping=(),
                global_shift_full=False,
                global_width=self.global_width,
            )

        # Single authoritative budget calculation on final padded+merged export boxes.
        # Tracks BOTH unique spatial coverage (thumb + union) AND actual exported payload (thumb + crop sum),
        # and enforces the normal budget cap against actual exported payload pixels so VLM input cost is bounded.
        export_boxes, export_mapping = self._build_export_plan(selected_protected, selected_ordinary)
        unique_total_px = global_px + _union_pixels(export_boxes, width, height)
        payload_total_px = global_px + _payload_pixels(export_boxes, width, height)

        trimmed_for_budget: list[Candidate] = []
        while payload_total_px > budget_px and len(selected_ordinary) > 0:
            # P0: Never silently drop the last surviving candidate into empty suppression;
            # instead break and trigger explicit full_frame_fallback.
            if len(selected_ordinary) == 1 and not selected_protected:
                break
            popped = selected_ordinary.pop()
            trimmed_for_budget.append(popped)
            audit.append(
                {
                    "branch": popped.branch,
                    "event_type": popped.event_type,
                    "source_key": popped.source_key,
                    "score": round(popped.score, 6),
                    "priority_score": round(popped.priority_score, 6),
                    "decision": "suppressed_budget",
                }
            )
            export_boxes, export_mapping = self._build_export_plan(selected_protected, selected_ordinary)
            unique_total_px = global_px + _union_pixels(export_boxes, width, height)
            payload_total_px = global_px + _payload_pixels(export_boxes, width, height)

        fallback = payload_total_px > budget_px or payload_total_px >= full_px
        selected_final = selected_protected + selected_ordinary

        if fallback:
            audit.append(
                {
                    "decision": "full_frame_fallback",
                    "reason": "normal_budget_exceeded",
                    "attempted_unique_pixel_coverage_ratio": round(unique_total_px / float(full_px), 6),
                    "attempted_exported_payload_pixel_ratio": round(payload_total_px / float(full_px), 6),
                    "normal_budget_ratio": self.budget_ratio,
                }
            )
            for c in selected_final:
                if not c.protected:
                    self._served_records.append(
                        _ServedRecord(c.branch, c.event_type, c.track_id, c.box, c.timestamp_ms, self._frame_seq)
                    )
                    self._served_spatial_keys.add(_spatial_identity_key(c))
            selected_keys = {k for c in selected_final for k in c.source_keys}
            suppressed = tuple(c for c in prepared if not (set(c.source_keys) & selected_keys))
            return BudgetResult(
                selected=tuple(selected_final),
                suppressed=suppressed,
                full_frame_fallback=True,
                pixel_ratio=1.0,
                protected_area_ratio=round(p_area, 6),
                audit=tuple(audit),
                export_mode="full_frame_fallback",
                export_boxes=(),
                export_roi_mapping=(),
                global_shift_full=False,
                global_width=self.global_width,
                unique_pixel_coverage_ratio=1.0,
                exported_payload_pixel_ratio=1.0,
            )

        unique_ratio = unique_total_px / float(full_px)
        payload_ratio = payload_total_px / float(full_px)
        ratio = unique_ratio
        for c in selected_final:
            if not c.protected:
                self._served_records.append(
                    _ServedRecord(c.branch, c.event_type, c.track_id, c.box, c.timestamp_ms, self._frame_seq)
                )
                self._served_spatial_keys.add(_spatial_identity_key(c))
            audit.append(
                {
                    "branch": c.branch,
                    "event_type": c.event_type,
                    "source_key": c.source_key,
                    "score": round(c.score, 6),
                    "priority_score": round(c.priority_score, 6),
                    "supporting_branches": list(c.supporting_branches),
                    "decision": "selected",
                }
            )

        selected_source_keys = {k for c in selected_final for k in c.source_keys}
        suppressed = tuple(c for c in prepared if not (set(c.source_keys) & selected_source_keys))
        audited_pairs = {(a.get("branch"), a.get("source_key")) for a in audit}
        for c in suppressed:
            if (c.branch, c.source_key) not in audited_pairs:
                audit.append(
                    {
                        "branch": c.branch,
                        "event_type": c.event_type,
                        "source_key": c.source_key,
                        "score": round(c.score, 6),
                        "priority_score": round(c.priority_score, 6),
                        "decision": "suppressed_not_selected",
                    }
                )

        return BudgetResult(
            selected=tuple(selected_final),
            suppressed=suppressed,
            full_frame_fallback=False,
            pixel_ratio=round(ratio, 6),
            protected_area_ratio=round(p_area, 6),
            audit=tuple(audit),
            export_mode="foveated_thumb_plus_rois",
            export_boxes=tuple(export_boxes),
            export_roi_mapping=tuple(export_mapping),
            global_shift_full=False,
            global_width=self.global_width,
            unique_pixel_coverage_ratio=round(unique_ratio, 6),
            exported_payload_pixel_ratio=round(payload_ratio, 6),
        )


class FusionTrigger:
    """Runs trigger policies in parallel and applies bounded, auditable ROI arbitration."""

    def __init__(
        self,
        profile: SceneProfile | str,
        branches: dict[str, TriggerPolicy],
        protected_branch: Any | None = None,
        budget_guard: ROIBudgetGuard | None = None,
        overrides: dict[str, bool] | None = None,
    ) -> None:
        self.profile = SceneProfile(profile)
        self.branches = dict(branches)
        self.protected_branch = protected_branch
        self.guard = budget_guard or ROIBudgetGuard()
        self.overrides = dict(overrides or {})

        defaults = DEFAULT_BRANCHES[self.profile]
        known_names = set(defaults.keys()) | set(self.branches.keys()) | {"protected_micro_roi"}
        unknown_overrides = sorted(k for k in self.overrides if k not in known_names)
        if unknown_overrides:
            raise ValueError(f"unknown branch in overrides: {unknown_overrides}")

        self.enabled: dict[str, bool] = {}
        self._branch_status: dict[str, str] = {}

        all_names = sorted(set(defaults.keys()) | set(self.branches.keys()))
        for name in all_names:
            default_on = defaults.get(name, False)
            if name in self.overrides:
                want_on = bool(self.overrides[name])
                if name == "protected_micro_roi" and want_on and self.protected_branch is None:
                    raise ValueError(
                        "protected_micro_roi explicitly enabled via overrides but protected_branch is missing"
                    )
                self.enabled[name] = want_on
                self._branch_status[name] = "enabled" if want_on else "disabled_by_override"
            elif name == "protected_micro_roi":
                if default_on and self.protected_branch is None:
                    self.enabled[name] = False
                    self._branch_status[name] = "disabled_unconfigured"
                else:
                    self.enabled[name] = default_on
                    self._branch_status[name] = "enabled" if default_on else "disabled_by_profile"
            else:
                self.enabled[name] = default_on
                self._branch_status[name] = "enabled" if default_on else "disabled_by_profile"

        for name, is_on in self.enabled.items():
            if not is_on:
                continue
            if name == "protected_micro_roi":
                if self.protected_branch is None:
                    raise ValueError("protected_micro_roi enabled but protected_branch is missing")
                # Static construction-time cap validation so runtime never crashes unexpectedly
                configured_regions = getattr(self.protected_branch, "regions", [])
                if union_area(list(configured_regions)) > self.guard.protected_area_cap + 1e-12:
                    raise ValueError(
                        "configured protected_branch total area exceeds ROIBudgetGuard.protected_area_cap"
                    )
            elif name not in self.branches:
                raise ValueError(f"enabled branch implementation missing: {name!r}")

    @property
    def policy_id(self) -> str:
        return "pluggable_fusion_v1"

    def config_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "scene_profile": self.profile.value,
            "enabled_branches": dict(sorted(self.enabled.items())),
            "branch_status": dict(sorted(self._branch_status.items())),
            "overrides": dict(sorted(self.overrides.items())),
            "branch_configs": {
                k: v.config_dict()
                for k, v in sorted(self.branches.items())
                if self.enabled.get(k)
            },
            "protected_config": (
                self.protected_branch.config_dict()
                if self.protected_branch is not None and self.enabled.get("protected_micro_roi")
                else None
            ),
            "budget_guard": self.guard.config_dict(),
        }

    def reset(self) -> None:
        for branch in self.branches.values():
            branch.reset()
        if self.protected_branch is not None:
            self.protected_branch.reset()
        self.guard.reset()

    def _base_metadata(
        self,
        branch_results: dict[str, Any],
        optical_quality: dict[str, Any],
    ) -> dict[str, Any]:
        degraded_ego = self.profile is SceneProfile.HANDHELD_MOVING
        integrity_flags = list(optical_quality.get("flags", []))
        if degraded_ego:
            integrity_flags.insert(0, "degraded_no_ego_motion_gate")

        if degraded_ego:
            obs_integrity = "degraded_no_ego_motion_gate"
        elif integrity_flags:
            obs_integrity = integrity_flags[0]
        else:
            obs_integrity = "nominal"

        # Summarize active/triggered/closed episode IDs for TraceRecord observability
        episodes: list[dict[str, Any]] = []
        m_res = branch_results.get("motion_trajectory")
        if isinstance(m_res, dict) and isinstance(m_res.get("metadata"), dict):
            for t in m_res["metadata"].get("tracks", []):
                if isinstance(t, dict) and "episode_id" in t:
                    episodes.append(
                        {
                            "branch": "motion_trajectory",
                            "episode_id": t["episode_id"],
                            "episode_action": t.get("episode_action", t.get("status")),
                        }
                    )
            for c_ep in m_res["metadata"].get("closed_episodes", []):
                if isinstance(c_ep, dict) and "episode_id" in c_ep:
                    episodes.append(
                        {
                            "branch": "motion_trajectory",
                            "episode_id": c_ep["episode_id"],
                            "episode_action": "close",
                        }
                    )
        p_res = branch_results.get("protected_micro_roi")
        if isinstance(p_res, dict) and isinstance(p_res.get("metadata"), dict):
            for chk in p_res["metadata"].get("protected_roi_checks", []):
                if isinstance(chk, dict) and "episode_id" in chk:
                    episodes.append(
                        {
                            "branch": "protected_micro_roi",
                            "episode_id": chk["episode_id"],
                            "episode_action": chk.get("episode_action", chk.get("status")),
                        }
                    )

        return {
            "scene_profile": self.profile.value,
            "enabled_branches": dict(sorted(self.enabled.items())),
            "branch_status": dict(sorted(self._branch_status.items())),
            "ego_motion_status": "reserved_unverified" if degraded_ego else "not_applicable",
            "profile_status": "degraded_unverified_ego_motion" if degraded_ego else "normal",
            "static_coordinates_reliable": not degraded_ego,
            "observation_integrity": obs_integrity,
            "observation_integrity_flags": integrity_flags,
            "observation_integrity_metrics": optical_quality,
            "episodes": episodes,
            "branch_results": branch_results,
        }

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        configured_protected = (
            list(getattr(self.protected_branch, "regions", []))
            if self.protected_branch is not None and self.enabled.get("protected_micro_roi")
            else None
        )
        optical_quality = assess_optical_quality(loaded.image, target_boxes=configured_protected)
        triggered_results: list[tuple[str, TriggerResult]] = []
        branch_results: dict[str, Any] = {}

        for name in sorted(self.enabled.keys()):
            if not self.enabled[name]:
                branch_results[name] = {
                    "status": self._branch_status.get(name, "disabled"),
                    "triggered": False,
                }
                continue
            branch = self.protected_branch if name == "protected_micro_roi" else self.branches.get(name)
            if branch is None:
                branch_results[name] = {"status": "missing", "triggered": False}
                continue
            result = branch.evaluate(loaded, attention=attention)
            branch_results[name] = {
                "status": "triggered" if result.triggered else "skipped",
                "triggered": result.triggered,
                "event_type": result.event_type,
                "change_score": round(float(result.change_score), 6),
                "reason": result.reason,
                "is_global_shift": result.is_global_shift,
                "metadata": result.metadata,
            }
            if result.triggered:
                triggered_results.append((name, result))

        candidates: list[Candidate] = []
        for name, res in triggered_results:
            is_prot = name == "protected_micro_roi"
            boxes = (
                list(res.protected_regions or res.regions)
                if is_prot
                else (list(res.regions) if res.regions else ([res.region] if res.region else []))
            )
            per_region_scores = (
                res.metadata.get("per_region_scores", {}) if isinstance(res.metadata, dict) else {}
            )
            per_region_metrics = (
                res.metadata.get("per_region_metrics", {}) if isinstance(res.metadata, dict) else {}
            )

            if not boxes:
                # Preserve regionless triggers (e.g. FixedIntervalTrigger) rather than dropping them.
                norm_score = min(1.0, max(0.0, float(res.change_score)))
                candidates.append(
                    Candidate(
                        branch=name,
                        event_type=res.event_type,
                        box=None,
                        score=norm_score,
                        timestamp_ms=loaded.frame.timestamp_relative_ms,
                        source_key=f"{name}:{res.event_type}:global",
                        protected=is_prot,
                        global_shift=res.is_global_shift,
                        priority_score=self.guard.calibrate_priority(name, norm_score),
                    )
                )
                continue

            for idx, box in enumerate(boxes):
                rid = box.region_id
                raw_score = float(per_region_scores.get(rid, res.change_score))
                if is_prot and raw_score > 1.0:
                    raw_score = raw_score / 255.0
                norm_score = min(1.0, max(0.0, raw_score))
                track_id: str | None = None
                if rid and rid in per_region_metrics and "track_id" in per_region_metrics[rid]:
                    track_id = str(per_region_metrics[rid]["track_id"])
                elif isinstance(res.metadata, dict) and "track_id" in res.metadata:
                    track_id = str(res.metadata["track_id"])
                source_key = rid or f"{name}:{res.event_type}:{idx}"
                candidates.append(
                    Candidate(
                        branch=name,
                        event_type=res.event_type,
                        box=box,
                        score=norm_score,
                        timestamp_ms=loaded.frame.timestamp_relative_ms,
                        source_key=source_key,
                        protected=is_prot,
                        global_shift=res.is_global_shift,
                        priority_score=self.guard.calibrate_priority(name, norm_score),
                        track_id=track_id,
                    )
                )

        if not candidates:
            max_score = max(
                (
                    min(1.0, max(0.0, float(info.get("change_score", 0.0))))
                    for info in branch_results.values()
                    if isinstance(info, dict) and "change_score" in info
                ),
                default=0.0,
            )
            meta = self._base_metadata(branch_results, optical_quality)
            meta["budget"] = {
                "normal_budget_ratio": self.guard.budget_ratio,
                "export_pixel_ratio": 0.0,
                "pixel_ratio": 0.0,
                "protected_area_ratio": 0.0,
                "full_frame_fallback": False,
                "export_mode": "none",
            }
            return TriggerResult(
                triggered=False,
                change_score=round(max_score, 6),
                reason="fusion_no_candidates",
                metadata=meta,
            )

        decision = self.guard.select(candidates, loaded.frame.width, loaded.frame.height)
        meta = self._base_metadata(branch_results, optical_quality)
        meta["budget"] = {
            "normal_budget_ratio": self.guard.budget_ratio,
            "unique_pixel_coverage_ratio": decision.unique_pixel_coverage_ratio or decision.pixel_ratio,
            "exported_payload_pixel_ratio": decision.exported_payload_pixel_ratio or decision.pixel_ratio,
            "pixel_ratio": decision.pixel_ratio,
            "protected_area_ratio": decision.protected_area_ratio,
            "full_frame_fallback": decision.full_frame_fallback,
            "global_shift_full": decision.global_shift_full,
            "export_mode": decision.export_mode,
            "global_width": decision.global_width,
            "budget_enforced_metric": "exported_payload_pixel_ratio",
        }
        meta["budget_audit"] = list(decision.audit)
        meta["suppressed_candidates"] = [
            {
                "branch": c.branch,
                "event_type": c.event_type,
                "source_key": c.source_key,
                "score": round(c.score, 6),
                "priority_score": round(c.priority_score, 6),
            }
            for c in decision.suppressed
        ]
        meta["export_plan"] = {
            "export_mode": decision.export_mode,
            "global_width": decision.global_width,
            "export_boxes": [b.model_dump() for b in decision.export_boxes],
            "export_roi_mapping": list(decision.export_roi_mapping),
            "pixel_ratio": decision.pixel_ratio,
        }

        selected = list(decision.selected)
        selected_protected_boxes = [c.box for c in selected if c.protected and c.box is not None]
        all_supporting_branches = sorted(
            {b for c in selected for b in (c.supporting_branches or (c.branch,))}
        )
        all_source_event_types = sorted(
            {et for c in selected for et in (c.source_event_types or (c.event_type,))}
        )
        meta["source_event_types"] = all_source_event_types

        if decision.global_shift_full:
            full_box = NormalizedBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0, region_id="global_frame")
            best_score = max((c.score for c in selected), default=1.0)
            return TriggerResult(
                triggered=True,
                change_score=round(min(1.0, best_score), 6),
                event_type="global_layout_shift",
                reason=f"global_shift_passthrough(selected={len(selected)})",
                region=full_box,
                regions=[full_box],
                protected_regions=selected_protected_boxes,
                region_ids=[full_box.region_id or "global_frame"],
                attribution_candidates=all_supporting_branches,
                is_global_shift=True,
                metadata=meta,
            )

        if decision.full_frame_fallback:
            full_box = NormalizedBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0, region_id="full_frame_fallback")
            best_score = max((c.score for c in selected), default=1.0)
            return TriggerResult(
                triggered=True,
                change_score=round(min(1.0, best_score), 6),
                event_type="fusion_full_frame_fallback",
                reason="normal_budget_exceeded",
                region=full_box,
                regions=[full_box],
                protected_regions=selected_protected_boxes,
                region_ids=[full_box.region_id or "full_frame_fallback"],
                attribution_candidates=all_supporting_branches,
                # Do NOT masquerade a budget fallback as a scene-level global layout shift.
                is_global_shift=False,
                metadata=meta,
            )

        if not selected:
            return TriggerResult(
                triggered=False,
                change_score=0.0,
                reason="fusion_suppressed",
                metadata=meta,
            )

        if decision.export_mode == "full_frame_default":
            event_type = (
                all_source_event_types[0]
                if len(all_source_event_types) == 1
                else "fusion_multi_branch_event"
            )
            return TriggerResult(
                triggered=True,
                change_score=round(max(c.score for c in selected), 6),
                event_type=event_type,
                reason=f"regionless_selected={len(selected)}",
                region=None,
                regions=[],
                protected_regions=[],
                region_ids=[],
                attribution_candidates=all_supporting_branches,
                is_global_shift=False,
                metadata=meta,
            )

        boxed_selected = [c for c in selected if c.box is not None]
        selected_boxes = [c.box for c in boxed_selected if c.box is not None]
        union_box = NormalizedBox(
            x1=min(b.x1 for b in selected_boxes),
            y1=min(b.y1 for b in selected_boxes),
            x2=max(b.x2 for b in selected_boxes),
            y2=max(b.y2 for b in selected_boxes),
            region_id="fusion_union",
        )
        event_type = (
            all_source_event_types[0]
            if len(all_source_event_types) == 1
            else "fusion_multi_branch_event"
        )
        return TriggerResult(
            triggered=True,
            change_score=round(max(c.score for c in selected), 6),
            event_type=event_type,
            reason=f"selected={len(selected)} suppressed={len(decision.suppressed)}",
            region=union_box,
            regions=selected_boxes,
            protected_regions=selected_protected_boxes,
            region_ids=[b.region_id or c.source_key for c, b in zip(boxed_selected, selected_boxes)],
            attribution_candidates=all_supporting_branches,
            is_global_shift=False,
            metadata=meta,
        )
