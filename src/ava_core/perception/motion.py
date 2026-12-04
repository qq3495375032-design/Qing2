"""Low-resource connected-component directional-motion branch; not a semantic multi-object tracker."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import hypot
from typing import Any

import numpy as np

from ava_core.contracts.models import AttentionDecision, NormalizedBox
from ava_core.perception.triggers import TriggerResult
from ava_core.sources.base import LoadedFrame


@dataclass
class _MotionComponent:
    cx: float
    cy: float
    box: NormalizedBox
    cell_count: int
    mean_diff: float


@dataclass
class _ShortTrack:
    track_id: int
    history: deque[tuple[int, float, float]]
    last_active_ms: int
    last_emit_ms: int | None = None
    emit_count: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class MotionTrajectoryTrigger:
    """Lightweight BFS connected-component directional-motion detector.

    Maintains short nearest-centroid tracks to separate localized directional motion
    from oscillating background clutter (e.g. wind-blown foliage). This is a local
    motion-event trigger, NOT a semantic multi-object tracker.
    """

    def __init__(
        self,
        grid_rows: int = 24,
        grid_cols: int = 40,
        diff_threshold: float = 0.075,
        min_active_cells: int = 2,
        min_samples: int = 3,
        min_displacement: float = 0.035,
        min_linearity: float = 0.62,
        max_gap_ms: int = 1500,
        cooldown_ms: int = 350,
        max_active_fraction: float = 0.35,
        pad_cells: int = 1,
        max_tracks: int = 4,
        max_match_distance: float = 0.18,
    ) -> None:
        if (
            grid_rows < 2
            or grid_cols < 2
            or min_samples < 2
            or max_gap_ms <= 0
            or min_active_cells < 1
            or not 0.0 <= diff_threshold <= 1.0
            or min_displacement < 0.0
            or not 0.0 <= min_linearity <= 1.0
            or cooldown_ms < 0
            or not 0.0 < max_active_fraction <= 1.0
            or pad_cells < 0
            or max_tracks < 1
            or max_match_distance <= 0.0
        ):
            raise ValueError("invalid motion configuration")

        self.grid_rows = int(grid_rows)
        self.grid_cols = int(grid_cols)
        self.diff_threshold = float(diff_threshold)
        self.min_active_cells = int(min_active_cells)
        self.min_samples = int(min_samples)
        self.min_displacement = float(min_displacement)
        self.min_linearity = float(min_linearity)
        self.max_gap_ms = int(max_gap_ms)
        self.cooldown_ms = int(cooldown_ms)
        self.max_active_fraction = float(max_active_fraction)
        self.pad_cells = int(pad_cells)
        self.max_tracks = int(max_tracks)
        self.max_match_distance = float(max_match_distance)
        self.reset()

    @property
    def policy_id(self) -> str:
        return "motion_trajectory"

    def config_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "grid_rows": self.grid_rows,
            "grid_cols": self.grid_cols,
            "diff_threshold": self.diff_threshold,
            "min_active_cells": self.min_active_cells,
            "min_samples": self.min_samples,
            "min_displacement": self.min_displacement,
            "min_linearity": self.min_linearity,
            "max_gap_ms": self.max_gap_ms,
            "cooldown_ms": self.cooldown_ms,
            "max_active_fraction": self.max_active_fraction,
            "pad_cells": self.pad_cells,
            "max_tracks": self.max_tracks,
            "max_match_distance": self.max_match_distance,
        }

    def reset(self) -> None:
        self.prev: np.ndarray | None = None
        self._tracks: list[_ShortTrack] = []
        self._next_track_id: int = 0

    def _grid(self, image: np.ndarray) -> np.ndarray:
        arr = image.astype(np.float32) / 255.0
        if arr.ndim == 3:
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        else:
            gray = arr
        h, w = gray.shape
        re = np.linspace(0, h, self.grid_rows + 1, dtype=int)
        ce = np.linspace(0, w, self.grid_cols + 1, dtype=int)
        return np.array(
            [
                [
                    gray[re[r] : max(re[r] + 1, re[r + 1]), ce[c] : max(ce[c] + 1, ce[c + 1])].mean()
                    for c in range(self.grid_cols)
                ]
                for r in range(self.grid_rows)
            ],
            dtype=np.float32,
        )

    def _extract_components(self, active: np.ndarray, diff: np.ndarray) -> list[_MotionComponent]:
        rows, cols = active.shape
        visited = np.zeros_like(active, dtype=bool)
        components: list[_MotionComponent] = []
        neighbors = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        )

        for r in range(rows):
            for c in range(cols):
                if not active[r, c] or visited[r, c]:
                    continue
                queue: deque[tuple[int, int]] = deque([(r, c)])
                visited[r, c] = True
                cells: list[tuple[int, int]] = []
                while queue:
                    cr, cc = queue.popleft()
                    cells.append((cr, cc))
                    for dr, dc in neighbors:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and active[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            queue.append((nr, nc))

                if len(cells) < self.min_active_cells:
                    continue

                rs = [p[0] for p in cells]
                cs = [p[1] for p in cells]
                cx = (sum(cs) / float(len(cs)) + 0.5) / float(self.grid_cols)
                cy = (sum(rs) / float(len(rs)) + 0.5) / float(self.grid_rows)
                r0 = max(0, min(rs) - self.pad_cells)
                c0 = max(0, min(cs) - self.pad_cells)
                r1 = min(self.grid_rows, max(rs) + 1 + self.pad_cells)
                c1 = min(self.grid_cols, max(cs) + 1 + self.pad_cells)
                mean_diff = float(sum(float(diff[pr, pc]) for pr, pc in cells) / float(len(cells)))
                box = NormalizedBox(
                    x1=c0 / float(self.grid_cols),
                    y1=r0 / float(self.grid_rows),
                    x2=c1 / float(self.grid_cols),
                    y2=r1 / float(self.grid_rows),
                )
                components.append(
                    _MotionComponent(
                        cx=cx,
                        cy=cy,
                        box=box,
                        cell_count=len(cells),
                        mean_diff=mean_diff,
                    )
                )

        components.sort(key=lambda comp: (-comp.cell_count, -comp.mean_diff, comp.box.y1, comp.box.x1))
        return components[: self.max_tracks * 2]

    def _prune_tracks(self, ts: int) -> None:
        self._tracks = [t for t in self._tracks if (ts - t.last_active_ms) <= self.max_gap_ms]

    def _associate(self, ts: int, components: list[_MotionComponent]) -> list[tuple[_ShortTrack, _MotionComponent]]:
        self._prune_tracks(ts)
        pairs: list[tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._tracks):
            _, lx, ly = track.history[-1]
            for c_idx, comp in enumerate(components):
                dist = hypot(comp.cx - lx, comp.cy - ly)
                if dist <= self.max_match_distance:
                    pairs.append((dist, track.track_id, c_idx))
        pairs.sort(key=lambda item: (item[0], item[1], item[2]))

        track_id_to_idx = {t.track_id: idx for idx, t in enumerate(self._tracks)}
        matched_tracks: set[int] = set()
        matched_comps: set[int] = set()
        updated: list[tuple[_ShortTrack, _MotionComponent]] = []

        for _, tid, c_idx in pairs:
            t_idx = track_id_to_idx[tid]
            if t_idx in matched_tracks or c_idx in matched_comps:
                continue
            track = self._tracks[t_idx]
            comp = components[c_idx]
            track.history.append((ts, comp.cx, comp.cy))
            track.last_active_ms = ts
            matched_tracks.add(t_idx)
            matched_comps.add(c_idx)
            updated.append((track, comp))

        for c_idx, comp in enumerate(components):
            if c_idx in matched_comps:
                continue
            if len(self._tracks) >= self.max_tracks:
                # Evict oldest unmatched track deterministically
                evict_candidates = [
                    (t.last_active_ms, t.track_id, idx)
                    for idx, t in enumerate(self._tracks)
                    if idx not in matched_tracks
                ]
                if not evict_candidates:
                    continue
                evict_candidates.sort()
                del self._tracks[evict_candidates[0][2]]
                # Re-index matched_tracks is unnecessary because we only spawn below
                matched_tracks = {
                    idx for idx, t in enumerate(self._tracks) if any(u[0] is t for u in updated)
                }

            new_track = _ShortTrack(
                track_id=self._next_track_id,
                history=deque([(ts, comp.cx, comp.cy)], maxlen=self.min_samples),
                last_active_ms=ts,
            )
            self._next_track_id += 1
            self._tracks.append(new_track)
            updated.append((new_track, comp))

        updated.sort(key=lambda pair: pair[0].track_id)
        return updated

    def evaluate(
        self,
        loaded: LoadedFrame,
        attention: AttentionDecision | None = None,
    ) -> TriggerResult:
        del attention
        ts = loaded.frame.timestamp_relative_ms
        cur = self._grid(loaded.image)
        if self.prev is None:
            self.prev = cur
            return TriggerResult(False, 0.0, reason="motion_reference_initialized")

        diff = np.abs(cur - self.prev)
        self.prev = cur
        active = diff >= self.diff_threshold
        active_count = int(active.sum())
        fraction = active_count / float(active.size)

        if fraction > self.max_active_fraction:
            # Global camera jolt / scene cut: clear active tracks so pre-cut tracks cannot contaminate post-cut motion.
            cleared = len(self._tracks)
            self._tracks.clear()
            return TriggerResult(
                triggered=False,
                change_score=round(min(1.0, float(diff.max())), 6),
                reason="motion_global_discontinuity_reset",
                metadata={
                    "active_fraction": round(fraction, 6),
                    "active_tracks": 0,
                    "cleared_tracks": cleared,
                },
            )

        if active_count < self.min_active_cells:
            self._prune_tracks(ts)
            return TriggerResult(
                triggered=False,
                change_score=round(min(1.0, float(diff.max())), 6),
                reason="motion_below_threshold",
                metadata={"active_fraction": round(fraction, 6), "active_tracks": len(self._tracks)},
            )

        components = self._extract_components(active, diff)
        if not components:
            self._prune_tracks(ts)
            return TriggerResult(
                triggered=False,
                change_score=round(min(1.0, float(diff.max())), 6),
                reason="motion_no_valid_component",
                metadata={"active_fraction": round(fraction, 6), "active_tracks": len(self._tracks)},
            )

        updated = self._associate(ts, components)
        emitted_boxes: list[NormalizedBox] = []
        per_region_scores: dict[str, float] = {}
        per_region_metrics: dict[str, dict[str, Any]] = {}
        track_diagnostics: list[dict[str, Any]] = []
        any_cooldown = False
        best_non_trigger_score = 0.0

        for track, comp in updated:
            if len(track.history) < self.min_samples:
                best_non_trigger_score = max(best_non_trigger_score, comp.mean_diff)
                track_diagnostics.append(
                    {"track_id": track.track_id, "status": "building", "samples": len(track.history)}
                )
                continue

            pts = list(track.history)
            path = sum(
                hypot(pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2])
                for i in range(1, len(pts))
            )
            net = hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
            linearity = (net / path) if path > 0.0 else 0.0
            # Normalized [0, 1] strength combining visual diff and displacement, keeping raw linearity in metadata
            disp_norm = min(1.0, net / max(self.min_displacement * 4.0, 1e-6))
            motion_strength = min(1.0, 0.5 * comp.mean_diff + 0.5 * disp_norm * linearity)

            if net < self.min_displacement or linearity < self.min_linearity:
                best_non_trigger_score = max(best_non_trigger_score, motion_strength)
                track_diagnostics.append(
                    {
                        "track_id": track.track_id,
                        "status": "not_directional",
                        "trajectory_linearity": round(linearity, 6),
                        "net_displacement": round(net, 6),
                    }
                )
                continue

            if track.last_emit_ms is not None and (ts - track.last_emit_ms) < self.cooldown_ms:
                any_cooldown = True
                best_non_trigger_score = max(best_non_trigger_score, motion_strength)
                track_diagnostics.append(
                    {
                        "track_id": track.track_id,
                        "status": "cooldown",
                        "trajectory_linearity": round(linearity, 6),
                        "net_displacement": round(net, 6),
                    }
                )
                continue

            rid = f"motion_{track.track_id}"
            box = comp.box.model_copy(update={"region_id": rid})
            track.last_emit_ms = ts
            track.emit_count += 1
            emitted_boxes.append(box)
            per_region_scores[rid] = round(motion_strength, 6)
            per_region_metrics[rid] = {
                "track_id": track.track_id,
                "trajectory_linearity": round(linearity, 6),
                "net_displacement": round(net, 6),
                "mean_diff": round(comp.mean_diff, 6),
                "cell_count": comp.cell_count,
            }
            track_diagnostics.append(
                {
                    "track_id": track.track_id,
                    "status": "triggered",
                    "trajectory_linearity": round(linearity, 6),
                    "net_displacement": round(net, 6),
                }
            )

        if not emitted_boxes:
            if any_cooldown:
                reason = "motion_cooldown"
            elif any(d["status"] == "not_directional" for d in track_diagnostics):
                reason = "motion_not_directional"
            else:
                reason = "motion_track_building"
            return TriggerResult(
                triggered=False,
                change_score=round(min(1.0, best_non_trigger_score), 6),
                reason=reason,
                metadata={"tracks": track_diagnostics, "active_tracks": len(self._tracks)},
            )

        union_box = NormalizedBox(
            x1=min(b.x1 for b in emitted_boxes),
            y1=min(b.y1 for b in emitted_boxes),
            x2=max(b.x2 for b in emitted_boxes),
            y2=max(b.y2 for b in emitted_boxes),
            region_id=emitted_boxes[0].region_id if len(emitted_boxes) == 1 else "motion_union",
        )
        best_score = max(per_region_scores.values())
        best_lin = max(m["trajectory_linearity"] for m in per_region_metrics.values())
        best_net = max(m["net_displacement"] for m in per_region_metrics.values())
        return TriggerResult(
            triggered=True,
            change_score=round(best_score, 6),
            event_type="motion_trajectory_event",
            reason=f"directional_motion(tracks={len(emitted_boxes)})",
            region=union_box,
            regions=emitted_boxes,
            region_ids=[b.region_id or "" for b in emitted_boxes],
            attribution_candidates=["motion_trajectory"],
            metadata={
                "tracks": track_diagnostics,
                "per_region_scores": per_region_scores,
                "per_region_metrics": per_region_metrics,
                "trajectory_linearity": best_lin,
                "net_displacement": best_net,
            },
        )
