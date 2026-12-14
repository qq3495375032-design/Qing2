"""Frame evidence, image encoding and the bounded ring buffer."""

import base64
from collections import deque
from dataclasses import dataclass, field
import io
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
import uuid

import numpy as np
from PIL import Image


def compute_grid_signature(im: Image.Image) -> np.ndarray:
    """Fast CPU-only 128x80 RGB signature (~1 ms) partitioned into a 16x10 patch grid.
    Preserves RGB color channels and crisp 16x16 small-badge changes on 2.5K displays."""
    small = im.convert("RGB").resize((128, 80), Image.Resampling.BOX)
    return np.asarray(small, dtype=np.float32) / 255.0


def triple_lock_diff(sig_a: np.ndarray, sig_b: np.ndarray) -> Tuple[float, float, float]:
    """Return (global_mae, max_patch_mae, peak_pixel_mae) on the 128x80x3 RGB signature."""
    diff = np.abs(sig_a - sig_b)
    global_mae = float(diff.mean())
    # 80x128 -> 10x16 grid of 8x8x3 cells
    patches = diff.reshape(10, 8, 16, 8, 3).mean(axis=(1, 3, 4))
    max_patch_mae = float(patches.max())
    # Peak single-cell/badge RGB diff (catches crisp 16x16 status lights on 2560x1600)
    peak_pixel_mae = float(diff.mean(axis=2).max())
    return global_mae, max_patch_mae, peak_pixel_mae


def dual_lock_diff(sig_a: np.ndarray, sig_b: np.ndarray) -> Tuple[float, float]:
    """Backward-compatible 2-tuple wrapper returning (global_mae, max_patch_mae)."""
    g, p, _ = triple_lock_diff(sig_a, sig_b)
    return g, p


def box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def encode_jpeg_bytes(im: Image.Image, quality: int = 90, max_width: Optional[int] = None, subsampling: Optional[int] = 0) -> Tuple[bytes, Tuple[int, int]]:
    rgb = im.convert("RGB")
    if max_width and rgb.width > max_width:
        ratio = max_width / float(rgb.width)
        rgb = rgb.resize((max_width, max(1, int(round(rgb.height * ratio)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    # optimize=False cuts 2560x1600 CPU encode time 3.6x (42.8ms -> 12.0ms) & avoids MAXBLOCK crashes
    opts: Dict[str, Any] = {"format": "JPEG", "quality": quality, "optimize": False}
    if subsampling is not None:
        opts["subsampling"] = subsampling
    rgb.save(buf, **opts)
    return buf.getvalue(), rgb.size


def encode_jpeg_b64(im: Image.Image, quality: int = 88, max_width: Optional[int] = None, subsampling: Optional[int] = None) -> Tuple[str, int, Tuple[int, int]]:
    raw, sz = encode_jpeg_bytes(im, quality=quality, max_width=max_width, subsampling=subsampling)
    return base64.b64encode(raw).decode("ascii"), len(raw), sz


def encode_image_b64(
    im: Image.Image,
    fmt: str = "JPEG",
    quality: int = 88,
    max_width: Optional[int] = None,
    subsampling: Optional[int] = None,
) -> Tuple[str, int, Tuple[int, int]]:
    fmt_norm = str(fmt or "JPEG").strip().upper()
    if fmt_norm == "JPEG":
        return encode_jpeg_b64(im, quality=quality, max_width=max_width, subsampling=subsampling)
    if fmt_norm not in ("PNG", "WEBP"):
        raise ValueError(f"unsupported_encode_format({fmt})")
    rgb = im.convert("RGB")
    if max_width and rgb.width > max_width:
        ratio = max_width / float(rgb.width)
        rgb = rgb.resize((max_width, max(1, int(round(rgb.height * ratio)))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if fmt_norm == "PNG":
        rgb.save(buf, format="PNG")
    else:
        rgb.save(buf, format="WEBP", quality=int(quality))
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), len(raw), rgb.size


def _frames_share_g3_identity(a: "FrameRecord", b: "FrameRecord") -> bool:
    """True iff two frames belong to the exact same session, privacy_epoch, capture target, and window identity."""
    return (
        a.session_id == b.session_id
        and a.privacy_epoch == b.privacy_epoch
        and a.target_generation == b.target_generation
        and a.sentry_generation == b.sentry_generation
        and a.sentry_chain_id == b.sentry_chain_id
        and a.capture_mode == b.capture_mode
        and a.capture_target_id == b.capture_target_id
        and a.window_id == b.window_id
        and a.source_hwnd == b.source_hwnd
        and a.source_pid == b.source_pid
        and a.source_process_create_time == b.source_process_create_time
    )


class _RetainedByteBudget:
    """Account for encodes that finish outside the runtime lock."""

    def __init__(self, limit: int):
        self.limit = limit
        self._used = 0
        self.peak = 0
        self._pause_variants = False
        self._lock = threading.Lock()

    def adjust(self, delta: int) -> None:
        with self._lock:
            self._used += delta

    def try_cache(self, delta: int, *, frame: bool = False) -> bool:
        with self._lock:
            if not frame and self._pause_variants:
                return False
            if delta > 0 and self._used + delta > self.limit:
                return False
            self._used += delta
            self.peak = max(self.peak, self._used)
            return True

    def pause_variants(self, paused: bool) -> None:
        with self._lock:
            self._pause_variants = paused

    def total(self) -> int:
        with self._lock:
            return self._used


@dataclass
class FrameRecord:
    frame_id: str
    frame_index: int
    timestamp_ms: int
    window_title: str
    width: int
    height: int
    jpeg_bytes: bytes  # Compressed JPEG 92 (4:4:4); NEVER hold raw RGB Image in RAM!
    signature: np.ndarray
    sha256: str
    approx_bytes: int
    session_id: str = ""
    window_id: str = ""
    capture_mode: str = "single_window"  # "single_window" | "desktop_capture"
    capture_target_id: str = ""
    source_hwnd: Optional[int] = None
    source_pid: Optional[int] = None
    source_process_create_time: Optional[int] = None
    privacy_epoch: int = 0
    captured_at_ms: int = 0
    context_epoch: int = 0
    capture_monotonic_ns: Optional[int] = None
    sentry_seq: Optional[int] = None
    capture_reason: str = "scheduled_sentry"
    target_generation: int = 0
    sentry_generation: Optional[int] = None
    sentry_chain_id: Optional[str] = None
    sentry_chain_start_gap: bool = False
    g3_max_gap_ns: Optional[int] = None
    pinned: bool = False
    _encoded_cache: Dict[Tuple[str, Optional[int], int, Optional[int]], Tuple[str, int, Tuple[int, int]]] = field(
        default_factory=dict, repr=False
    )
    _encode_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _inflight_encodes: Dict[Tuple[str, Optional[int], int, Optional[int]], Tuple[threading.Event, Dict[str, Any]]] = field(
        default_factory=dict, repr=False
    )
    _cache_disabled: bool = field(default=False, repr=False)
    _retained_budget: Optional[_RetainedByteBudget] = field(default=None, init=False, repr=False)
    _cache_max_bytes: Optional[int] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.approx_bytes = len(self.jpeg_bytes) + self.signature.nbytes
        # dataclasses.replace retains immutable JPEG bytes but gets fresh encoding state.
        self._encoded_cache = {}
        self._encode_lock = threading.Lock()
        self._inflight_encodes = {}
        self._cache_disabled = False

    @property
    def window_scope(self) -> tuple:
        return (self.window_id, self.capture_target_id, self.source_hwnd, self.source_pid,
                self.source_process_create_time, self.context_epoch, self.window_title)

    def identity(self) -> Dict[str, Any]:
        """Return unified, verifiable evidence identity for MCP, Ask, and Sentry."""
        return {
            "session_id": self.session_id,
            "frame_id": self.frame_id,
            "capture_mode": self.capture_mode,
            "capture_target_id": self.capture_target_id,
            "window_id": self.window_id,
            "source_hwnd": self.source_hwnd,
            "source_pid": self.source_pid,
            "source_process_create_time": self.source_process_create_time,
            "captured_at_ms": self.captured_at_ms,
            "capture_monotonic_ns": self.capture_monotonic_ns,
            "frame_index": self.frame_index,
            "sentry_seq": self.sentry_seq,
            "capture_reason": self.capture_reason,
            "target_generation": self.target_generation,
            "sentry_generation": self.sentry_generation,
            "sentry_chain_id": self.sentry_chain_id,
            "privacy_epoch": self.privacy_epoch,
        }

    def clear_encoded_cache(self, disable_cache: bool = False) -> None:
        with self._encode_lock:
            if self._retained_budget is not None:
                self._retained_budget.adjust(-sum(len(v[0]) for v in self._encoded_cache.values()))
            self._encoded_cache.clear()
            if disable_cache:
                self._cache_disabled = True

    def attach_retained_budget(self, budget: _RetainedByteBudget, max_frame_bytes: Optional[int] = None) -> bool:
        with self._encode_lock:
            if self._retained_budget is not None:
                raise ValueError("frame already belongs to a retained budget")
            size = self.approx_bytes + sum(len(v[0]) for v in self._encoded_cache.values())
            if (max_frame_bytes is not None and size > max_frame_bytes) or not budget.try_cache(size, frame=True):
                return False
            self._retained_budget = budget
            self._cache_max_bytes = max_frame_bytes
            return True

    def detach_retained_budget(self) -> None:
        with self._encode_lock:
            if self._retained_budget is not None:
                self._retained_budget.adjust(-self.approx_bytes - sum(len(v[0]) for v in self._encoded_cache.values()))
                self._retained_budget = None
            self._encoded_cache.clear()
            self._cache_disabled = True

    def total_retained_bytes(self) -> int:
        with self._encode_lock:
            cache_bytes = sum(len(v[0]) for v in self._encoded_cache.values())
        return self.approx_bytes + cache_bytes

    def decode_rgb(self) -> Image.Image:
        with Image.open(io.BytesIO(self.jpeg_bytes)) as im:
            return im.convert("RGB")

    def get_encoded_b64(
        self,
        quality: int = 85,
        max_width: Optional[int] = 768,
        subsampling: Optional[int] = None,
        *,
        fmt: str = "JPEG",
        cache_result: bool = True,
    ) -> Tuple[str, int, Tuple[int, int], bool]:
        """Thread-safe Single-flight outbound encoder keyed by (format, max_width, quality, subsampling).

        - Concurrent callers requesting the exact same key share ONE underlying encode (0 duplicate work).
        - Different format / quality / resolution / subsampling keys never collide and do not block each other.
        - Observer callers (`cache_result=False`) reuse existing cache or an active owner in-flight encode
          without ever mutating `_encoded_cache`.
        """
        fmt_norm = str(fmt or "JPEG").strip().upper()
        if fmt_norm not in ("JPEG", "PNG", "WEBP"):
            raise ValueError(f"unsupported_encode_format({fmt})")
        key = (fmt_norm, max_width, int(quality), subsampling)

        wait_entry: Optional[Tuple[threading.Event, Dict[str, Any]]] = None
        leader_ev: Optional[threading.Event] = None
        leader_holder: Optional[Dict[str, Any]] = None

        with self._encode_lock:
            cached = self._encoded_cache.get(key)
            if cached is not None:
                b64, nbytes, sz = cached
                return b64, nbytes, sz, True
            inflight = self._inflight_encodes.get(key)
            if inflight is not None:
                wait_entry = inflight
                if cache_result:
                    inflight[1]["cache_result"] = True
            else:
                leader_ev = threading.Event()
                leader_holder = {"result": None, "error": None, "cache_result": cache_result}
                self._inflight_encodes[key] = (leader_ev, leader_holder)

        if wait_entry is not None:
            ev, holder = wait_entry
            ev.wait()
            if holder["error"] is not None:
                raise holder["error"]
            b64, nbytes, sz = holder["result"]
            return b64, nbytes, sz, True

        try:
            dec = self.decode_rgb()
            try:
                res = encode_image_b64(dec, fmt=fmt_norm, quality=int(quality), max_width=max_width, subsampling=subsampling)
            finally:
                dec.close()
        except BaseException as exc:
            if leader_ev is not None and leader_holder is not None:
                with self._encode_lock:
                    leader_holder["error"] = exc
                    self._inflight_encodes.pop(key, None)
                    leader_ev.set()
            raise

        if leader_ev is not None and leader_holder is not None:
            with self._encode_lock:
                if leader_holder["cache_result"] and not self._cache_disabled:
                    # Keep at most four cached variants per frame.
                    drop_key = next(iter(self._encoded_cache)) if len(self._encoded_cache) >= 4 else None
                    replaced = len(self._encoded_cache[drop_key][0]) if drop_key is not None else 0
                    delta = len(res[0]) - replaced
                    fits_frame = (self._cache_max_bytes is None or
                                  self.approx_bytes + sum(len(v[0]) for v in self._encoded_cache.values()) + delta <= self._cache_max_bytes)
                    if fits_frame and (self._retained_budget is None or self._retained_budget.try_cache(delta)):
                        if drop_key is not None:
                            self._encoded_cache.pop(drop_key)
                        self._encoded_cache[key] = res
                leader_holder["result"] = res
                self._inflight_encodes.pop(key, None)
                leader_ev.set()

        b64, nbytes, sz = res
        return b64, nbytes, sz, False


@dataclass
class EventRecord:
    event_id: str
    frame_id: str
    timestamp_ms: int
    window_title: str
    reason: str
    global_diff: float
    max_patch_diff: float
    peak_pixel_diff: float
    dedup_status: str  # "changed" | "unchanged" | "revisit"
    revisit_of_frame_id: Optional[str] = None
    sentry_interrupted: bool = False
    session_id: str = ""
    window_id: str = ""
    capture_mode: str = "single_window"
    capture_target_id: str = ""
    source_hwnd: Optional[int] = None
    source_pid: Optional[int] = None
    source_process_create_time: Optional[int] = None
    privacy_epoch: int = 0
    g3_frame_ids: List[str] = field(default_factory=list)


class BoundedRingBuffer:
    """In-memory Ring Buffer with HARD combined byte cap, request-scoped Pin leases, and ZERO orphan leaks."""

    def __init__(
        self, max_frames: int = 24, max_bytes: int = 16 * 1024 * 1024, max_pinned: int = 8,
        *, max_ask_bytes: int = 4 * 1024 * 1024,
    ):
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self._retained_budget = _RetainedByteBudget(max_bytes)
        self._max_pinned = max_pinned
        self._frames: Deque[FrameRecord] = deque()
        self._frame_ids: set = set()
        self._ask_frames: Deque[FrameRecord] = deque()
        self._ask_ids: set = set()
        self.max_ask_frames = 1
        self.max_ask_bytes = min(max_ask_bytes, max_bytes)
        self.ask_evictions = 0
        self.ask_reads = 0
        self.ask_hits = 0
        self.admission_rejections = 0
        self._pinned: Dict[str, FrameRecord] = {}
        self._leases: Dict[str, Dict[str, Any]] = {}
        self._by_id: Dict[str, FrameRecord] = {}

    def _total_retained_bytes(self, *, reclaim_expired: bool = True) -> int:
        if reclaim_expired:
            self._prune_expired_leases()
        return self._retained_budget.total()

    def _prune_expired_leases(self) -> None:
        now = time.monotonic()
        expired = [
            lid for lid, info in self._leases.items()
            if info["expires_at"] is not None and now >= info["expires_at"]
        ]
        if not expired:
            return
        for lid in expired:
            self._leases.pop(lid, None)
        self._reclaim_unreferenced()

    def _active_leased_ids(self) -> Set[str]:
        self._prune_expired_leases()
        out: Set[str] = set()
        for info in self._leases.values():
            out.update(info["frame_ids"])
        return out

    def _reclaim_unreferenced(self) -> None:
        leased: Set[str] = set()
        for info in self._leases.values():
            leased.update(info["frame_ids"])
        stale = [
            fid for fid in list(self._by_id.keys())
            if fid not in self._frame_ids and fid not in self._ask_ids and fid not in self._pinned and fid not in leased
        ]
        for fid in stale:
            self._forget_frame(fid)

    def _forget_frame(self, frame_id: str) -> None:
        self._by_id.pop(frame_id).detach_retained_budget()

    def _drop_sliding(self, frame: FrameRecord, *, keep: bool = False) -> None:
        if frame.capture_reason == "ask_refresh":
            self._ask_frames.remove(frame)
            self._ask_ids.remove(frame.frame_id)
            self.ask_evictions += 1
        else:
            self._frames.remove(frame)
            self._frame_ids.remove(frame.frame_id)
        if not keep:
            self._forget_frame(frame.frame_id)

    def set_event_protection(self, frame_ids) -> None:
        """Keep queued ordinary/transient event panels, even outside the sliding window."""
        key = "sentry:event_queue"
        valid = set(frame_ids) & self._by_id.keys()
        if valid:
            self._leases[key] = {"owner": key, "frame_ids": valid, "expires_at": None}
        else:
            self._leases.pop(key, None)
        self._reclaim_unreferenced()

    def push(self, rec: FrameRecord) -> bool:
        existing = self._by_id.get(rec.frame_id)
        if existing is not None:
            if existing is not rec:
                raise ValueError("duplicate frame identity")
            return True

        self._retained_budget.pause_variants(True)
        try:
            return self._admit_frame(rec)
        finally:
            self._retained_budget.pause_variants(False)

    def _admit_frame(self, rec: FrameRecord) -> bool:
        # In the continuous desktop, queue preferences cannot extend the Ring.
        # A real request lease still owns its evidence, within the same cap.
        if getattr(self, "strict_total", False):
            self._prune_expired_leases()
            while len(self._by_id) >= self.max_frames:
                victim = next(iter(self._frames), None)
                if victim is None:
                    self.admission_rejections += 1
                    return False
                key = victim.frame_id
                self._pinned.pop(key, None)
                queue = self._leases.get("sentry:event_queue")
                if queue:
                    queue["frame_ids"].discard(key)
                self._drop_sliding(victim, keep=key in self._active_leased_ids())
        protected = self._active_leased_ids() | self._pinned.keys()
        is_ask = rec.capture_reason == "ask_refresh"
        per_frame_limit = self.max_ask_bytes if is_ask else self.max_bytes
        protected_bytes = sum(self._by_id[fid].approx_bytes for fid in protected)
        if rec.approx_bytes > per_frame_limit or protected_bytes + rec.approx_bytes > self.max_bytes:
            self.admission_rejections += 1
            return False

        if is_ask and len(self._ask_frames) >= self.max_ask_frames and all(f.frame_id in protected for f in self._ask_frames):
            self.admission_rejections += 1
            return False

        over_budget = self._retained_budget.total() + rec.total_retained_bytes() > self.max_bytes
        over_ask = is_ask and rec.total_retained_bytes() + sum(f.total_retained_bytes() for f in self._ask_frames) > self.max_ask_bytes
        if over_budget or over_ask:
            for frame in self._by_id.values():
                frame.clear_encoded_cache()
            rec.clear_encoded_cache()

        if is_ask and self._ask_frames:
            self._drop_sliding(self._ask_frames[0])

        victims = (f for f in (*self._ask_frames, *self._frames) if f.frame_id not in protected)
        while not rec.attach_retained_budget(self._retained_budget, per_frame_limit if is_ask else None):
            victim = next(victims, None)
            if victim is None:
                self.admission_rejections += 1
                return False
            self._drop_sliding(victim)

        self._by_id[rec.frame_id] = rec
        if is_ask:
            self._ask_frames.append(rec)
            self._ask_ids.add(rec.frame_id)
        else:
            self._frames.append(rec)
            self._frame_ids.add(rec.frame_id)
            while len(self._frames) > self.max_frames:
                oldest = self._frames[0]
                self._drop_sliding(oldest, keep=oldest.frame_id in protected)
        return True

    def latest_for_ask(self, window_scope: Optional[tuple]) -> Optional[FrameRecord]:
        self.ask_reads += 1
        sentry = self._frames[-1] if self._frames else None
        ask = self._ask_frames[-1] if self._ask_frames else None
        for frame in sorted(filter(None, (ask, sentry)), key=lambda item: item.frame_index, reverse=True):
            if window_scope == frame.window_scope:
                self.ask_hits += frame is ask
                return frame
        return None

    def cache_metrics(self) -> dict:
        return {
            "retained_bytes": self._retained_budget.total(),
            "peak_retained_bytes": self._retained_budget.peak,
            "sentry_frames": len(self._by_id) - len(self._ask_ids),
            "ask_frames": len(self._ask_ids),
            "protected_frames": len(self._active_leased_ids() | self._pinned.keys()),
            "variant_bytes": sum(f.total_retained_bytes() - f.approx_bytes for f in self._by_id.values()),
            "ask_reads": self.ask_reads, "ask_hits": self.ask_hits, "ask_evictions": self.ask_evictions,
            "admission_rejections": self.admission_rejections,
        }

    def pin(self, frame_id: str) -> bool:
        self._prune_expired_leases()
        rec = self._by_id.get(frame_id)
        if rec is None:
            return False
        rec.pinned = True
        self._pinned[frame_id] = rec
        while len(self._pinned) > self._max_pinned:
            oldest_key = next(iter(self._pinned))
            old = self._pinned.pop(oldest_key)
            old.pinned = False
        self._reclaim_unreferenced()
        return True

    def acquire_pin(self, frame_ids: List[str], owner: str = "request", ttl_s: Optional[float] = 45.0) -> Tuple[str, List[str]]:
        """Use ttl_s=None for a request whose owner always releases the lease on completion."""
        self._prune_expired_leases()
        valid = list(dict.fromkeys(
            fid for fid in frame_ids if fid in self._by_id and (not owner.startswith("sentry:") or fid not in self._ask_ids)
        ))
        lease_id = f"{owner}:{uuid.uuid4().hex[:10]}"
        ttl_val = float(ttl_s) if ttl_s is not None else None
        if ttl_val is not None and ttl_val <= 0.0:
            return lease_id, []
        if valid:
            self._leases[lease_id] = {
                "owner": owner,
                "frame_ids": valid,
                "expires_at": time.monotonic() + max(0.01, ttl_val) if ttl_val is not None else None,
            }
        return lease_id, valid

    def release_pin(self, lease_id: Optional[str]) -> None:
        self._prune_expired_leases()
        if not lease_id:
            return
        self._leases.pop(lease_id, None)
        self._reclaim_unreferenced()

    def revoke_owner_leases(self, owner: str) -> int:
        """Remove only this generation's leases. The Runtime serializes ring access."""
        removed = [lid for lid, info in self._leases.items() if info["owner"] == owner]
        for lid in removed:
            self._leases.pop(lid)
        if removed:
            self._reclaim_unreferenced()
        return len(removed)

    def revoke_all_leases(self) -> None:
        """Called on privacy block to ensure no stale lease retains frames across privacy epochs."""
        for fr in self._pinned.values():
            fr.pinned = False
        self._leases.clear()
        self._pinned.clear()
        self._reclaim_unreferenced()

    def purge_all(self) -> None:
        """Hard purge ALL ring frames, pins, leases & encoded caches (privacy ALWAYS overrides Pin!)."""
        for fr in self._by_id.values():
            fr.pinned = False
            fr.detach_retained_budget()
        self._frames.clear()
        self._frame_ids.clear()
        self._ask_frames.clear()
        self._ask_ids.clear()
        self._pinned.clear()
        self._leases.clear()
        self._by_id.clear()

    def get(self, frame_id: str) -> Optional[FrameRecord]:
        self._prune_expired_leases()
        return self._by_id.get(frame_id)

    def get_g3_frame_ids_for(self, anchor_frame_id: str) -> List[str]:
        """Return contiguous [T-2, T-1, anchor] frame IDs sharing exact session/window/hwnd/pid/ct/epoch."""
        self._prune_expired_leases()
        anchor = self._by_id.get(anchor_frame_id)
        if anchor is None:
            return []
        return [fr.frame_id for fr in self._g3_neighbors(anchor)]

    def _g3_neighbors(self, anchor: FrameRecord) -> List[FrameRecord]:
        """Find exact predecessors even after a lease keeps them outside the sliding ring."""
        if anchor.capture_reason == "ask_refresh":
            return []
        anchor_seq = anchor.sentry_seq if anchor.sentry_seq is not None else anchor.frame_index
        candidates = {}
        for fr in self._by_id.values():
            if fr.capture_reason == "ask_refresh" or not _frames_share_g3_identity(fr, anchor):
                continue
            seq = fr.sentry_seq if fr.sentry_seq is not None else fr.frame_index
            if anchor_seq - 2 <= seq < anchor_seq:
                candidates[seq] = fr
        result = [anchor]
        for index in (anchor_seq - 1, anchor_seq - 2):
            if index not in candidates:
                break
            result.append(candidates[index])
        return list(reversed(result))

    def get_g3_triplet(
        self,
        anchor_frame_id: str,
        bound_frame_ids: Optional[List[str]] = None,
        require_complete: bool = True,
    ) -> Tuple[Optional[List[FrameRecord]], str]:
        """Return exactly [T-2, T-1, anchor], or an evidence rejection.

        The legacy require_complete keyword remains accepted. G3 now always
        requires three distinct, ordered panels from one calibrated chain.
        """
        self._prune_expired_leases()
        anchor = self._by_id.get(anchor_frame_id)
        if anchor is None:
            return None, f"frame_expired({anchor_frame_id})"

        if anchor.capture_reason == "ask_refresh":
            return None, "incomplete_g3_evidence(ask_only_anchor)"
        if bound_frame_ids is not None:
            if len(bound_frame_ids) != 3 and anchor.sentry_chain_start_gap:
                return None, "g3_gap_exceeded"
            if len(bound_frame_ids) != 3:
                return None, f"incomplete_g3_evidence(bound_count={len(bound_frame_ids)},required=3)"
            recs: List[FrameRecord] = []
            for fid in bound_frame_ids:
                r = self._by_id.get(fid)
                if r is None:
                    return None, f"incomplete_g3_evidence(missing={fid})"
                recs.append(r)
        else:
            recs = self._g3_neighbors(anchor)

        if not recs:
            return None, "incomplete_g3_evidence(empty)"
        if recs[-1].frame_id != anchor.frame_id:
            return None, f"incomplete_g3_evidence(anchor_not_tail={anchor.frame_id})"
        if len({r.frame_id for r in recs}) != len(recs):
            return None, "incomplete_g3_evidence(duplicate_frame_id)"
        if len(recs) != 3 and anchor.sentry_chain_start_gap:
            return None, "g3_gap_exceeded"
        if len(recs) != 3:
            return None, f"incomplete_g3_evidence(panel_count={len(recs)},required=3)"
        for r in recs:
            if r.capture_reason == "ask_refresh" or not _frames_share_g3_identity(r, anchor):
                return None, f"incomplete_g3_evidence(identity_mismatch={r.frame_id})"
        for prev_r, cur_r in zip(recs, recs[1:]):
            prev_ns = prev_r.capture_monotonic_ns if prev_r.capture_monotonic_ns is not None else prev_r.timestamp_ms * 1_000_000
            cur_ns = cur_r.capture_monotonic_ns if cur_r.capture_monotonic_ns is not None else cur_r.timestamp_ms * 1_000_000
            if prev_r.frame_index >= cur_r.frame_index or prev_ns > cur_ns:
                return None, f"incomplete_g3_evidence(non_monotonic_order={prev_r.frame_id}->{cur_r.frame_id})"
            prev_seq = prev_r.sentry_seq if prev_r.sentry_seq is not None else prev_r.frame_index
            cur_seq = cur_r.sentry_seq if cur_r.sentry_seq is not None else cur_r.frame_index
            if cur_seq != prev_seq + 1:
                return None, f"incomplete_g3_evidence(non_contiguous_frames={prev_r.frame_id}->{cur_r.frame_id})"
            if prev_r.g3_max_gap_ns is None or cur_r.g3_max_gap_ns is None:
                return None, "g3_uncalibrated"
            if cur_ns - prev_ns > min(prev_r.g3_max_gap_ns, cur_r.g3_max_gap_ns):
                return None, "g3_gap_exceeded"
        if any(fr.sentry_chain_id is None or fr.capture_monotonic_ns is None or fr.g3_max_gap_ns is None for fr in recs):
            return None, "g3_uncalibrated"
        return recs, "ok"

    def approx_ram_mb(self, *, reclaim_expired: bool = True) -> float:
        """Exact total retained bytes across ALL entries in _by_id (0 hidden memory)."""
        return round(self._total_retained_bytes(reclaim_expired=reclaim_expired) / (1024 * 1024), 2)
