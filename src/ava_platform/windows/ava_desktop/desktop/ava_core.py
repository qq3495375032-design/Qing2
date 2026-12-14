"""AVA v0.1.1 General-Purpose Local Perception Core (Hardened after Independent Audit).

Fixes verified against independent audit probes:
1. Event-Frame Strict Binding: get_state() ALWAYS pairs an event_id with its exact
   event.frame_id (never mixes an old event_id with a newer unrelated ring frame).
2. Explicit Stream-Drop / Capture Health: capture failures (WINDOW_CLOSED, capture_failed,
   hw_black_no_fallback) immediately surface ok=False + capture_status instead of disguising
   stale frames as healthy; separates 'captured_below_threshold' from 'capture_failed'.
3. Zero Orphan Memory Leaks + Hard Combined Byte Budget (<= 16 MiB):
   - Ring Buffer stores compressed JPEG 92 (4:4:4 subsampling=0) bytes, NEVER long-lived
     uncompressed RGB PIL Images (decodes transiently on demand).
   - Strict invariant: _by_id == _frames U _pinned (0 orphan references, 0 hidden bytes).
4. Frame-1 Sentry Baseline: frame 1 establishes baseline without artificially waking Sentry.
5. Privacy Guardrail: sensitive window titles (login/password/bank/pay/OTP) automatically
   block capture storage and cloud delivery; single-window mode forbids silent desktop fallback.
6. 128x80 RGB Triple-Lock Diff: catches global shifts, 16x10 patch changes, AND sharp
   16x16 small-badge status changes on 2.5K screens while keeping CPU cost ~1 ms.
"""
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import atexit
import base64
import hashlib
import json
import os
import threading
import time
import uuid
import weakref
from typing import Any, Callable, Deque, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFile

# Prevent Pillow JPEG buffer overflow on high-entropy 2.5K/4K frames
ImageFile.MAXBLOCK = 8 * 1024 * 1024

import ava_target_lock as _target_lock_module
from ava_target_lock import (
    Win32TargetMutexLock,
    _get_k32_mutex,
    _K32_MUTEX_INIT_LOCK,
    _PROCESS_ACTIVE_TARGETS,
    _PROCESS_TARGET_LOCK_GUARD,
    _WAIT_ABANDONED,
    _WAIT_FAILED,
    _WAIT_OBJECT_0,
    _WAIT_TIMEOUT,
)

from ava_transport import (
    CancellableHTTPTransaction,
    HTTPTransport,
    TransportCancelledError,
    _CallableTransportAdapter,
    _CallableTransportTransaction,
    as_cancellable_transport,
)

from ava_budget import SharedBudgetTracker, parse_strict_int

from ava_ring_buffer import (
    BoundedRingBuffer,
    EventRecord,
    FrameRecord,
    _RetainedByteBudget,
    _frames_share_g3_identity,
    box_iou,
    compute_grid_signature,
    dual_lock_diff,
    encode_image_b64,
    encode_jpeg_b64,
    encode_jpeg_bytes,
    triple_lock_diff,
)

from win_capture import (
    _probe_visible_windows_privacy,
    build_window_target_id,
    capture_target,
    capture_target_with_identity,
    check_visible_windows_privacy,
    find_window,
    is_sensitive_title,
    set_below_normal_priority,
)

_ORIG_CAPTURE_TARGET = capture_target


def __getattr__(name: str) -> Any:
    if name == "_K32_MUTEX_DLL":
        return _target_lock_module._K32_MUTEX_DLL
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _release_runtime_lock_weak(rt_ref) -> None:
    rt = rt_ref()
    if rt is not None:
        try:
            rt._release_target_lock()
        except Exception:
            pass


class TwoAxisPolicyController:
    """Two-Axis (Temporal x Spatial) Policy Controller with TTL, Cooldown & Interruptible Sentry."""

    TEMPORAL_PRESETS = {
        "sentry": {"heartbeat_ms": 30000, "global_wake": 0.06, "patch_wake": 0.16, "peak_wake": 0.45, "max_ttl_s": 300},
        "normal": {"heartbeat_ms": 10000, "global_wake": 0.025, "patch_wake": 0.065, "peak_wake": 0.25, "max_ttl_s": 120},
        "focus": {"heartbeat_ms": 3000, "global_wake": 0.015, "patch_wake": 0.04, "peak_wake": 0.20, "max_ttl_s": 15},
    }
    SPATIAL_PRESETS = {
        "overview": {"max_width": 768, "quality": 85},
        "full": {"max_width": None, "quality": 90},
        "roi": {"max_width": None, "quality": 92},
    }

    def __init__(self, max_images: int = 80, max_pulls: int = 12, max_focus_activations: int = 5):
        self.temporal_mode = "normal"
        self.spatial_mode = "overview"
        self.focus_roi: Optional[List[float]] = None
        self.task_description = ""
        self.mode_expires_ms: Optional[int] = None
        self.focus_cooldown_until_ms: int = -1
        self.focus_activations = 0
        self.max_focus_activations = max_focus_activations
        self.max_images = max_images
        self.max_pulls = max_pulls
        self.images_sent = 0
        self.pulls_used = 0
        self.per_event_pulls: Dict[str, List[List[float]]] = {}
        self.per_event_g3_pulled: Dict[str, bool] = {}

    def tick_ttl(self, now_ms: int) -> Optional[str]:
        if self.temporal_mode != "normal" and self.mode_expires_ms is not None and now_ms >= self.mode_expires_ms:
            old = self.temporal_mode
            self.temporal_mode = "normal"
            self.mode_expires_ms = None
            if old == "focus":
                self.focus_cooldown_until_ms = now_ms + 10000
            return f"ttl_decay:{old}->normal"
        return None

    def set_policy(
        self,
        now_ms: int,
        temporal_mode: Optional[str] = None,
        spatial_mode: Optional[str] = None,
        ttl_s: Optional[int] = None,
        focus_roi: Optional[List[float]] = None,
        task_description: Optional[str] = None,
    ) -> Dict[str, Any]:
        notes = []
        if task_description is not None:
            self.task_description = str(task_description)[:300]

        if temporal_mode is not None:
            tm = str(temporal_mode).strip().lower()
            if tm not in self.TEMPORAL_PRESETS:
                return {"accepted": False, "reason": f"unknown temporal_mode: {tm}"}
            if tm == "focus":
                if self.focus_activations >= self.max_focus_activations:
                    notes.append("rejected_focus_budget_exhausted; kept current temporal_mode")
                elif now_ms < self.focus_cooldown_until_ms:
                    notes.append("rejected_focus_cooldown; kept current temporal_mode")
                else:
                    clamped = max(5, min(self.TEMPORAL_PRESETS["focus"]["max_ttl_s"], int(ttl_s or 15)))
                    self.temporal_mode = "focus"
                    self.mode_expires_ms = now_ms + clamped * 1000
                    self.focus_activations += 1
                    notes.append(f"temporal=focus(ttl={clamped}s)")
            elif tm == "sentry":
                clamped = max(10, min(self.TEMPORAL_PRESETS["sentry"]["max_ttl_s"], int(ttl_s or 60)))
                self.temporal_mode = "sentry"
                self.mode_expires_ms = now_ms + clamped * 1000
                notes.append(f"temporal=sentry(ttl={clamped}s)")
            else:
                self.temporal_mode = "normal"
                self.mode_expires_ms = None
                notes.append("temporal=normal")

        if spatial_mode is not None:
            sm = str(spatial_mode).strip().lower()
            if sm not in self.SPATIAL_PRESETS:
                return {"accepted": False, "reason": f"unknown spatial_mode: {sm}"}
            self.spatial_mode = sm
            notes.append(f"spatial={sm}")

        if focus_roi is not None:
            if len(focus_roi) == 4:
                x1, y1, x2, y2 = [float(v) for v in focus_roi]
                x1, y1 = max(0.0, min(0.95, x1)), max(0.0, min(0.95, y1))
                x2, y2 = max(x1 + 0.05, min(1.0, x2)), max(y1 + 0.05, min(1.0, y2))
                self.focus_roi = [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)]
                notes.append(f"focus_roi={self.focus_roi}")
            else:
                self.focus_roi = None

        return {
            "accepted": True,
            "temporal_mode": self.temporal_mode,
            "spatial_mode": self.spatial_mode,
            "focus_roi": self.focus_roi,
            "notes": notes,
        }

    def check_sentry_interrupt(self, title_changed: bool, global_diff: float, max_patch_diff: float, peak_pixel_diff: float) -> Tuple[bool, str]:
        """Interrupt Sentry immediately on universal scene/window/modal changes (no game keywords!)."""
        if self.temporal_mode != "sentry":
            return False, ""
        cfg = self.TEMPORAL_PRESETS["sentry"]
        if title_changed:
            self.temporal_mode = "normal"
            self.mode_expires_ms = None
            return True, "window_title_changed"
        if global_diff >= cfg["global_wake"]:
            self.temporal_mode = "normal"
            self.mode_expires_ms = None
            return True, f"global_scene_change({global_diff:.3f})"
        if max_patch_diff >= cfg["patch_wake"]:
            self.temporal_mode = "normal"
            self.mode_expires_ms = None
            return True, f"local_modal_change({max_patch_diff:.3f})"
        if peak_pixel_diff >= cfg["peak_wake"]:
            self.temporal_mode = "normal"
            self.mode_expires_ms = None
            return True, f"sharp_badge_change({peak_pixel_diff:.3f})"
        return False, ""

    def validate_pull_crop(self, key: str, box: List[float]) -> Tuple[bool, str, Optional[List[float]]]:
        if self.pulls_used >= self.max_pulls:
            return False, "session_pull_budget_exceeded", None
        prev_boxes = self.per_event_pulls.get(key, [])
        if len(prev_boxes) >= 2:
            return False, "per_event_pull_limit_reached(max=2)", None
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return False, "invalid_box_format(expected [x1,y1,x2,y2] in 0..1)", None
        x1, y1, x2, y2 = [float(v) for v in box]
        x1, y1 = max(0.0, min(0.95, x1)), max(0.0, min(0.95, y1))
        x2, y2 = max(x1 + 0.05, min(1.0, x2)), max(y1 + 0.05, min(1.0, y2))
        clamped = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
        area = (clamped[2] - clamped[0]) * (clamped[3] - clamped[1])
        if area < 0.005 or area > 0.85:
            return False, f"box_area_out_of_bounds({area:.3f})", None
        for pb in prev_boxes:
            if box_iou(clamped, pb) >= 0.85:
                return False, "duplicate_roi_rejected(IoU>=0.85)", None
        self.pulls_used += 1
        self.per_event_pulls.setdefault(key, []).append(clamped)
        return True, "ok", clamped

    def validate_pull_g3(self, key: str) -> Tuple[bool, str]:
        if self.pulls_used >= self.max_pulls:
            return False, "session_pull_budget_exceeded"
        if self.per_event_g3_pulled.get(key):
            return False, "g3_already_pulled_for_event"
        self.pulls_used += 1
        self.per_event_g3_pulled[key] = True
        return True, "ok"


@dataclass(frozen=True)
class RequestContext:
    session_id: str
    target_generation: int
    privacy_epoch: int
    consumer_id: str
    consumer_generation: int
    request_id: str
    source_frame_id: Optional[str]
    window_id: str
    capture_target_id: str
    source_hwnd: Optional[int]
    source_pid: Optional[int]
    source_process_create_time: Optional[int]
    context_epoch: int
    window_title: str
    captured_at_ms: Optional[int]
    sentry_cloud_generation: Optional[int] = None

    @property
    def owner(self) -> str:
        return f"{self.consumer_id}:gen_{self.consumer_generation}"

    @property
    def window_scope(self) -> tuple:
        return (
            self.window_id, self.capture_target_id, self.source_hwnd,
            self.source_pid, self.source_process_create_time, self.context_epoch,
            self.window_title,
        )


@dataclass
class _SentryDelivery:
    event: EventRecord
    context: RequestContext
    reservation_id: str
    lease_id: str
    accepted: bool = False


@dataclass
class _RequestReservation:
    budget: SharedBudgetTracker
    reservation_id: str
    context: RequestContext
    started: bool = False


@dataclass
class _RegisteredTransport:
    transaction: Any
    context: Optional[RequestContext]
    reservation: Optional[_RequestReservation] = None
    evidence: tuple = ()


@dataclass(eq=False)
class _RefreshWaiter:
    deadline: float
    cancel_event: Optional[threading.Event]

    def waiting(self, now: float) -> bool:
        return now < self.deadline and not (self.cancel_event and self.cancel_event.is_set())


@dataclass
class _CaptureRequest:
    done: threading.Event = field(default_factory=threading.Event)
    result: Optional[Dict[str, Any]] = None
    refresh_scope: Optional[tuple] = None
    waiters: List[_RefreshWaiter] = field(default_factory=list)
    frame_id: Optional[str] = None
    completed_at: Optional[float] = None


@dataclass(frozen=True)
class _CaptureTask:
    task_id: int
    session_id: str
    target_generation: int
    privacy_epoch: int
    privacy_block_generation: int
    mode: str
    target_id: str
    hwnd: Optional[int]
    pid: Optional[int]
    process_create_time: Optional[int]
    target_title: str
    allow_screen_fallback: bool
    request: Optional[_CaptureRequest]


class AVARuntime:
    """Standalone Local Perception Runtime (v0.1.1 Audit-Hardened)."""

    # Triple-Lock thresholds: global, 16x10 patch, AND crisp 16x16 badge peak
    DEDUP_GLOBAL_MAX = 0.015
    DEDUP_PATCH_MAX = 0.035
    DEDUP_PEAK_MAX = 0.22
    STOP_TIMEOUT_S = 2.0
    MAX_REFRESH_WAITERS = 8

    def __init__(
        self,
        evidence_dir: Optional[Path] = None,
        capture_fn: Optional[Callable] = None,
        privacy_guard: bool = True,
        save_evidence_to_disk: bool = False,
        visible_windows_fn: Optional[Callable] = None,
        enforce_target_lock: Optional[bool] = None,
        g3_gap_ns: Optional[Dict[str, int]] = None,
    ):
        set_below_normal_priority()
        self._runtime_id: str = f"rt:{os.getpid()}:{uuid.uuid4().hex[:12]}"
        self.evidence_dir = evidence_dir or (Path(__file__).resolve().parent / "runtime_evidence")
        self.save_evidence_to_disk = bool(save_evidence_to_disk)
        if self.save_evidence_to_disk:
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._capture_fn = capture_fn
        self._enforce_target_lock: bool = (capture_fn is None) if enforce_target_lock is None else bool(enforce_target_lock)
        self._visible_windows_fn = visible_windows_fn
        self.privacy_guard = privacy_guard
        self._allow_screen_fallback = False
        self._lifecycle_lock = threading.Lock()
        self._lock = threading.RLock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        # Lock order, where both are needed: _lock -> _control_lock.
        self._control_lock = threading.Lock()
        self.stop_requested = threading.Event()
        self._capture_wake = threading.Event()
        self._stop_done = threading.Event()
        self._stop_done.set()
        self._stop_started = 0.0
        self._stop_state = "STOPPED"
        self._purge_on_stop = False
        self._stop_result: Dict[str, Any] = {}
        self._stopped_count = 0
        self._capture_idle = threading.Event()
        self._capture_idle.set()
        self._pending_capture: Optional[_CaptureRequest] = None
        self._active_request: Optional[_CaptureRequest] = None
        self._startup_request: Optional[_CaptureRequest] = None
        self._capture_task: Optional[_CaptureTask] = None
        self._capture_task_seq = 0
        self._target_generation = 0
        self._mutex_release_ms = 0.0
        self._capture_metrics: Dict[str, Dict[str, float]] = {}
        self._target_hwnd: Optional[int] = None
        self._target_pid: Optional[int] = None
        self._target_process_create_time: Optional[int] = None
        self._capture_mode: str = "desktop_capture"
        self._capture_target_id: str = "desktop_capture"
        self._target_title: str = ""
        self._capture_fps: float = 2.0
        self._session_id: str = ""
        self._t0_ms: int = 0
        self._capture_order = 0
        self._sentry_enabled = False
        self._sentry_cloud_enabled = False
        self._sentry_cloud_generation = 0
        self._sentry_cloud_cancel = threading.Event()
        self._sentry_cloud_executing: Dict[str, int] = {}
        self._sentry_seq = 0
        self._sentry_generation = 0
        self._sentry_chain_id = None
        self._sentry_chain_scope = None
        self._sentry_chain_previous = None
        self._sentry_chain_start_gap = False
        self._g3_gap_ns = dict(g3_gap_ns or {})
        if any(mode not in TwoAxisPolicyController.TEMPORAL_PRESETS or type(gap) is not int or gap <= 0
               for mode, gap in self._g3_gap_ns.items()):
            raise ValueError("G3 calibration requires positive integer nanoseconds per known mode")
        self._frame_seq: int = 0
        self._event_seq: int = 0
        self._last_sent_ms: int = -999999
        self._last_delivered_event_id: Optional[str] = None
        self._sentry_delivery: Optional[_SentryDelivery] = None

        # Explicit stream health & privacy state
        self.capture_status: str = "idle"
        self.consecutive_capture_failures: int = 0
        self.last_capture_error: str = ""
        self.privacy_blocked: bool = False
        self.privacy_reason: str = ""
        self.privacy_epoch: int = 0
        self.privacy_block_generation = 0
        self._privacy_incident: Optional[tuple] = None
        self._pending_reservations: Dict[str, _RequestReservation] = {}
        self._epoch_cancel_event: threading.Event = threading.Event()
        self._inflight_transports: Dict[str, _RegisteredTransport] = {}
        self._consumer_generations: Dict[str, int] = {}
        self._active_consumers: Dict[str, int] = {}
        self._closed_consumers: Set[str] = set()

        self.ring = BoundedRingBuffer(max_frames=24, max_bytes=16 * 1024 * 1024, max_pinned=8)
        self.policy = TwoAxisPolicyController()
        self.budget = getattr(self, "budget_factory", SharedBudgetTracker)()
        self.delivered_cache: Deque[Tuple[str, np.ndarray, str]] = deque(maxlen=4)
        self.events: Deque[EventRecord] = deque(maxlen=50)
        self._ordinary_slot: Optional[EventRecord] = None
        self._ordinary_first_change_ms: int = -999999
        self._ordinary_last_change_ms: int = -999999
        self._transient_queue: Deque[EventRecord] = deque()
        self._max_transient_queue: int = 4
        self._transient_ttl_ms: int = 15000
        self.settle_ms: int = 1500
        self.max_coalesce_wait_ms: int = 5000
        self.events_by_id: Dict[str, EventRecord] = {}
        self.events_by_frame_id: Dict[str, EventRecord] = {}
        self.rolling_memory: Deque[str] = deque(maxlen=3)
        self._context_epoch = 0
        self._active_request_window: Optional[tuple] = None
        self._committed_requests = weakref.WeakValueDictionary()
        self._target_lock: Optional[Win32TargetMutexLock] = None
        self.stats: Dict[str, Any] = {}
        atexit.register(_release_runtime_lock_weak, weakref.ref(self))

    def _acquire_target_lock(self, target_key: str) -> Tuple[bool, str]:
        """Acquire atomic Windows Named Mutex for target_key (cross-process + in-process exclusive)."""
        ok, msg, lock_obj = Win32TargetMutexLock.acquire(target_key, owner_id=self._runtime_id)
        if not ok or lock_obj is None:
            return False, msg
        self._target_lock = lock_obj
        return True, msg

    def _release_target_lock(
        self, caller_owner_id: Optional[str] = None, *, timeout_s: Optional[float] = 2.0,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        with self._lock:
            lk = self._target_lock
            if lk is None:
                return True, None
            owner = self._runtime_id if caller_owner_id is None else str(caller_owner_id)
            if owner != lk.owner_id or not self._capture_idle.is_set():
                return False, None
            worker = self._thread
            if worker is not None and worker.is_alive() and worker is not threading.current_thread():
                return False, None
        started = time.perf_counter()
        released = lk.release(owner, timeout_s=timeout_s)
        release_result = lk.release_result()
        with self._lock:
            self._mutex_release_ms = (time.perf_counter() - started) * 1000
            if released and self._target_lock is lk:
                self._target_lock = None
        return released, release_result

    def get_lock_info(self) -> Dict[str, Any]:
        with self._lock:
            lk = self._target_lock
            if lk is None:
                return {"locked": False, "target_key": None, "mutex_name": None, "owner_id": self._runtime_id, "owner_pid": os.getpid(), "recovered_abandoned": False}
            return lk.info()

    def _detach_transports_unlocked(self, matches) -> List[Any]:
        ids = [tid for tid, entry in self._inflight_transports.items() if matches(entry.context)]
        handles = []
        for tid in ids:
            entry = self._inflight_transports.pop(tid)
            if entry.reservation is not None and not entry.reservation.started:
                entry.reservation.budget.release_reservation(entry.reservation.reservation_id)
            handles.append(entry.transaction)
        for rid, reservation in list(self._pending_reservations.items()):
            if not reservation.started and matches(reservation.context):
                self._pending_reservations.pop(rid)
                reservation.budget.release_reservation(rid)
        return handles

    def _cancel_all_inflight_transports_unlocked(self) -> List[Any]:
        return self._detach_transports_unlocked(lambda _: True)

    def _enter_privacy_block(self, reason_code: str, *, incident_key: Any = None) -> List[Any]:
        """Invalidate a newly observed incident; repeated observations retain its token."""
        incident = (reason_code, None) if incident_key is None else ('observed', incident_key)
        if self.privacy_blocked and incident == self._privacy_incident:
            return []
        self._privacy_incident = incident
        self.privacy_block_generation += 1
        with self._control_lock:
            self.privacy_epoch += 1
            self._abort_ask_refresh_unlocked("privacy_blocked")
        self._epoch_cancel_event.set()
        self.privacy_blocked = True
        self.privacy_reason = str(reason_code or "privacy_blocked")
        self._active_request_window = None
        self.stats["privacy_blocks"] = self.stats.get("privacy_blocks", 0) + 1
        self._ordinary_slot = None
        self._ordinary_first_change_ms = -999999
        self._ordinary_last_change_ms = -999999
        self._transient_queue.clear()
        self.delivered_cache.clear()
        self.rolling_memory.clear()
        self.ring.purge_all()
        return self._cancel_all_inflight_transports_unlocked()

    @staticmethod
    def _cancel_transports(transports: List[Any]) -> None:
        for tx in transports:
            try:
                tx.cancel()
            except Exception:
                pass

    def _open_consumer_unlocked(self, consumer_id: str) -> Optional[int]:
        if not self._running or self.stop_requested.is_set():
            return None
        generation = self._active_consumers.get(consumer_id)
        if generation is None:
            generation = self._consumer_generations.get(consumer_id, 0) + 1
            self._consumer_generations[consumer_id] = generation
            self._active_consumers[consumer_id] = generation
        if consumer_id == "sentry" and consumer_id in self._closed_consumers:
            self._sentry_generation += 1
            self._sentry_chain_id = None
        self._closed_consumers.discard(consumer_id)
        return generation

    def open_consumer(self, consumer_id: str) -> Optional[int]:
        """Explicitly open or reattach a consumer; the Runtime owner is unchanged."""
        with self._lock:
            with self._control_lock:
                return self._open_consumer_unlocked(consumer_id)

    def _detach_consumer_transports_unlocked(self, consumer_id: str, generation: int) -> List[Any]:
        return self._detach_transports_unlocked(
            lambda ctx: ctx is not None and (ctx.consumer_id, ctx.consumer_generation) == (consumer_id, generation)
        )

    def revoke_consumer_transactions(self, consumer_id: str, consumer_generation: int) -> int:
        with self._lock:
            with self._control_lock:
                handles = self._detach_consumer_transports_unlocked(consumer_id, consumer_generation)
        self._cancel_transports(handles)
        return len(handles)

    def close_consumer(self, consumer_id: str, generation: Optional[int] = None) -> bool:
        with self._lock:
            with self._control_lock:
                current = self._active_consumers.get(consumer_id)
                if generation is not None and current != generation:
                    return False
                self._active_consumers.pop(consumer_id, None)
                self._closed_consumers.add(consumer_id)
                if consumer_id == "ask":
                    self._abort_ask_refresh_unlocked("consumer_closed")
                handles = self._detach_consumer_transports_unlocked(consumer_id, current) if current is not None else []
            if current is not None:
                self.ring.revoke_owner_leases(f"{consumer_id}:gen_{current}")
            if consumer_id == "sentry":
                self.rolling_memory.clear()
        self._cancel_transports(handles)
        return True

    def set_sentry_enabled(self, enabled: bool, caller_role: str = "owner") -> Dict[str, Any]:
        if caller_role != "owner":
            return {"ok": False, "error": "observer_cannot_mutate_watch_policy"}
        handles = []
        with self._lock:
            with self._control_lock:
                if not self._running or self.stop_requested.is_set():
                    return {"ok": False, "error": "runtime_stopping"}
                if enabled == self._sentry_enabled:
                    return {"ok": True, "enabled": enabled}
                self._sentry_enabled = enabled
                if enabled:
                    self._closed_consumers.discard("sentry")
                    self._open_consumer_unlocked("sentry")
                else:
                    generation = self._active_consumers.pop("sentry", None)
                    self._closed_consumers.add("sentry")
                    if generation is not None:
                        handles = self._detach_consumer_transports_unlocked("sentry", generation)
                        self.ring.revoke_owner_leases(f"sentry:gen_{generation}")
                self._sentry_generation += 1
                self._sentry_chain_id = None
                self._sentry_chain_previous = None
                self._sentry_first_sample = True
                self._last_sent_ms = -999999
                self._ordinary_slot = None
                self._ordinary_first_change_ms = self._ordinary_last_change_ms = -999999
                self._transient_queue.clear()
                self.delivered_cache.clear()
                self.rolling_memory.clear()
                self._protect_queued_evidence()
                self._capture_wake.set()
        self._cancel_transports(handles)
        return {"ok": True, "enabled": enabled}

    def set_sentry_cloud(self, enabled: bool, *, expected=None) -> Dict[str, Any]:
        # Close the admission gate even when a synchronous commit holds _lock.
        with self._control_lock:
            if not self._running or self.stop_requested.is_set():
                return {"ok": False, "error": "runtime_stopping"}
            if expected is not None and expected != (self._session_id, self._target_generation, self._sentry_cloud_generation, self.privacy_epoch, self._context_epoch):
                return {"ok": False, "error": "scope_changed"}
            revoked = self._sentry_cloud_generation
            if enabled == self._sentry_cloud_enabled:
                return {"ok": True, "enabled": enabled, "generation": revoked}
            self._sentry_cloud_generation += 1
            generation = self._sentry_cloud_generation
            self._sentry_cloud_enabled = enabled
            if enabled:
                self._sentry_cloud_cancel = threading.Event()
            else:
                self._sentry_cloud_cancel.set()
        if not enabled:
            with self._lock:
                handles = self._detach_transports_unlocked(
                    lambda ctx: ctx is not None and ctx.consumer_id == "sentry"
                    and ctx.sentry_cloud_generation == revoked
                )
                delivery = self._sentry_delivery
                if delivery is not None and delivery.context.sentry_cloud_generation == revoked:
                    self.finish_sentry_delivery(delivery)
            self._cancel_transports(handles)
        return {"ok": True, "enabled": enabled, "generation": generation}

    def sentry_cloud_status(self) -> tuple:
        with self._control_lock:
            enabled = self._sentry_cloud_enabled and self._running and not self.stop_requested.is_set()
            executing = self._sentry_cloud_executing.values()
            if any(not enabled or gen != self._sentry_cloud_generation for gen in executing):
                activity = "cancelling"
            elif executing:
                activity = "busy"
            else:
                activity = "idle"
            return enabled, activity, self._sentry_cloud_generation

    def sentry_cloud_cancel_event(self, generation: Optional[int]) -> Optional[threading.Event]:
        if generation is None:
            return None
        with self._control_lock:
            if self._sentry_cloud_enabled and generation == self._sentry_cloud_generation:
                return self._sentry_cloud_cancel
        cancelled = threading.Event()
        cancelled.set()
        return cancelled

    def make_request_context(
        self, consumer_id: str, evidence: Dict[str, Any], *, consumer_generation: Optional[int] = None,
        text_only: bool = False, sentry_cloud_generation: Optional[int] = None,
    ) -> Tuple[Optional[RequestContext], str]:
        """Bind a request to its original evidence, without retaining any pixel buffers."""
        with self._lock:
            if consumer_generation is None:
                consumer_generation = evidence.get("consumer_generation")
            if consumer_generation is None:
                if consumer_id in self._closed_consumers:
                    return None, "consumer_closed"
                with self._control_lock:
                    consumer_generation = self._open_consumer_unlocked(consumer_id)
                if consumer_generation is None:
                    return None, "runtime_stopped"
            ctx = RequestContext(
                session_id=evidence.get("session_id") or "",
                target_generation=evidence.get("target_generation", self._target_generation),
                privacy_epoch=evidence.get("privacy_epoch", -1),
                consumer_id=consumer_id,
                consumer_generation=consumer_generation,
                request_id=uuid.uuid4().hex,
                source_frame_id=None if text_only else evidence.get("source_frame_id", evidence.get("frame_id")),
                window_id=evidence.get("window_id"),
                capture_target_id=evidence.get("capture_target_id"),
                source_hwnd=evidence.get("source_hwnd"),
                source_pid=evidence.get("source_pid"),
                source_process_create_time=evidence.get("source_process_create_time"),
                context_epoch=evidence.get("context_epoch"),
                window_title=evidence.get("window_title"),
                captured_at_ms=evidence.get("captured_at_ms"),
                sentry_cloud_generation=sentry_cloud_generation,
            )
            ok, error = self._check_request_unlocked(ctx)
            return (ctx if ok else None), error

    def _check_request_unlocked(self, ctx: RequestContext) -> Tuple[bool, str]:
        if not self._running or self.stop_requested.is_set():
            return False, "runtime_stopped"
        if ctx.target_generation != self._target_generation:
            return False, "target_changed"
        ok, error = self._check_commit_unlocked(ctx.session_id, ctx.privacy_epoch)
        if not ok:
            return False, error
        if self._active_consumers.get(ctx.consumer_id) != ctx.consumer_generation:
            return False, "consumer_closed"
        if ctx.sentry_cloud_generation is not None and (
            ctx.consumer_id != "sentry" or not self._sentry_cloud_enabled
            or ctx.sentry_cloud_generation != self._sentry_cloud_generation
        ):
            return False, "sentry_cloud_revoked"
        if self.capture_status != "ok":
            return False, f"capture_stream_unhealthy({self.capture_status})"
        if ctx.context_epoch != self._context_epoch or ctx.window_scope != self._active_request_window:
            return False, "window_changed"
        if ctx.request_id in self._committed_requests:
            return False, "request_already_committed"
        return True, "ok"

    def reserve_request(self, ctx: RequestContext, estimated_tokens: int) -> Tuple[bool, str, Optional[str]]:
        with self._lock, self._control_lock:
            ok, error = self._check_request_unlocked(ctx)
            if not ok:
                return False, error, None
            budget = self.budget
            ok, error, rid = budget.acquire_reservation(ctx.consumer_id, estimated_tokens)
            if ok:
                self._pending_reservations[rid] = _RequestReservation(budget, rid, ctx)
            return ok, error, rid

    def _check_send_unlocked(self, ctx: RequestContext, evidence: tuple) -> Tuple[bool, str]:
        ok, error = self._check_request_unlocked(ctx)
        if not ok:
            return ok, error
        for expected in evidence:
            frame = self.ring.get(expected["frame_id"])
            if frame is None:
                return False, "frame_expired"
            if frame.identity() != expected or frame.session_id != ctx.session_id or frame.privacy_epoch != ctx.privacy_epoch:
                return False, "frame_identity_mismatch"
        return True, "ok"

    def begin_local_request(self, ctx: RequestContext, rid: str, evidence: tuple) -> Tuple[bool, str]:
        """Admission for synchronous injected callers which have no HTTP handle."""
        with self._lock, self._control_lock:
            ok, error = self._check_send_unlocked(ctx, evidence)
            if not ok:
                return ok, error
            hold = self._pending_reservations.get(rid)
            if hold is None or hold.context is not ctx or hold.started:
                return False, "reservation_inactive"
            allowed, error = hold.budget.admit_reservation(rid)
            if not allowed:
                return False, error
            hold.started = True
            return True, "ok"

    def finish_local_reservation(self, rid: str, **usage) -> None:
        with self._lock:
            hold = self._pending_reservations.pop(rid, None)
        if hold is not None:
            hold.budget.settle_reservation(rid, **usage)

    def accept_transport_request(
        self, session_id: str, privacy_epoch: int, transport: Any, req: Any,
        timeout: float = 25.0, require_healthy_stream: bool = False,
        _pre_accept_hook: Optional[Callable[[], None]] = None,
        request_context: Optional[RequestContext] = None, reservation_id: Optional[str] = None,
        evidence: tuple = (),
    ) -> Tuple[bool, str, Optional[str], Optional[Any]]:
        """Publish a legal transaction and its budget hold together before network I/O."""
        if _pre_accept_hook is not None:
            _pre_accept_hook()
        if self.stop_requested.is_set():
            return False, "runtime_stopped", None, None

        def check_registration():
            if not self._running:
                return False, "runtime_stopped", None
            ok, error = self._check_commit_unlocked(session_id, privacy_epoch)
            if not ok:
                return False, error, None
            if require_healthy_stream and self.capture_status != "ok":
                return False, f"capture_stream_unhealthy({self.capture_status})", None
            if request_context is None:
                return True, "ok", None
            if require_healthy_stream and not evidence:
                return False, "missing_source_identity_binding", None
            ok, error = self._check_send_unlocked(request_context, evidence)
            if not ok:
                return False, error, None
            hold = self._pending_reservations.get(reservation_id)
            if hold is None or hold.context is not request_context or hold.started:
                return False, "reservation_inactive", None
            return True, "ok", hold

        with self._lock, self._control_lock:
            ok, error, _ = check_registration()
            if not ok:
                return False, error, None, None

        # accept constructs a handle. Calling an injected factory is outside the locks.
        try:
            tx = as_cancellable_transport(transport).accept(req, timeout)
        except Exception:
            return False, "transport_unavailable", None, None
        with self._lock, self._control_lock:
            ok, error, hold = check_registration()
            if ok:
                if hold is not None:
                    self._pending_reservations.pop(reservation_id)
                tx_id = f"tx:{uuid.uuid4().hex}"
                self._inflight_transports[tx_id] = _RegisteredTransport(tx, request_context, hold, evidence)
                return True, "ok", tx_id, tx
        self._cancel_transports([tx])
        return False, error, None, None

    def execute_transport_request(self, tx_id: str) -> Any:
        """The worker owns settlement after send, even if the caller has already returned."""
        with self._lock, self._control_lock:
            entry = self._inflight_transports.get(tx_id)
            if entry is None:
                raise TransportCancelledError("cancelled_before_execute", sent=False)
            if entry.context is not None:
                ok, error = self._check_send_unlocked(entry.context, entry.evidence)
                if not ok:
                    raise TransportCancelledError(error, sent=False)
            if entry.reservation is not None:
                hold = entry.reservation
                delivery = self._sentry_delivery
                managed = delivery is not None and delivery.context is entry.context
                if managed:
                    self._prune_expired_transients(int(time.perf_counter() * 1000) - self._t0_ms)
                    if delivery.accepted or not (self._ordinary_slot is delivery.event or any(
                        event is delivery.event for event in self._transient_queue
                    )):
                        raise TransportCancelledError("sentry_event_no_longer_queued", sent=False)
                allowed, error = hold.budget.admit_reservation(hold.reservation_id)
                if not allowed:
                    raise TransportCancelledError(error, sent=False)
                if managed:
                    self._accept_sentry_delivery_unlocked(delivery)
                hold.started = True
                if hold.context.sentry_cloud_generation is not None:
                    self._sentry_cloud_executing[hold.context.request_id] = hold.context.sentry_cloud_generation
            if hasattr(self, "start_wire"):
                self.start_wire(entry.context)
        response = None
        sent = True
        succeeded = False
        try:
            response = self.wire(entry) if hasattr(self, "wire") else entry.transaction.execute()
            succeeded = True
            return response
        except TransportCancelledError as exc:
            response = exc.response
            sent = exc.sent
            raise
        finally:
            if entry.reservation is not None:
                hold = entry.reservation
                tokens = None
                if response is not None:
                    try:
                        usage = json.loads(response).get("usage") or {}
                        tokens = usage.get("total_tokens")
                        if tokens is None and usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
                            tokens = int(usage["prompt_tokens"]) + int(usage["completion_tokens"])
                    except (TypeError, ValueError, AttributeError):
                        pass
                valid, _ = self.validate_commit(
                    hold.context.session_id, hold.context.privacy_epoch, request_context=hold.context,
                )
                hold.budget.settle_reservation(hold.reservation_id, actual_tokens=tokens, sent=sent,
                                               succeeded=succeeded, discarded_by_privacy=not valid)
                if hold.context.sentry_cloud_generation is not None:
                    with self._control_lock:
                        self._sentry_cloud_executing.pop(hold.context.request_id, None)

    def release_transport_request(self, tx_id: Optional[str]) -> None:
        if not tx_id:
            return
        with self._lock:
            entry = self._inflight_transports.pop(tx_id, None)
            if entry is not None and entry.reservation is not None and not entry.reservation.started:
                entry.reservation.budget.release_reservation(entry.reservation.reservation_id)

    def _leave_privacy_block(self, expected_token: int) -> bool:
        if not self.privacy_blocked or self.privacy_block_generation != expected_token:
            return False
        self.privacy_epoch += 1
        self.privacy_blocked = False
        self.privacy_reason = ""
        self._privacy_incident = None
        self._epoch_cancel_event = threading.Event()
        self.delivered_cache.clear()
        self.rolling_memory.clear()
        return True

    def get_epoch_cancel_event(self, session_id: str, privacy_epoch: int) -> threading.Event:
        """Return an Event that fires immediately if privacy blocks or the session/epoch changes."""
        with self._lock:
            ok, _ = self._check_commit_unlocked(session_id, privacy_epoch)
            if not ok:
                ev = threading.Event()
                ev.set()
                return ev
            return self._epoch_cancel_event

    def make_send_gate(
        self, session_id: str, privacy_epoch: int, request_context: Optional[RequestContext] = None,
    ) -> Callable[[], Tuple[bool, str]]:
        """Return a thread-safe pre-send check executed right inside the network transport thread."""
        def _gate() -> Tuple[bool, str]:
            with self._lock:
                if request_context is not None:
                    return self._check_request_unlocked(request_context)
                return self._check_commit_unlocked(session_id, privacy_epoch)
        return _gate

    def _check_commit_unlocked(
        self,
        session_id: str,
        privacy_epoch: int,
        window_id: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Return (ok, fixed_status_code) — NEVER interpolates raw sensitive titles."""
        if self.privacy_blocked:
            return False, "privacy_blocked"
        if session_id != self._session_id:
            return False, "session_changed"
        if int(privacy_epoch) != int(self.privacy_epoch):
            return False, "privacy_epoch_changed"
        if self.stop_requested.is_set():
            return False, "runtime_stopped"
        if window_id is not None and self.ring._frames:
            cur_wid = self.ring._frames[-1].window_id
            if cur_wid and cur_wid != window_id:
                return False, "window_changed"
        return True, "ok"

    def validate_commit(
        self,
        session_id: str,
        privacy_epoch: int,
        window_id: Optional[str] = None,
        *, request_context: Optional[RequestContext] = None,
    ) -> Tuple[bool, str]:
        """Verify that an in-flight request/response is still valid to commit to local state, history, or logs."""
        with self._lock, self._control_lock:
            if request_context is not None:
                return self._check_request_unlocked(request_context)
            return self._check_commit_unlocked(session_id, privacy_epoch, window_id=window_id)

    def atomic_commit(
        self,
        session_id: str,
        privacy_epoch: int,
        commit_fn: Callable[[], Any],
        window_id: Optional[str] = None,
        _pre_lock_hook: Optional[Callable[[], None]] = None,
        *, request_context: Optional[RequestContext] = None,
        persist_fn: Optional[Callable[[], None]] = None,
    ) -> Tuple[bool, str, Any]:
        """Admit once under both locks; retain the Runtime lock through the commit."""
        if _pre_lock_hook is not None:
            _pre_lock_hook()
        with self._lock:
            with self._control_lock:
                if request_context is None:
                    ok, reason = self._check_commit_unlocked(session_id, privacy_epoch, window_id=window_id)
                else:
                    ok, reason = self._check_request_unlocked(request_context)
                if not ok:
                    return False, reason, None
                if request_context is not None:
                    self._committed_requests[request_context.request_id] = request_context
            # Admission is final; callbacks may wait on consumer locks or do old-session I/O.
            value = commit_fn()
            if persist_fn is not None:
                persist_fn()
            return True, "ok", value

    def start_watch(
        self,
        window_title: str = "",
        hwnd: Optional[int] = None,
        full_screen: bool = False,
        allow_screen_fallback: bool = False,
        capture_fps: float = 2.0,
        temporal_mode: str = "normal",
        spatial_mode: str = "overview",
        ttl_s: Optional[int] = None,
        task_description: str = "",
        max_images: int = 80,
        max_pulls: int = 12,
        capture_target_id: Optional[str] = None,
        caller_role: str = "owner",
        *,
        sentry_enabled: bool = True,
        purge_on_stop: bool = False,
    ) -> Dict[str, Any]:
        # Strict lifecycle ownership check BEFORE touching any running state!
        if caller_role != "owner":
            return {"ok": False, "error": "observer_cannot_start_runtime", "runtime_role": str(caller_role)}

        state_error = self._start_blocked_by_stop()
        if state_error:
            return {"ok": False, "error": state_error}
        with self._lifecycle_lock:
            state_error = self._start_blocked_by_stop()
            if state_error:
                return {"ok": False, "error": state_error}
            if self._stop_state != "STOPPED":
                stopped = self.stop_watch()
                if not stopped["ok"]:
                    return stopped

            with self._lock:
                with self._control_lock:
                    self.stop_requested = threading.Event()
                    self._stop_done = threading.Event()
                    self._stop_result = {}
                    self._stop_state = "STARTING"
                    self._sentry_cloud_enabled = False
                    self._sentry_cloud_generation += 1
                    self._sentry_cloud_cancel.set()
                    self._purge_on_stop = purge_on_stop
                    self._target_generation += 1
                    self._startup_request = _CaptureRequest()
                    startup = self._startup_request
                try:
                    target = self._resolve_watch_target(window_title, hwnd, full_screen, capture_target_id)
                    if isinstance(target, dict):
                        info = target
                    else:
                        info = self._start_target_unlocked(
                            *target, allow_screen_fallback, capture_fps, temporal_mode,
                            spatial_mode, ttl_s, task_description, max_images, max_pulls, startup, sentry_enabled,
                        )
                except BaseException:
                    self._begin_stop()
                    raise

            if not info["ok"]:
                self.stop_watch()
                return info
            if self._capture_fn is not None:
                # Injected providers are manually stepped by the legacy synthetic harness.
                try:
                    self._capture_startup(startup, sentry_enabled)
                except BaseException:
                    self._begin_stop()
                    raise
                finally:
                    self._finish_capture_request(startup)
            startup.done.wait()
            if startup.result and not startup.result["ok"]:
                return startup.result
            with self._lock:
                info["capture_status"] = self.capture_status
            return info

    def _resolve_watch_target(self, window_title, hwnd, full_screen, capture_target_id):
        target_hwnd = None
        target_pid = None
        target_ct = None
        target_title = "FULL_SCREEN"
        capture_mode = "desktop_capture"
        resolved_target_id = "desktop_capture"
        if self._capture_fn is None and not full_screen:
            win = find_window(title_substring=window_title, hwnd=hwnd)
            if win is None:
                return {"ok": False, "error": f"window_not_found(title='{window_title}', hwnd={hwnd})"}
            target_hwnd = win["hwnd"]
            target_pid = win.get("pid")
            target_ct = win.get("process_create_time")
            if target_pid is None or target_ct is None:
                return {"ok": False, "error": "window_identity_unverifiable(missing_pid_or_process_create_time)"}
            target_title = win["title"]
            capture_mode = "single_window"
            resolved_target_id = win.get("capture_target_id") or build_window_target_id(target_hwnd, target_pid, target_ct)
        elif self._capture_fn is not None and not full_screen and hwnd is not None:
            target_hwnd = int(hwnd)
            capture_mode = "single_window"
            resolved_target_id = str(capture_target_id).strip() if capture_target_id else build_window_target_id(target_hwnd, None, None)
        elif self._capture_fn is not None and capture_target_id:
            resolved_target_id = str(capture_target_id).strip()
            capture_mode = "desktop_capture" if resolved_target_id == "desktop_capture" else "single_window"

        return target_hwnd, target_pid, target_ct, target_title, capture_mode, resolved_target_id

    def _start_target_unlocked(
        self, target_hwnd, target_pid, target_ct, target_title, capture_mode,
        resolved_target_id, allow_screen_fallback, capture_fps, temporal_mode,
        spatial_mode, ttl_s, task_description, max_images, max_pulls, startup, sentry_enabled,
    ) -> Dict[str, Any]:
        lock_msg = "not_enforced"
        if self._enforce_target_lock:
            lock_key = resolved_target_id if resolved_target_id else "desktop_capture"
            lock_ok, lock_msg = self._acquire_target_lock(lock_key)
            if not lock_ok:
                return {"ok": False, "error": lock_msg}

        self._target_hwnd = target_hwnd
        self._target_pid = target_pid
        self._target_process_create_time = target_ct
        self._capture_mode = capture_mode
        self._capture_target_id = resolved_target_id
        self._target_title = target_title
        self._allow_screen_fallback = bool(allow_screen_fallback)
        self._capture_fps = max(0.5, min(10.0, float(capture_fps)))
        # Guaranteed unique capture session UUID even when two runtimes start within the same millisecond!
        self._session_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        self._t0_monotonic_ns = time.monotonic_ns()
        self._t0_ms = int(time.perf_counter() * 1000)
        self._sentry_enabled = sentry_enabled
        self._sentry_first_sample = True
        self._sentry_seq = 0
        self._sentry_generation += 1
        self._sentry_chain_id = None
        self._sentry_chain_previous = None
        self._frame_seq = 0
        self._event_seq = 0
        self._last_sent_ms = -999999
        self._last_delivered_event_id = None
        self._sentry_delivery = None
        self.capture_status = "idle"
        self.consecutive_capture_failures = 0
        self.last_capture_error = ""
        self.privacy_blocked = False
        self.privacy_reason = ""
        self.privacy_epoch = 0
        self._privacy_incident = None
        self._capture_metrics.clear()
        self._mutex_release_ms = 0.0

        self.ring.purge_all()
        self.ring = BoundedRingBuffer(max_frames=24, max_bytes=16 * 1024 * 1024, max_pinned=8)
        self.policy = TwoAxisPolicyController(max_images=max_images, max_pulls=max_pulls)
        self.budget = getattr(self, "budget_factory", SharedBudgetTracker)()
        self.delivered_cache.clear()
        self.events.clear()
        self._ordinary_slot = None
        self._ordinary_first_change_ms = -999999
        self._ordinary_last_change_ms = -999999
        self._transient_queue.clear()
        self.events_by_id.clear()
        self.events_by_frame_id.clear()
        self.rolling_memory.clear()
        self._context_epoch = 0
        self._active_request_window = None
        self._committed_requests.clear()
        self._closed_consumers.clear()
        if not sentry_enabled:
            self._closed_consumers.add("sentry")
        self.stats = {
            "frames_captured": 0,
            "idle_static_skips": 0,
            "capture_failures": 0,
            "privacy_blocks": 0,
            "events_created": 0,
            "images_sent": 0,
            "outbound_encodes": 0,
            "outbound_encode_cache_hits": 0,
            "dedup_unchanged_skips": 0,
            "dedup_revisit_pointers": 0,
            "sentry_interrupts": 0,
            "ordinary_coalesced": 0,
            "page_departure_preserved": 0,
            "transient_promoted": 0,
            "transient_dropped_overflow": 0,
            "transient_dropped_expired": 0,
            "pulls_crop": 0,
            "pulls_g3": 0,
            "pulls_rejected": 0,
        }
        pol = self.policy.set_policy(
            now_ms=0,
            temporal_mode=temporal_mode,
            spatial_mode=spatial_mode,
            ttl_s=ttl_s,
            task_description=task_description,
        )

        with self._control_lock:
            if self.stop_requested.is_set():
                return {"ok": False, "error": "runtime_stopping"}
            self._epoch_cancel_event = threading.Event()
            self._running = True
            self._stop_state = "RUNNING"
        if self._capture_fn is None:
            worker = threading.Thread(
                target=self._loop, args=(startup,), name="ava-capture", daemon=True,
            )
            worker.start()
            self._thread = worker
        return {
            "ok": True,
            "session_id": self._session_id,
            "capture_mode": self._capture_mode,
            "capture_target_id": self._capture_target_id,
            "target_hwnd": self._target_hwnd,
            "target_pid": self._target_pid,
            "target_process_create_time": self._target_process_create_time,
            "target_title": self._target_title,
            "capture_fps": self._capture_fps,
            "policy": pol,
            "target_lock_status": lock_msg,
        }

    def _refresh_scope_unlocked(self) -> tuple:
        return (self._session_id, self._target_generation, self.privacy_epoch,
                self._active_consumers.get("ask"))

    def _request_needed_unlocked(self, request: Optional[_CaptureRequest]) -> bool:
        if request is None or request.result is not None:
            return False
        if request.refresh_scope is None:
            return True
        now = time.monotonic()
        return (request.refresh_scope == self._refresh_scope_unlocked()
                and any(waiter.waiting(now) for waiter in request.waiters))

    def _abort_ask_refresh_unlocked(self, error: str) -> None:
        for request in (self._pending_capture, self._active_request):
            if request is not None and request.refresh_scope is not None and request.result is None:
                request.result = {"ok": False, "error": error}
                request.done.set()
                if self._pending_capture is request:
                    self._pending_capture = None

    def request_ask_refresh(
        self, consumer_generation: int, timeout_s: float = 1.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Join the single pending capture or a compatible in-flight capture."""
        waiter = _RefreshWaiter(time.monotonic() + max(0.0, timeout_s), cancel_event)
        if cancel_event and cancel_event.is_set():
            return {"ok": False, "error": "refresh_cancelled"}
        with self._control_lock:
            if self.stop_requested.is_set():
                return {"ok": False, "error": self._stop_error_unlocked()}
            if self._stop_state != "RUNNING" or self._capture_fn is not None:
                return {"ok": False, "error": "capture_worker_unavailable"}
            scope = self._refresh_scope_unlocked()
            if scope[-1] is None or scope[-1] != consumer_generation:
                return {"ok": False, "error": "consumer_closed"}
            request = next((req for req in (self._active_request, self._pending_capture)
                            if req is not None and req.refresh_scope == scope
                            and self._request_needed_unlocked(req)), None)
            if request is None:
                if self._pending_capture is not None and self._request_needed_unlocked(self._pending_capture):
                    return {"ok": False, "error": "capture_busy"}
                request = _CaptureRequest(refresh_scope=scope)
                self._pending_capture = request
            if len(request.waiters) >= self.MAX_REFRESH_WAITERS:
                return {"ok": False, "error": "refresh_waiter_capacity"}
            request.waiters.append(waiter)
            self._capture_wake.set()

        try:
            while True:
                with self._control_lock:
                    if cancel_event and cancel_event.is_set():
                        return {"ok": False, "error": "refresh_cancelled"}
                    if request.result is not None:
                        if request.result["ok"] and request.completed_at > waiter.deadline:
                            return {"ok": False, "error": "refresh_timeout"}
                        return dict(request.result)
                    remaining = waiter.deadline - time.monotonic()
                    if remaining <= 0:
                        return {"ok": False, "error": "refresh_timeout"}
                request.done.wait(min(remaining, 0.02) if cancel_event else remaining)
        finally:
            with self._control_lock:
                request.waiters.remove(waiter)
                if self._pending_capture is request and not self._request_needed_unlocked(request):
                    self._pending_capture = None

    def request_capture(self, timeout_s: float = 1.0) -> Dict[str, Any]:
        """Request one worker capture; only a single pending request is admitted."""
        request = _CaptureRequest()
        with self._control_lock:
            if self.stop_requested.is_set():
                return {"ok": False, "error": self._stop_error_unlocked()}
            if self._stop_state != "RUNNING" or self._capture_fn is not None:
                return {"ok": False, "error": "capture_worker_unavailable"}
            if self._pending_capture is not None:
                return {"ok": False, "error": "capture_busy"}
            self._pending_capture = request
            self._capture_wake.set()
        request.done.wait(timeout=max(0.0, timeout_s))
        with self._control_lock:
            if request.result is None:
                request.result = {"ok": False, "error": "refresh_timeout"}
                if self._pending_capture is request:
                    self._pending_capture = None
            return request.result

    def _finish_capture_request(self, request: Optional[_CaptureRequest], event=None, error=None) -> None:
        if request is None:
            return
        with self._control_lock:
            if request.result is None:
                if request.refresh_scope is not None and error is None:
                    if request.refresh_scope != self._refresh_scope_unlocked():
                        error = "privacy_blocked" if self.privacy_blocked else "target_changed"
                    elif request.frame_id is None:
                        error = "refresh_unavailable"
                request.result = {"ok": False, "error": error} if error is not None else {"ok": True, "event": event}
                if request.refresh_scope is not None and error is None:
                    request.result["frame_id"] = request.frame_id
                    request.result["consumer_generation"] = request.refresh_scope[-1]
                    request.completed_at = time.monotonic()
                request.done.set()
            if self._active_request is request:
                self._active_request = None
            if self._startup_request is request:
                self._startup_request = None

    def _capture_startup(self, startup: _CaptureRequest, sentry_enabled: bool):
        # Standalone watchers explicitly request their first sample at startup.
        return self._capture_once(request=startup, scheduled=sentry_enabled,
                                  capture_reason="internal_target_validation")

    def _loop(self, startup: _CaptureRequest) -> None:
        request = startup
        try:
            self._finish_capture_request(startup, self._capture_startup(startup, self._sentry_enabled))
            next_capture = time.perf_counter()
            period = None
            clock_generation = self._sentry_generation
            while not self.stop_requested.is_set():
                with self._control_lock:
                    request = self._pending_capture
                    self._pending_capture = None
                    self._active_request = request
                    self._capture_wake.clear()
                    enabled = self._sentry_enabled
                    generation = self._sentry_generation
                started = time.perf_counter()
                if generation != clock_generation:
                    clock_generation, next_capture, period = generation, started, None
                due = enabled and started >= next_capture
                if due:
                    with self._lock:
                        fps = self._capture_fps
                        if self.policy.temporal_mode == "sentry":
                            fps = min(fps, 0.8)
                        period = period or (1.0 / max(0.25, fps))
                        missed = int((started - next_capture) / period)
                        due_at = next_capture + missed * period
                        period = 1.0 / max(0.25, fps)
                        next_capture = due_at + period
                        if self._sentry_enabled and self._sentry_generation == generation:
                            self._record_sentry_misses(missed)
                            self._capture_metric("sentry_drift_ms", (started - due_at) * 1000)
                if request is not None or due:
                    event = self._capture_once(request=request, scheduled=due,
                                               capture_reason="ask_refresh",
                                               scheduled_generation=generation if due else None)
                    self._finish_capture_request(request, event)
                if not self.stop_requested.is_set():
                    timeout = max(0.0, next_capture - time.perf_counter()) if self._sentry_enabled else None
                    self._capture_wake.wait(timeout=timeout)
        except Exception as exc:
            with self._lock:
                self.capture_status = "thread_error"
                self.consecutive_capture_failures += 1
                self.last_capture_error = f"thread_exception({type(exc).__name__}: {exc})"
                self.stats["capture_failures"] += 1
            self._finish_capture_request(request, error="thread_error")
            self._begin_stop()
        finally:
            with self._lock:
                target_lock = self._target_lock
            if target_lock is not None:
                target_lock.request_release(self._runtime_id)

    def _enqueue_transient(self, ev: EventRecord) -> None:
        """Store a transient spike (e.g. A->B->A popup clue) in its own bounded queue with drop tracking."""
        if len(self._transient_queue) >= self._max_transient_queue:
            self._transient_queue.popleft()
            self.stats["transient_dropped_overflow"] += 1
        self._transient_queue.append(ev)
        self.stats["transient_promoted"] += 1

    def _prune_expired_transients(self, now_ms: int) -> None:
        old_count = len(self._transient_queue)
        while self._transient_queue and (now_ms - self._transient_queue[0].timestamp_ms) > self._transient_ttl_ms:
            self._transient_queue.popleft()
            self.stats["transient_dropped_expired"] += 1
        if len(self._transient_queue) != old_count:
            self._protect_queued_evidence()

    def _protect_queued_evidence(self) -> None:
        events = list(self._transient_queue)
        if self._ordinary_slot is not None:
            events.append(self._ordinary_slot)
        self.ring.set_event_protection(
            fid for event in events for fid in (event.frame_id, *event.g3_frame_ids)
        )

    def _route_event_to_slots(self, ev: EventRecord, now_ms: int) -> None:
        """Two-channel routing with cross-title page preservation and anti-starvation tracking:
        - Ordinary changes coalesce into ONE _ordinary_slot (1.5s quiet settle OR 5s max wait).
        - If user spent >=1.5s on a page and switches to a DIFFERENT window title before delivery,
          promote the departed page into _transient_queue so switching pages never erases it!
        - If an unsettled _ordinary_slot B immediately reverts back to A (revisit/unchanged),
          promote B into _transient_queue so subsequent ordinary changes cannot evict it!
        """
        self._prune_expired_transients(now_ms)
        if ev.dedup_status == "changed":
            self.ring.pin(ev.frame_id)
            prev = self._ordinary_slot
            has_undelivered_prev = (
                prev is not None
                and prev.dedup_status == "changed"
                and prev.event_id != self._last_delivered_event_id
            )
            if has_undelivered_prev:
                dwell_ms = now_ms - self._ordinary_first_change_ms
                empty_fg_flicker = (
                    (ev.window_title == "FULL_SCREEN" and prev.window_title.startswith("FULL_SCREEN ("))
                    or (prev.window_title == "FULL_SCREEN" and ev.window_title.startswith("FULL_SCREEN ("))
                )
                different_page = (ev.window_title != prev.window_title) and not empty_fg_flicker
                if different_page and dwell_ms >= self.settle_ms:
                    self._enqueue_transient(prev)
                    self.stats["page_departure_preserved"] += 1
                    self._ordinary_slot = ev
                    self._ordinary_first_change_ms = now_ms
                    self._ordinary_last_change_ms = now_ms
                else:
                    self.stats["ordinary_coalesced"] += 1
                    self._ordinary_slot = ev
                    # Preserve _ordinary_first_change_ms so continuous scrolling cannot starve forever!
                    self._ordinary_last_change_ms = now_ms
            else:
                self._ordinary_slot = ev
                self._ordinary_first_change_ms = now_ms
                self._ordinary_last_change_ms = now_ms
        elif ev.dedup_status in ("unchanged", "revisit"):
            # A -> B -> A revert clue: preserve unsettled B in independent transient queue!
            if (
                self._ordinary_slot is not None
                and self._ordinary_slot.dedup_status == "changed"
                and self._ordinary_slot.event_id != self._last_delivered_event_id
            ):
                self._enqueue_transient(self._ordinary_slot)
                self._ordinary_slot = None
                self._ordinary_first_change_ms = -999999
            if self._ordinary_slot is None:
                self._ordinary_slot = ev
                self._ordinary_first_change_ms = now_ms
                self._ordinary_last_change_ms = now_ms
        self._protect_queued_evidence()

    def _classify_dedup(self, sig: np.ndarray, title: str) -> Tuple[str, Optional[str]]:
        if not self.delivered_cache:
            return "changed", None
        last_fid, last_sig, last_title = self.delivered_cache[-1]
        lg, lp, lpk = triple_lock_diff(sig, last_sig)
        if title == last_title and lg <= self.DEDUP_GLOBAL_MAX and lp <= self.DEDUP_PATCH_MAX and lpk <= self.DEDUP_PEAK_MAX:
            return "unchanged", last_fid
        for old_fid, old_sig, old_title in list(self.delivered_cache)[:-1]:
            if old_title != title:
                continue
            og, op, opk = triple_lock_diff(sig, old_sig)
            if og <= self.DEDUP_GLOBAL_MAX and op <= self.DEDUP_PATCH_MAX and opk <= self.DEDUP_PEAK_MAX:
                return "revisit", old_fid
        return "changed", None

    def step_capture(
        self,
        synthetic_image: Optional[Image.Image] = None,
        synthetic_title: Optional[str] = None,
        synthetic_t_ms: Optional[int] = None,
        synthetic_window_id: Optional[str] = None,
        synthetic_capture_status: Optional[str] = None,
        synthetic_capture_mode: Optional[str] = None,
        synthetic_capture_target_id: Optional[str] = None,
        synthetic_source_hwnd: Optional[int] = None,
        synthetic_source_pid: Optional[int] = None,
        synthetic_process_create_time: Optional[int] = None,
        *,
        synthetic_monotonic_ns: Optional[int] = None,
        synthetic_wall_ms: Optional[int] = None,
        capture_reason: str = "scheduled_sentry",
    ) -> Optional[EventRecord]:
        """Keep synthetic stepping compatible; real requests go through the capture worker."""
        if synthetic_image is None and self._capture_fn is None:
            return self.request_capture().get("event")
        return self._capture_once(
            synthetic_image=synthetic_image, synthetic_title=synthetic_title,
            synthetic_t_ms=synthetic_t_ms, synthetic_wall_ms=synthetic_wall_ms,
            synthetic_monotonic_ns=synthetic_monotonic_ns, capture_reason=capture_reason,
            synthetic_window_id=synthetic_window_id,
            synthetic_capture_status=synthetic_capture_status, synthetic_capture_mode=synthetic_capture_mode,
            synthetic_capture_target_id=synthetic_capture_target_id, synthetic_source_hwnd=synthetic_source_hwnd,
            synthetic_source_pid=synthetic_source_pid, synthetic_source_process_create_time=synthetic_process_create_time,
        )

    def _capture_metric(self, key: str, elapsed_ms: float) -> None:
        metric = self._capture_metrics.setdefault(key, {"count": 0, "total": 0.0, "max": 0.0})
        metric["count"] += 1
        metric["total"] += elapsed_ms
        metric["max"] = max(metric["max"], elapsed_ms)

    @contextmanager
    def _capture_lock(self):
        waiting = time.perf_counter()
        with self._lock:
            acquired = time.perf_counter()
            self._capture_metric("lock_wait_ms", (acquired - waiting) * 1000)
            try:
                yield
            finally:
                self._capture_metric("lock_hold_ms", (time.perf_counter() - acquired) * 1000)

    def _capture_current(self, task: _CaptureTask, scheduled: bool) -> bool:
        """Caller holds _lock and _control_lock; no I/O in this check."""
        return (
            self._running and not self.stop_requested.is_set() and self._capture_task is task
            and self._session_id == task.session_id and self.privacy_epoch == task.privacy_epoch
            and self.privacy_block_generation == task.privacy_block_generation
            and self._target_generation == task.target_generation and self._target_hwnd == task.hwnd
            and self._target_pid == task.pid and self._target_process_create_time == task.process_create_time
            and self._capture_mode == task.mode and self._capture_target_id == task.target_id
            and (scheduled or task.request is None or self._request_needed_unlocked(task.request))
        )

    def _record_sentry_misses(self, count: int) -> None:
        if count <= 0:
            return
        self._sentry_seq += count
        self._sentry_chain_id = None
        self.stats["sentry_missed_slots"] = self.stats.get("sentry_missed_slots", 0) + count

    def _capture_once(
        self, *, request: Optional[_CaptureRequest] = None, scheduled: bool = False,
        synthetic_t_ms: Optional[int] = None, synthetic_monotonic_ns: Optional[int] = None,
        synthetic_wall_ms: Optional[int] = None, capture_reason: str = "scheduled_sentry",
        scheduled_generation: Optional[int] = None, **synthetic: Any,
    ) -> Optional[EventRecord]:
        if capture_reason not in ("scheduled_sentry", "internal_target_validation", "ask_refresh"):
            raise ValueError("invalid capture_reason")

        def reason_for_live_demand():
            if scheduled and (scheduled_generation is None or (
                self._sentry_enabled and self._sentry_generation == scheduled_generation
            )):
                return "scheduled_sentry"
            if scheduled and request is None:
                return None
            return capture_reason
        with self._capture_lock():
            with self._control_lock:
                if not self._running or self.stop_requested.is_set() or self._capture_task is not None:
                    return None
                reason = reason_for_live_demand()
                if reason is None or (
                    request is not None and reason != "scheduled_sentry" and not self._request_needed_unlocked(request)
                ):
                    return None
                self._capture_task_seq += 1
                self._capture_order += 1
                frame_index = self._capture_order
                task = _CaptureTask(
                    self._capture_task_seq, self._session_id, self._target_generation, self.privacy_epoch,
                    self.privacy_block_generation, self._capture_mode, self._capture_target_id, self._target_hwnd, self._target_pid,
                    self._target_process_create_time, self._target_title, self._allow_screen_fallback, request,
                )
                self._capture_task = task
                self._capture_idle.clear()

        im = None
        owns_im = False
        cancel_after_capture = []
        try:
            started = time.perf_counter()
            im, owns_im, title, cap_status, source, incident = self._capture_pixels(task, **synthetic)
            capture_ms = (time.perf_counter() - started) * 1000
            wall_ms = time.time_ns() // 1_000_000 if synthetic_wall_ms is None else synthetic_wall_ms
            monotonic_ns = synthetic_monotonic_ns
            if monotonic_ns is None:
                monotonic_ns = (self._t0_monotonic_ns + synthetic_t_ms * 1_000_000
                                if synthetic_t_ms is not None else time.monotonic_ns())
            cap_mode, cap_target_id, win_id, src_hwnd, src_pid, src_ct = source
            actual = self._capture_fn is None and synthetic.get("synthetic_image") is None
            if actual and cap_status == "ok" and (
                (cap_mode, cap_target_id) != (task.mode, task.target_id)
                or (task.mode == "single_window"
                    and (src_hwnd, src_pid, src_ct) != (task.hwnd, task.pid, task.process_create_time))
            ):
                cap_status = "window_recycled_mismatch"
            if self.privacy_guard and im is not None and cap_status == "ok":
                sensitive, category = is_sensitive_title(title)
                if sensitive:
                    cap_status = "sensitive_window_title"
                    incident = (source, category)
                elif task.hwnd is None and self._visible_windows_fn is not None:
                    blocked, reason, incident = _probe_visible_windows_privacy(self._visible_windows_fn)
                    if blocked:
                        cap_status = reason

            with self._capture_lock():
                self._capture_metric("win32_capture_ms" if actual else "injected_capture_ms", capture_ms)
                with self._control_lock:
                    reason = reason_for_live_demand()
                    valid = reason is not None and self._capture_current(task, reason == "scheduled_sentry")
                    needs_refresh = request is not None and request.refresh_scope is not None and self._request_needed_unlocked(request)
                if not valid:
                    self._reject_capture_request(task)
                    return None
                if not self._accept_capture_status(cap_status, im is not None, cancel_after_capture, incident if incident is not None else (cap_status, source, title)):
                    if reason == "scheduled_sentry":
                        self._record_sentry_misses(1)
                    if request is not self._startup_request:
                        self._finish_capture_request(
                            request, error=self.capture_status if not self.privacy_blocked else "privacy_blocked"
                        )
                    return None
                self.stats["capture_rgb_peak_bytes"] = max(
                    self.stats.get("capture_rgb_peak_bytes", 0), im.width * im.height * len(im.getbands())
                )
                if reason == "internal_target_validation":
                    with self._control_lock:
                        if self._capture_current(task, scheduled) and (
                            not self.privacy_blocked or self._leave_privacy_block(task.privacy_block_generation)
                        ):
                            self._observe_capture_context(title, source)
                            self.stats["frames_captured"] += 1
                    return None
                proposal = self._prepare_frame(im, title, source, synthetic_t_ms, reason, force_retain=needs_refresh)
                if proposal is None:
                    return None
                with self._control_lock:
                    reason = reason_for_live_demand()
                    valid = reason is not None and self._capture_current(task, reason == "scheduled_sentry")
                    needs_refresh = request is not None and request.refresh_scope is not None and self._request_needed_unlocked(request)
                if not valid:
                    self._reject_capture_request(task)
                    return None

            started = time.perf_counter()
            jpeg_bytes, size = encode_jpeg_bytes(im, quality=90, max_width=None, subsampling=0)
            encode_ms = (time.perf_counter() - started) * 1000
            if owns_im:
                im.close()
                im = None

            with self._capture_lock():
                self._capture_metric("jpeg_encode_ms", encode_ms)
                self.stats["capture_jpeg_peak_bytes"] = max(self.stats.get("capture_jpeg_peak_bytes", 0), len(jpeg_bytes))
                # Keep only bounded in-memory publication behind the stop gate.
                with self._control_lock:
                    reason = reason_for_live_demand()
                    if reason is not None and self._capture_current(task, reason == "scheduled_sentry"):
                        return self._publish_frame(
                            title, source, proposal, jpeg_bytes, size, task.privacy_block_generation,
                            frame_index, wall_ms, monotonic_ns, reason, request,
                        )
                self._reject_capture_request(task)
                return None
        finally:
            if owns_im and im is not None:
                im.close()
            try:
                self._cancel_transports(cancel_after_capture)
            finally:
                with self._capture_lock():
                    self._capture_task = None
                    self._capture_idle.set()

    def _reject_capture_request(self, task: _CaptureTask) -> None:
        if self.stop_requested.is_set():
            error = "runtime_stopping"
        elif self.privacy_epoch != task.privacy_epoch:
            error = "privacy_blocked"
        elif task.target_generation != self._target_generation:
            error = "target_changed"
        else:
            error = "refresh_cancelled"
        self._finish_capture_request(task.request, error=error)

    def _capture_pixels(
        self, task: _CaptureTask, *, synthetic_image=None, synthetic_title=None,
        synthetic_window_id=None, synthetic_capture_status=None, synthetic_capture_mode=None,
        synthetic_capture_target_id=None, synthetic_source_hwnd=None, synthetic_source_pid=None,
        synthetic_source_process_create_time=None,
    ):
        cap_status = synthetic_capture_status or "ok"
        cap_mode = synthetic_capture_mode or task.mode
        cap_target_id = synthetic_capture_target_id or task.target_id
        src_hwnd: Optional[int] = synthetic_source_hwnd if synthetic_source_hwnd is not None else task.hwnd
        src_pid: Optional[int] = synthetic_source_pid if synthetic_source_pid is not None else task.pid
        src_ct: Optional[int] = synthetic_source_process_create_time if synthetic_source_process_create_time is not None else task.process_create_time
        win_id = synthetic_window_id or (
            build_window_target_id(src_hwnd, src_pid, src_ct)
            if (cap_mode == "single_window" and src_hwnd is not None)
            else (
                f"desktop_capture:{build_window_target_id(src_hwnd, src_pid, src_ct)}"
                if src_hwnd is not None else cap_target_id
            )
        )
        owns_im = False
        id_meta = {}
        if synthetic_image is not None:
            im, title = synthetic_image.convert("RGB"), (synthetic_title or task.target_title or "SYNTHETIC")
            owns_im = True
        elif self._capture_fn is not None:
            out = self._capture_fn()
            if len(out) == 4 and isinstance(out[3], dict):
                im, title, cap_status, id_meta = out
                cap_mode = id_meta.get("capture_mode", cap_mode)
                cap_target_id = id_meta.get("capture_target_id", cap_target_id)
                src_hwnd = id_meta.get("source_hwnd", src_hwnd)
                src_pid = id_meta.get("source_pid", src_pid)
                src_ct = id_meta.get("source_process_create_time", src_ct)
                win_id = id_meta.get("window_id") or (
                    f"desktop_capture:{build_window_target_id(src_hwnd, src_pid, src_ct)}"
                    if cap_mode == "desktop_capture" and src_hwnd is not None
                    else build_window_target_id(src_hwnd, src_pid, src_ct)
                )
            elif len(out) == 4:
                im, title, cap_status, win_id = out
            elif len(out) == 3:
                im, title, cap_status = out
            else:
                im, title = out
                if im is None:
                    cap_status = "window_closed" if str(title).upper() == "WINDOW_CLOSED" else "capture_failed"
            if synthetic_capture_status is not None:
                cap_status = synthetic_capture_status
        else:
            if capture_target is not _ORIG_CAPTURE_TARGET:
                # This compatibility seam borrows images from the legacy probe/provider.
                # The production Win32 helper transfers ownership to the capture worker.
                if self._visible_windows_fn is not None:
                    im, title, cap_status = capture_target(
                        task.hwnd,
                        allow_screen_fallback=task.allow_screen_fallback,
                        visible_windows_fn=self._visible_windows_fn,
                    )
                else:
                    im, title, cap_status = capture_target(
                        task.hwnd,
                        allow_screen_fallback=task.allow_screen_fallback,
                    )
            else:
                owns_im = True
                im, title, cap_status, id_meta = capture_target_with_identity(
                    task.hwnd,
                    allow_screen_fallback=task.allow_screen_fallback,
                    visible_windows_fn=self._visible_windows_fn,
                    expected_pid=task.pid,
                    expected_process_create_time=task.process_create_time,
                )
                cap_mode = id_meta.get("capture_mode", cap_mode)
                cap_target_id = id_meta.get("capture_target_id", cap_target_id)
                src_hwnd = id_meta.get("source_hwnd", src_hwnd)
                src_pid = id_meta.get("source_pid", src_pid)
                src_ct = id_meta.get("source_process_create_time", src_ct)
                win_id = id_meta.get("window_id", win_id)

        return im, owns_im, title, cap_status, (cap_mode, cap_target_id, win_id, src_hwnd, src_pid, src_ct), id_meta.get("_privacy_incident")

    def _accept_capture_status(self, cap_status: str, image_present: bool, cancelled: List[Any], incident_key: Any) -> bool:
        # Privacy blocked BEFORE or AFTER grab inside capture_target -> bump privacy_epoch, fixed status code only!
        PRIVACY_CAP_CODES = (
            "sensitive_window_title",
            "privacy_blocked_before_grab",
            "privacy_blocked_after_grab",
            "privacy_blocked_visible_window",
            "visible_sensitive_window",
            "visible_windows_unverifiable",
            "visible_windows_enum_failed",
            "visible_window_rect_read_failed",
            "visible_window_title_read_failed",
        )
        if cap_status in PRIVACY_CAP_CODES:
            if self.privacy_guard:
                cancelled.extend(self._enter_privacy_block(cap_status, incident_key=incident_key))
            self.capture_status = "ok"
            return False

        # Explicit title/window mismatch during capture -> refuse to store or upload!
        if cap_status == "title_window_mismatch":
            if self.capture_status != cap_status:
                self._context_epoch += 1
                self.rolling_memory.clear()
            self.capture_status = "title_window_mismatch"
            self.consecutive_capture_failures += 1
            self.last_capture_error = "title_window_mismatch"
            self.stats["capture_failures"] += 1
            return False

        # Explicit stream-drop / recycled-window / unverifiable-identity tracking
        if not image_present or cap_status != "ok":
            self.capture_status = cap_status if cap_status != "ok" else "capture_failed"
            self.consecutive_capture_failures += 1
            self.last_capture_error = self.capture_status
            self.stats["capture_failures"] += 1
            if self.capture_status == "window_recycled_mismatch":
                self._context_epoch += 1
                self._ordinary_slot = None
                self._transient_queue.clear()
                self.rolling_memory.clear()
                self.ring.purge_all()
            return False

        self.capture_status = "ok"
        self.consecutive_capture_failures = 0
        self.last_capture_error = ""
        return True

    def _prepare_frame(self, im, title, source, synthetic_t_ms, capture_reason, *, force_retain=False):
        cap_mode, cap_target_id, win_id, src_hwnd, src_pid, src_ct = source
        now_ms = synthetic_t_ms if synthetic_t_ms is not None else (int(time.perf_counter() * 1000) - self._t0_ms)
        if capture_reason == "ask_refresh":
            return now_ms, compute_grid_signature(im), None, False
        self.policy.tick_ttl(now_ms)

        # Fast 8.5ms signature FIRST; skip heavy JPEG encode completely on static idle frames!
        sig = compute_grid_signature(im)
        prev_frame = self.ring._frames[-1] if self.ring._frames else None
        source_changed = prev_frame is not None and (
            prev_frame.capture_mode, prev_frame.capture_target_id, prev_frame.window_id,
            prev_frame.source_hwnd, prev_frame.source_pid, prev_frame.source_process_create_time,
        ) != (cap_mode, cap_target_id, win_id, src_hwnd, src_pid, src_ct)
        cfg = self.policy.TEMPORAL_PRESETS[self.policy.temporal_mode]
        gap = now_ms - self._last_sent_ms
        if (
            not force_retain
            and not self.privacy_blocked
            and self._frame_seq >= 1
            and prev_frame is not None
            and prev_frame.sentry_generation == self._sentry_generation
            and prev_frame.context_epoch == self._context_epoch
            and not source_changed
            and prev_frame.privacy_epoch == self.privacy_epoch
            and prev_frame.window_id == win_id
            and title == prev_frame.window_title
            and gap < cfg["heartbeat_ms"]
        ):
            sg, sp, spk = triple_lock_diff(sig, prev_frame.signature)
            if sg <= 0.004 and sp <= 0.015 and spk <= 0.08:
                self.stats["frames_captured"] += 1
                self.stats["idle_static_skips"] += 1
                return None

        previous = (prev_frame.signature, prev_frame.window_title) if prev_frame is not None else None
        return now_ms, sig, previous, source_changed

    def _sentry_chain_for(self, source: tuple, monotonic_ns: int, gap_limit: Optional[int]) -> str:
        scope = (self._session_id, self._target_generation, self.privacy_epoch,
                 self._sentry_generation, self._context_epoch, source)
        previous = self._sentry_chain_previous
        gap_exceeded = False
        if self._sentry_chain_id is not None and scope == self._sentry_chain_scope and previous is not None:
            previous_ns, previous_limit = previous
            if gap_limit is not None and previous_limit is not None:
                gap_exceeded = monotonic_ns - previous_ns > min(gap_limit, previous_limit)
            if monotonic_ns < previous_ns:
                self._sentry_chain_id = None
        if self._sentry_chain_id is None or scope != self._sentry_chain_scope or gap_exceeded:
            self._sentry_chain_id = uuid.uuid4().hex
            self._sentry_chain_scope = scope
            self._sentry_chain_start_gap = gap_exceeded
            self._sentry_chain_frame_count = 0
        self._sentry_chain_frame_count += 1
        self._sentry_chain_previous = (monotonic_ns, gap_limit)
        return self._sentry_chain_id

    def _observe_capture_context(self, title: str, source: tuple) -> None:
        mode, target_id, window_id, hwnd, pid, create_time = source
        identity = (window_id, target_id, hwnd, pid, create_time)
        active = self._active_request_window
        if active is not None:
            old_title = active[-1]
            empty_title_flicker = mode == "desktop_capture" and (
                (title == "FULL_SCREEN" and old_title.startswith("FULL_SCREEN ("))
                or (old_title == "FULL_SCREEN" and title.startswith("FULL_SCREEN ("))
            )
            if active[:5] != identity or (title != old_title and not empty_title_flicker):
                self._context_epoch += 1
                self.rolling_memory.clear()
        self._active_request_window = (*identity, self._context_epoch, title)

    def _publish_frame(
        self, title, source, proposal, jpeg_bytes, size, expected_privacy_token,
        frame_index, wall_ms, monotonic_ns, capture_reason, request=None,
    ):
        cap_mode, cap_target_id, win_id, src_hwnd, src_pid, src_ct = source
        now_ms, sig, previous, source_changed = proposal
        w, h = size
        was_privacy_blocked = self.privacy_blocked
        if was_privacy_blocked:
            refresh_valid = request is not None and request.refresh_scope is not None and self._request_needed_unlocked(request)
            if not self._leave_privacy_block(expected_privacy_token):
                return None
            if refresh_valid:
                # This exact capture observed and validated the clean successor.
                request.refresh_scope = self._refresh_scope_unlocked()
        self._observe_capture_context(title, source)

        sha = hashlib.sha256(sig.tobytes()).hexdigest()[:16]
        self._frame_seq += 1
        fid = f"{self._session_id}:f{self._frame_seq:05d}"
        is_sentry = capture_reason == "scheduled_sentry"
        gap_limit = self._g3_gap_ns.get(self.policy.temporal_mode)
        chain = None
        if is_sentry:
            self._sentry_seq += 1
            chain = self._sentry_chain_for(source, monotonic_ns, gap_limit)
        fr = FrameRecord(
            frame_id=fid,
            frame_index=frame_index,
            timestamp_ms=now_ms,
            window_title=title,
            width=w,
            height=h,
            jpeg_bytes=jpeg_bytes,
            signature=sig,
            sha256=sha,
            approx_bytes=len(jpeg_bytes) + sig.nbytes,
            session_id=self._session_id,
            window_id=win_id,
            capture_mode=cap_mode,
            capture_target_id=cap_target_id,
            source_hwnd=src_hwnd,
            source_pid=src_pid,
            source_process_create_time=src_ct,
            privacy_epoch=self.privacy_epoch,
            captured_at_ms=wall_ms,
            capture_monotonic_ns=monotonic_ns,
            sentry_seq=self._sentry_seq if is_sentry else None,
            capture_reason=capture_reason,
            target_generation=self._target_generation,
            sentry_generation=self._sentry_generation if is_sentry else None,
            sentry_chain_id=chain,
            sentry_chain_start_gap=is_sentry and self._sentry_chain_start_gap and self._sentry_chain_frame_count < 3,
            g3_max_gap_ns=gap_limit if is_sentry else None,
            context_epoch=self._context_epoch,
        )
        if is_sentry:
            self._prune_expired_transients(now_ms)
        self.ring.push(fr)
        self.stats["frames_captured"] += 1
        if self.ring.get(fid) is None:
            if request is not None and request.refresh_scope is not None and request.result is None:
                request.result = {"ok": False, "error": "refresh_cache_full"}
                request.done.set()
            if is_sentry:
                self._sentry_chain_id = None
            return None
        if request is not None and request.refresh_scope is not None and self._request_needed_unlocked(request):
            request.frame_id = fid
        if not is_sentry:
            return None
        # Frame 1 (or first clean frame resuming after privacy block) establishes fresh baseline!
        first_sample = self._sentry_first_sample
        self._sentry_first_sample = False
        if first_sample or was_privacy_blocked:
            g_diff, p_diff, pk_diff = 0.0, 0.0, 0.0
            title_changed = False
            sentry_hit, sentry_reason = False, ""
        else:
            last_ev_fr = self.ring.get(self.events[-1].frame_id) if self.events else None
            if last_ev_fr is not None:
                ref_sig, ref_title = last_ev_fr.signature, last_ev_fr.window_title
            elif self.delivered_cache:
                ref_sig, ref_title = self.delivered_cache[-1][1], self.delivered_cache[-1][2]
            elif previous is not None:
                ref_sig, ref_title = previous
            else:
                ref_sig, ref_title = sig, title
            # Ignore transient empty foreground title flicker in FULL_SCREEN mode (e.g. taskbar click)
            empty_fg_flicker = (
                (title == "FULL_SCREEN" and ref_title.startswith("FULL_SCREEN ("))
                or (ref_title == "FULL_SCREEN" and title.startswith("FULL_SCREEN ("))
            )
            title_changed = (title != ref_title) and not empty_fg_flicker
            g_diff, p_diff, pk_diff = triple_lock_diff(sig, ref_sig)
            sentry_hit, sentry_reason = self.policy.check_sentry_interrupt(title_changed, g_diff, p_diff, pk_diff)
            if sentry_hit:
                self.stats["sentry_interrupts"] += 1

        cfg = self.policy.TEMPORAL_PRESETS[self.policy.temporal_mode]
        gap = now_ms - self._last_sent_ms
        triggered = (
            first_sample
            or was_privacy_blocked
            or sentry_hit
            or title_changed
            or g_diff >= cfg["global_wake"]
            or p_diff >= cfg["patch_wake"]
            or pk_diff >= cfg["peak_wake"]
            or gap >= cfg["heartbeat_ms"]
        )
        if not triggered:
            return None

        dedup_status, revisit_fid = self._classify_dedup(sig, title)
        reason = sentry_reason if sentry_hit else (
            "session_start" if first_sample else (
                "privacy_resumed" if was_privacy_blocked else (
                    "window_title_changed" if title_changed else (
                        "visual_change" if (g_diff >= cfg["global_wake"] or p_diff >= cfg["patch_wake"] or pk_diff >= cfg["peak_wake"])
                        else f"heartbeat_{self.policy.temporal_mode}"
                    )
                )
            )
        )
        self._event_seq += 1
        eid = f"ev{self._event_seq:04d}"
        g3_fids = self.ring.get_g3_frame_ids_for(fid)
        ev = EventRecord(
            event_id=eid,
            frame_id=fid,
            timestamp_ms=now_ms,
            window_title=title,
            reason=reason,
            global_diff=round(g_diff, 4),
            max_patch_diff=round(p_diff, 4),
            peak_pixel_diff=round(pk_diff, 4),
            dedup_status=dedup_status,
            revisit_of_frame_id=revisit_fid,
            sentry_interrupted=sentry_hit,
            session_id=self._session_id,
            window_id=win_id,
            capture_mode=cap_mode,
            capture_target_id=cap_target_id,
            source_hwnd=src_hwnd,
            source_pid=src_pid,
            source_process_create_time=src_ct,
            privacy_epoch=self.privacy_epoch,
            g3_frame_ids=g3_fids,
        )
        self.events.append(ev)
        self.events_by_id[eid] = ev
        self.events_by_frame_id[fid] = ev
        self.stats["events_created"] += 1
        self._last_sent_ms = now_ms

        self._route_event_to_slots(ev, now_ms)
        return ev

    def set_watch_policy(self, caller_role: str = "owner", **kwargs) -> Dict[str, Any]:
        if caller_role != "owner":
            return {
                "ok": False,
                "accepted": False,
                "error": "observer_cannot_mutate_watch_policy",
                "runtime_role": str(caller_role),
            }
        with self._lock:
            now_ms = (int(time.perf_counter() * 1000) - self._t0_ms) if self._running else 0
            return self.policy.set_policy(now_ms=now_ms, **kwargs)

    def record_context_note(self, note: str) -> None:
        with self._lock:
            clean = str(note or "").strip()
            if clean:
                self.rolling_memory.append(clean[:120])

    def _queued_sentry_error(self, event: EventRecord, frame: Optional[FrameRecord]) -> Optional[str]:
        if frame is None:
            return "frame_expired"
        if frame.session_id != self._session_id or frame.target_generation != self._target_generation:
            return "target_generation"
        if frame.privacy_epoch != self.privacy_epoch:
            return "privacy_epoch"
        if frame.sentry_generation != self._sentry_generation:
            return "sentry_generation"
        if frame.context_epoch != self._context_epoch:
            return "context_epoch"
        if frame.window_scope != self._active_request_window or frame.capture_mode != self._capture_mode:
            return "window_source"
        fields = ("session_id", "privacy_epoch", "capture_mode", "capture_target_id", "window_id",
                  "source_hwnd", "source_pid", "source_process_create_time", "window_title")
        if any(getattr(frame, key) != getattr(event, key) for key in fields):
            return "event_source"
        return None

    def _take_queued_sentry_event(self, event: EventRecord) -> None:
        if self._ordinary_slot is event:
            self._ordinary_slot = None
            self._ordinary_first_change_ms = -999999
        else:
            self._transient_queue = deque(item for item in self._transient_queue if item is not event)
        self._protect_queued_evidence()

    def _record_sentry_drop(self, event: EventRecord, reason: str) -> None:
        self._take_queued_sentry_event(event)
        self.stats["stale_context_dropped"] = self.stats.get("stale_context_dropped", 0) + 1
        key = f"sentry_dropped_{reason}"
        self.stats[key] = self.stats.get(key, 0) + 1

    def _accept_sentry_delivery_unlocked(self, delivery: _SentryDelivery) -> None:
        frame = self.ring.get(delivery.event.frame_id)
        # execute_transport_request has already revalidated this exact evidence.
        self._take_queued_sentry_event(delivery.event)
        self._last_delivered_event_id = delivery.event.event_id
        self.delivered_cache.append((frame.frame_id, frame.signature, frame.window_title))
        self.policy.images_sent += 1
        self.stats["images_sent"] += 1
        delivery.accepted = True

    def finish_sentry_delivery(self, delivery: _SentryDelivery) -> None:
        with self._lock:
            if self._sentry_delivery is delivery:
                self._sentry_delivery = None
                if not delivery.accepted:
                    self.stats["sentry_admission_released"] = self.stats.get("sentry_admission_released", 0) + 1
            self.ring.release_pin(delivery.lease_id)
            self.finish_local_reservation(delivery.reservation_id, sent=False)

    def get_state(
        self,
        include_image: bool = True,
        context_note: str = "",
        read_only_latest: bool = False,
        enforce_settle: bool = False,
        now_ms_override: Optional[int] = None,
        observer_read_only: bool = False,
        consume_without_image: bool = False,
        pin_delivered: bool = True,
        desktop_sentry: bool = False,
        sentry_cloud_generation: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Return Minimum Sufficient Evidence with two-slot queuing, settle window, and non-mutating observer path."""
        if self.stop_requested.is_set():
            if self.capture_status == "thread_error":
                return {"ok": False, "capture_status": "thread_error", "observation_state": "thread_error",
                        "error": self.last_capture_error}
            return {"ok": False, "capture_status": "stopped", "observation_state": "stopped", "error": "not_watching"}
        with self._lock:
            if context_note and not observer_read_only:
                self.record_context_note(context_note)
            if not self._running or self.stop_requested.is_set():
                if self.capture_status == "thread_error":
                    return {"ok": False, "capture_status": "thread_error", "observation_state": "thread_error",
                            "error": self.last_capture_error}
                return {"ok": False, "capture_status": "stopped", "observation_state": "stopped", "error": "not_watching"}

            now_ms = now_ms_override if now_ms_override is not None else (int(time.perf_counter() * 1000) - self._t0_ms)
            if not observer_read_only:
                self._prune_expired_transients(now_ms)

            # 1. Explicit stream / thread failure reporting (NEVER pretend stale frames are healthy!)
            if self._capture_fn is None and self._thread is not None and not self._thread.is_alive():
                if self.capture_status == "ok":
                    if observer_read_only:
                        last_fid = self.ring._frames[-1].frame_id if self.ring._frames else None
                        return {
                            "ok": False,
                            "capture_status": "thread_exited",
                            "observation_state": "thread_exited",
                            "stale_frame": True,
                            "last_valid_frame_id": last_fid,
                            "consecutive_capture_failures": self.consecutive_capture_failures,
                            "error": self.last_capture_error or "capture_thread_exited_unexpectedly",
                            "ram_mb": self.ring.approx_ram_mb(reclaim_expired=False),
                        }
                    self.capture_status = "thread_exited"
                    self.last_capture_error = self.last_capture_error or "capture_thread_exited_unexpectedly"

            if self.capture_status != "ok":
                last_fid = self.ring._frames[-1].frame_id if self.ring._frames else None
                return {
                    "ok": False,
                    "capture_status": self.capture_status,
                    "observation_state": self.capture_status,
                    "stale_frame": True,
                    "last_valid_frame_id": last_fid,
                    "consecutive_capture_failures": self.consecutive_capture_failures,
                    "error": self.last_capture_error or self.capture_status,
                    "ram_mb": self.ring.approx_ram_mb(reclaim_expired=not observer_read_only),
                }

            # 2. Explicit privacy guardrail reporting
            if self.privacy_blocked:
                return {
                    "ok": True,
                    "capture_status": "ok",
                    "observation_state": "privacy_blocked",
                    "privacy_blocked": True,
                    "privacy_epoch": self.privacy_epoch,
                    "session_id": self._session_id,
                    "image_omitted_reason": self.privacy_reason,
                    "ram_mb": self.ring.approx_ram_mb(reclaim_expired=not observer_read_only),
                }

            if not self.ring._frames:
                return {"ok": False, "capture_status": "no_frames", "observation_state": "no_frames", "error": "no_frames_captured"}

            latest_ring_frame = self.ring._frames[-1]

            # Strict non-mutating Observer snapshot path:
            # NEVER consumes pending events, NEVER mutates rolling_memory / delivered_cache / pin / images_sent quota!
            if observer_read_only:
                peek_ev = self.events_by_frame_id.get(latest_ring_frame.frame_id)
                obs_resp: Dict[str, Any] = {
                    "ok": True,
                    "runtime_role": "observer",
                    "capture_status": "ok",
                    "observation_state": "observer_snapshot",
                    "source_channel": "observer",
                    "session_id": latest_ring_frame.session_id or self._session_id,
                    "capture_mode": latest_ring_frame.capture_mode,
                    "capture_target_id": latest_ring_frame.capture_target_id,
                    "window_id": latest_ring_frame.window_id,
                    "source_hwnd": latest_ring_frame.source_hwnd,
                    "source_pid": latest_ring_frame.source_pid,
                    "source_process_create_time": latest_ring_frame.source_process_create_time,
                    "privacy_epoch": latest_ring_frame.privacy_epoch,
                    "context_epoch": latest_ring_frame.context_epoch,
                    "target_generation": self._target_generation,
                    "event_id": peek_ev.event_id if peek_ev else None,
                    "source_frame_id": latest_ring_frame.frame_id,
                    "timestamp_ms": latest_ring_frame.timestamp_ms,
                    "captured_at_ms": latest_ring_frame.captured_at_ms,
                    "evidence_identity": latest_ring_frame.identity(),
                    "window_title": latest_ring_frame.window_title,
                    "resolution": [latest_ring_frame.width, latest_ring_frame.height],
                    "temporal_mode": self.policy.temporal_mode,
                    "spatial_mode": self.policy.spatial_mode,
                    "transient_queue_len": len(self._transient_queue),
                    "ordinary_slot_pending": self._ordinary_slot is not None,
                    "rolling_memory": list(self.rolling_memory),
                    "recent_events": [
                        {
                            "event_id": e.event_id,
                            "frame_id": e.frame_id,
                            "t_ms": e.timestamp_ms,
                            "reason": e.reason,
                            "g_diff": e.global_diff,
                            "p_diff": e.max_patch_diff,
                            "pk_diff": e.peak_pixel_diff,
                            "dedup": e.dedup_status,
                        }
                        for e in list(self.events)[-5:]
                    ],
                    "ram_mb": self.ring.approx_ram_mb(reclaim_expired=False),
                }
                if include_image:
                    sp = self.policy.SPATIAL_PRESETS[self.policy.spatial_mode]
                    b64, nbytes, sz, _from_cache = latest_ring_frame.get_encoded_b64(
                        quality=sp["quality"], max_width=sp["max_width"], cache_result=False,
                    )
                    obs_resp["image_jpeg_b64"] = b64
                    obs_resp["image_bytes"] = nbytes
                    obs_resp["image_size"] = list(sz)
                return obs_resp

            # Explicit read-only latest-status path (e.g., after cloud budget exhausted: no image, never stuck!)
            if read_only_latest:
                return {
                    "ok": True,
                    "capture_status": "ok",
                    "observation_state": "read_only_latest",
                    "session_id": self._session_id,
                    "window_id": latest_ring_frame.window_id,
                    "privacy_epoch": self.privacy_epoch,
                    "event_id": None,
                    "source_frame_id": latest_ring_frame.frame_id,
                    "timestamp_ms": latest_ring_frame.timestamp_ms,
                    "window_title": latest_ring_frame.window_title,
                    "resolution": [latest_ring_frame.width, latest_ring_frame.height],
                    "temporal_mode": self.policy.temporal_mode,
                    "spatial_mode": self.policy.spatial_mode,
                    "transient_queue_len": len(self._transient_queue),
                    "ordinary_slot_pending": self._ordinary_slot is not None,
                    "ram_mb": self.ring.approx_ram_mb(),
                    "image_omitted_reason": "read_only_latest_mode; 0_image_tokens",
                }

            if desktop_sentry and self._sentry_delivery is not None:
                return {"ok": True, "observation_state": "sentry_delivery_pending", "event_id": None}

            # 3. Two-channel drain:
            #    Channel A: independent _transient_queue (A->B->A spikes) ALWAYS drained first, immune to ordinary spam!
            #    Channel B: single coalescing _ordinary_slot (waits settle_ms when enforce_settle=True).
            bound_event: Optional[EventRecord] = None
            target_frame: FrameRecord = latest_ring_frame
            observation_state = "captured_below_threshold"
            source_channel = "none"

            while self._transient_queue:
                cand = self._transient_queue[0]
                cand_frame = self.ring.get(cand.frame_id)
                error = self._queued_sentry_error(cand, cand_frame) if desktop_sentry else None
                if error:
                    self._record_sentry_drop(cand, error)
                    continue
                if cand_frame is not None and cand.event_id != self._last_delivered_event_id:
                    bound_event = cand
                    target_frame = cand_frame
                    observation_state = "event_ready"
                    source_channel = "transient"
                    break
                self._transient_queue.popleft()
                self._protect_queued_evidence()

            if bound_event is None and self._ordinary_slot is not None:
                cand = self._ordinary_slot
                cand_frame = self.ring.get(cand.frame_id)
                error = self._queued_sentry_error(cand, cand_frame) if desktop_sentry else None
                if error:
                    self._record_sentry_drop(cand, error)
                elif cand_frame is not None and cand.event_id != self._last_delivered_event_id:
                    is_immediate = (cand.reason == "session_start" or cand.dedup_status in ("unchanged", "revisit"))
                    settled_quiet = (now_ms - self._ordinary_last_change_ms) >= self.settle_ms
                    settled_max_wait = (now_ms - self._ordinary_first_change_ms) >= self.max_coalesce_wait_ms
                    settled = (not enforce_settle) or is_immediate or settled_quiet or settled_max_wait
                    if not settled:
                        return {
                            "ok": True,
                            "capture_status": "ok",
                            "observation_state": "settling_ordinary",
                            "session_id": self._session_id,
                            "event_id": None,
                            "source_frame_id": cand_frame.frame_id,
                            "timestamp_ms": cand_frame.timestamp_ms,
                            "window_title": cand_frame.window_title,
                            "settle_remaining_ms": max(0, self.settle_ms - (now_ms - self._ordinary_last_change_ms)),
                            "ram_mb": self.ring.approx_ram_mb(),
                            "image_omitted_reason": "ordinary_change_settling; 0_image_tokens",
                        }
                    bound_event = cand
                    target_frame = cand_frame
                    observation_state = "event_ready"
                    source_channel = "ordinary"

            dedup_status, revisit_fid = self._classify_dedup(target_frame.signature, target_frame.window_title)
            if observation_state != "captured_below_threshold":
                observation_state = dedup_status

            with self._control_lock:
                sentry_generation = (
                    self._open_consumer_unlocked("sentry") if "sentry" not in self._closed_consumers else 0
                )
            resp: Dict[str, Any] = {
                "ok": True,
                "capture_status": "ok",
                "consumer_generation": sentry_generation,
                "observation_state": observation_state,
                "source_channel": source_channel,
                "session_id": target_frame.session_id or self._session_id,
                "capture_mode": target_frame.capture_mode,
                "capture_target_id": target_frame.capture_target_id,
                "window_id": target_frame.window_id,
                "source_hwnd": target_frame.source_hwnd,
                "source_pid": target_frame.source_pid,
                "source_process_create_time": target_frame.source_process_create_time,
                "privacy_epoch": target_frame.privacy_epoch,
                "event_id": bound_event.event_id if bound_event else None,
                "source_frame_id": target_frame.frame_id,
                "timestamp_ms": target_frame.timestamp_ms,
                "captured_at_ms": target_frame.captured_at_ms,
                "evidence_identity": target_frame.identity(),
                "context_epoch": target_frame.context_epoch,
                "target_generation": target_frame.target_generation if desktop_sentry else self._target_generation,
                "window_title": target_frame.window_title,
                "resolution": [target_frame.width, target_frame.height],
                "temporal_mode": self.policy.temporal_mode,
                "spatial_mode": self.policy.spatial_mode,
                "sentry_interrupted": bool(bound_event and bound_event.sentry_interrupted),
                "transient_queue_len": len(self._transient_queue),
                "dedup_status": dedup_status,
                "revisit_of_frame_id": revisit_fid,
                "rolling_memory": list(self.rolling_memory) if target_frame.context_epoch == self._context_epoch else [],
                "recent_events": [
                    {
                        "event_id": e.event_id,
                        "frame_id": e.frame_id,
                        "t_ms": e.timestamp_ms,
                        "reason": e.reason,
                        "g_diff": e.global_diff,
                        "p_diff": e.max_patch_diff,
                        "pk_diff": e.peak_pixel_diff,
                        "dedup": e.dedup_status,
                    }
                    for e in list(self.events)[-5:]
                ],
                "ram_mb": self.ring.approx_ram_mb(),
            }

            # Below-threshold captures NEVER encode an image or consume images_sent quota!
            if observation_state == "captured_below_threshold":
                resp["image_omitted_reason"] = "captured_below_threshold; no_event_0_image_tokens"
                return resp

            if desktop_sentry:
                context, error = self.make_request_context(
                    "sentry", resp, sentry_cloud_generation=sentry_cloud_generation,
                )
                if context is None:
                    return {"ok": False, "error": error}
                resp["_sentry_context"] = context

            def _mark_consumed():
                if source_channel == "transient" and self._transient_queue:
                    self._transient_queue.popleft()
                elif source_channel == "ordinary":
                    self._ordinary_slot = None
                    self._ordinary_first_change_ms = -999999
                if bound_event:
                    self._last_delivered_event_id = bound_event.event_id
                self._protect_queued_evidence()

            if dedup_status == "unchanged":
                self.stats["dedup_unchanged_skips"] += 1
                resp["image_omitted_reason"] = f"identical_to_last_delivered({revisit_fid}); 0_image_tokens"
                _mark_consumed()
                return resp

            if dedup_status == "revisit":
                self.stats["dedup_revisit_pointers"] += 1
                resp["image_omitted_reason"] = f"returned_to_earlier_delivered_frame({revisit_fid}); 0_image_tokens"
                _mark_consumed()
                return resp

            if include_image:
                if self.policy.images_sent >= self.policy.max_images:
                    resp["image_omitted_reason"] = "session_image_budget_reached"
                    return resp
                delivery = None
                if desktop_sentry:
                    ok, error, rid = self.reserve_request(context, self.budget.estimate_for_request(has_vision=True))
                    if not ok or rid is None:
                        return {"ok": False, "error": error}
                    lease, _ = self.ring.acquire_pin([target_frame.frame_id], owner=context.owner, ttl_s=None)
                    delivery = _SentryDelivery(bound_event, context, rid, lease)
                    self._sentry_delivery = delivery
                try:
                    b64, nbytes, sz = self._encode_sentry_frame(target_frame)
                except BaseException:
                    if delivery is not None:
                        self.finish_sentry_delivery(delivery)
                    raise
                if delivery is not None:
                    # The event remains queued until the transport admits this reservation.
                    resp.update(_sentry_delivery=delivery, observation_state="local_evidence_ready",
                                image_jpeg_b64=b64, image_bytes=nbytes, image_size=list(sz))
                    return resp
                if pin_delivered:
                    self.ring.pin(target_frame.frame_id)
                self.delivered_cache.append((target_frame.frame_id, target_frame.signature, target_frame.window_title))
                _mark_consumed()
                self.policy.images_sent += 1
                self.stats["images_sent"] += 1
                resp["observation_state"] = "local_evidence_ready"
                resp["transient_queue_len"] = len(self._transient_queue)
                resp["image_jpeg_b64"] = b64
                resp["image_bytes"] = nbytes
                resp["image_size"] = list(sz)
            elif consume_without_image:
                _mark_consumed()

            return resp

    def _encode_sentry_frame(self, target_frame: FrameRecord):
        sp = self.policy.SPATIAL_PRESETS[self.policy.spatial_mode]
        if self.policy.spatial_mode == "roi" and self.policy.focus_roi:
            decoded = target_frame.decode_rgb()
            try:
                w, h = decoded.size
                x1, y1, x2, y2 = self.policy.focus_roi
                target_im = decoded.crop((int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)))
                b64, nbytes, sz = encode_jpeg_b64(target_im, quality=sp["quality"], max_width=sp["max_width"])
            finally:
                decoded.close()
            self.stats["outbound_encodes"] += 1
        else:
            b64, nbytes, sz, from_cache = target_frame.get_encoded_b64(
                quality=sp["quality"], max_width=sp["max_width"], subsampling=None
            )
            if from_cache:
                self.stats["outbound_encode_cache_hits"] += 1
            else:
                self.stats["outbound_encodes"] += 1
        return b64, nbytes, sz

    def _verify_frame_identity_unlocked(
        self,
        fr: FrameRecord,
        *,
        expected_frame_id: Optional[str] = None,
        expected_captured_at_ms: Optional[int] = None,
        expected_session_id: Optional[str] = None,
        expected_capture_mode: Optional[str] = None,
        expected_capture_target_id: Optional[str] = None,
        expected_window_id: Optional[str] = None,
        expected_source_hwnd: Optional[int] = None,
        expected_source_pid: Optional[int] = None,
        expected_process_create_time: Optional[int] = None,
        expected_window_title: Optional[str] = None,
        expected_privacy_epoch: Optional[int] = None,
        expected_identity: Optional[Dict[str, Any]] = None,
        require_active_window: bool = False,
        require_healthy_stream: bool = False,
    ) -> Tuple[bool, str]:
        """Strict unified evidence-identity verifier (session, frame, captured_at_ms, epoch, target, HWND/PID/ct, stream health, active window)."""
        ev_dict = expected_identity if isinstance(expected_identity, dict) else {}
        if expected_identity is not None and not isinstance(expected_identity, dict):
            return False, "invalid_identity_object"

        def _merge_str(explicit_val, key):
            ev_v = ev_dict.get(key)
            if explicit_val is not None and ev_v is not None and str(explicit_val) != str(ev_v):
                return False, f"conflicting_identity_field({key})"
            return True, (str(explicit_val) if explicit_val is not None else (str(ev_v) if ev_v is not None else None))

        def _merge_int(explicit_val, key):
            ev_v = ev_dict.get(key)
            ok_ex, ex_i = parse_strict_int(explicit_val)
            if not ok_ex:
                return False, f"invalid_identity_field({key})"
            ok_ev, ev_i = parse_strict_int(ev_v)
            if not ok_ev:
                return False, f"invalid_identity_field({key})"
            if ex_i is not None and ev_i is not None and ex_i != ev_i:
                return False, f"conflicting_identity_field({key})"
            return True, (ex_i if ex_i is not None else ev_i)

        for ok_f, val_f, attr in (
            (*_merge_str(expected_frame_id, "frame_id"), "frame_id"),
            (*_merge_str(expected_session_id, "session_id"), "session_id"),
            (*_merge_str(expected_capture_mode, "capture_mode"), "capture_mode"),
            (*_merge_str(expected_capture_target_id, "capture_target_id"), "capture_target_id"),
            (*_merge_str(expected_window_id, "window_id"), "window_id"),
            (*_merge_int(expected_captured_at_ms, "captured_at_ms"), "captured_at_ms"),
            (*_merge_int(expected_source_hwnd, "source_hwnd"), "source_hwnd"),
            (*_merge_int(expected_source_pid, "source_pid"), "source_pid"),
            (*_merge_int(expected_process_create_time, "source_process_create_time"), "source_process_create_time"),
            (*_merge_int(expected_privacy_epoch, "privacy_epoch"), "privacy_epoch"),
        ):
            if not ok_f:
                return False, str(val_f)
            if attr == "frame_id":
                expected_frame_id = val_f
            elif attr == "session_id":
                expected_session_id = val_f
            elif attr == "capture_mode":
                expected_capture_mode = val_f
            elif attr == "capture_target_id":
                expected_capture_target_id = val_f
            elif attr == "window_id":
                expected_window_id = val_f
            elif attr == "captured_at_ms":
                expected_captured_at_ms = val_f
            elif attr == "source_hwnd":
                expected_source_hwnd = val_f
            elif attr == "source_pid":
                expected_source_pid = val_f
            elif attr == "source_process_create_time":
                expected_process_create_time = val_f
            elif attr == "privacy_epoch":
                expected_privacy_epoch = val_f

        if not self._running or self.stop_requested.is_set():
            return False, "runtime_stopped"
        if (require_active_window or require_healthy_stream) and self.capture_status != "ok":
            return False, f"capture_stream_unhealthy({self.capture_status})"
        if fr.session_id != self._session_id:
            return False, f"session_mismatch(frame={fr.session_id}, current={self._session_id})"
        if fr.privacy_epoch != self.privacy_epoch:
            return False, f"privacy_epoch_mismatch(frame={fr.privacy_epoch}, current={self.privacy_epoch})"
        if expected_frame_id is not None and fr.frame_id != str(expected_frame_id):
            return False, f"frame_identity_mismatch(frame_id={fr.frame_id}, expected={expected_frame_id})"
        if expected_captured_at_ms is not None and int(fr.captured_at_ms) != expected_captured_at_ms:
            return False, f"frame_identity_mismatch(captured_at_ms={fr.captured_at_ms}, expected={expected_captured_at_ms})"
        if expected_session_id is not None and fr.session_id != expected_session_id:
            return False, f"frame_identity_mismatch(session={fr.session_id}, expected={expected_session_id})"
        if expected_privacy_epoch is not None and int(fr.privacy_epoch) != expected_privacy_epoch:
            return False, f"privacy_epoch_mismatch(frame={fr.privacy_epoch}, expected={expected_privacy_epoch})"
        if expected_capture_mode is not None and fr.capture_mode != expected_capture_mode:
            return False, f"frame_identity_mismatch(capture_mode={fr.capture_mode}, expected={expected_capture_mode})"
        if expected_capture_target_id is not None and fr.capture_target_id != expected_capture_target_id:
            return False, f"frame_identity_mismatch(capture_target_id={fr.capture_target_id}, expected={expected_capture_target_id})"
        if expected_window_id is not None and fr.window_id != expected_window_id:
            return False, f"frame_identity_mismatch(window_id={fr.window_id}, expected={expected_window_id})"
        if expected_source_hwnd is not None and fr.source_hwnd != expected_source_hwnd:
            return False, f"frame_identity_mismatch(source_hwnd={fr.source_hwnd}, expected={expected_source_hwnd})"
        if expected_source_pid is not None and fr.source_pid != expected_source_pid:
            return False, f"frame_identity_mismatch(source_pid={fr.source_pid}, expected={expected_source_pid})"
        if expected_process_create_time is not None and fr.source_process_create_time != expected_process_create_time:
            return False, f"frame_identity_mismatch(source_process_create_time={fr.source_process_create_time}, expected={expected_process_create_time})"
        if expected_window_title is not None and fr.window_title != expected_window_title:
            return False, "frame_identity_mismatch(window_title)"

        if require_active_window:
            # Desktop capture evidence MUST carry verifiable foreground window identity (reject desktop_capture:none!)
            if fr.capture_mode == "desktop_capture" or fr.capture_target_id == "desktop_capture":
                wid_s = str(fr.window_id or "").strip()
                if (
                    fr.source_hwnd is None
                    or fr.source_pid is None
                    or fr.source_process_create_time is None
                    or not wid_s
                    or wid_s in ("desktop_capture", "desktop_capture:none")
                    or wid_s.endswith(":none")
                ):
                    return False, "desktop_foreground_identity_unverifiable"
            cur = self.ring._frames[-1] if self.ring._frames else None
            if cur is None:
                return False, "no_active_frame"
            if (
                fr.capture_target_id != cur.capture_target_id
                or fr.window_id != cur.window_id
                or fr.source_hwnd != cur.source_hwnd
                or fr.source_pid != cur.source_pid
                or fr.source_process_create_time != cur.source_process_create_time
            ):
                return False, f"stale_window_changed(frame_win={fr.window_id}, active_win={cur.window_id})"
        return True, "ok"

    def pull_crop(
        self,
        source_frame_id: str,
        box: List[float],
        reason: str = "",
        expected_frame_id: Optional[str] = None,
        expected_captured_at_ms: Optional[int] = None,
        expected_session_id: Optional[str] = None,
        expected_window_id: Optional[str] = None,
        expected_window_title: Optional[str] = None,
        expected_privacy_epoch: Optional[int] = None,
        expected_capture_mode: Optional[str] = None,
        expected_capture_target_id: Optional[str] = None,
        expected_source_hwnd: Optional[int] = None,
        expected_source_pid: Optional[int] = None,
        expected_process_create_time: Optional[int] = None,
        expected_identity: Optional[Dict[str, Any]] = None,
        require_active_window: bool = False,
        require_healthy_stream: bool = False,
        request_context: Optional[RequestContext] = None,
    ) -> Dict[str, Any]:
        """Strictly frame-bound native-pixel crop (privacy-gated, full identity-checked, edge-clamped, opt-in disk save)."""
        with self._lock:
            if request_context is not None:
                with self._control_lock:
                    allowed, error = self._check_request_unlocked(request_context)
                if not allowed:
                    return {"ok": False, "error": error}
            if self.privacy_blocked:
                self.stats["pulls_rejected"] += 1
                return {"ok": False, "error": f"privacy_blocked({self.privacy_reason})"}
            fr = self.ring.get(source_frame_id)
            if fr is None:
                self.stats["pulls_rejected"] += 1
                return {"ok": False, "error": f"frame_expired_or_not_found({source_frame_id})"}
            ok_id, err_id = self._verify_frame_identity_unlocked(
                fr,
                expected_frame_id=expected_frame_id,
                expected_captured_at_ms=expected_captured_at_ms,
                expected_session_id=expected_session_id,
                expected_capture_mode=expected_capture_mode,
                expected_capture_target_id=expected_capture_target_id,
                expected_window_id=expected_window_id,
                expected_source_hwnd=expected_source_hwnd,
                expected_source_pid=expected_source_pid,
                expected_process_create_time=expected_process_create_time,
                expected_window_title=expected_window_title,
                expected_privacy_epoch=expected_privacy_epoch,
                expected_identity=expected_identity,
                require_active_window=require_active_window,
                require_healthy_stream=require_healthy_stream,
            )
            if not ok_id:
                self.stats["pulls_rejected"] += 1
                return {"ok": False, "error": err_id}
            ok, msg, clamped = self.policy.validate_pull_crop(source_frame_id, box)
            if not ok:
                self.stats["pulls_rejected"] += 1
                return {"ok": False, "error": msg}

            decoded = fr.decode_rgb()
            try:
                w, h = decoded.size
                min_w, min_h = min(32, w), min(32, h)
                px1 = max(0, min(w - min_w, int(round(clamped[0] * w))))
                py1 = max(0, min(h - min_h, int(round(clamped[1] * h))))
                px2 = max(px1 + min_w, min(w, int(round(clamped[2] * w))))
                py2 = max(py1 + min_h, min(h, int(round(clamped[3] * h))))
                cropped = decoded.crop((px1, py1, px2, py2))
                b64, nbytes, sz = encode_jpeg_b64(cropped, quality=92, max_width=None, subsampling=0)
            finally:
                decoded.close()

            self.stats["pulls_crop"] += 1
            saved_path = None
            if self.save_evidence_to_disk:
                self.evidence_dir.mkdir(parents=True, exist_ok=True)
                out_path = self.evidence_dir / f"crop_{fr.frame_index:05d}_{self.stats['pulls_crop']}.jpg"
                out_path.write_bytes(base64.b64decode(b64))
                saved_path = str(out_path)
            return {
                "ok": True,
                "session_id": fr.session_id,
                "capture_mode": fr.capture_mode,
                "capture_target_id": fr.capture_target_id,
                "window_id": fr.window_id,
                "source_hwnd": fr.source_hwnd,
                "source_pid": fr.source_pid,
                "source_process_create_time": fr.source_process_create_time,
                "privacy_epoch": fr.privacy_epoch,
                "source_frame_id": fr.frame_id,
                "timestamp_ms": fr.timestamp_ms,
                "captured_at_ms": fr.captured_at_ms,
                "evidence_identity": fr.identity(),
                "clamped_box": clamped,
                "pixel_box": [px1, py1, px2, py2],
                "reason": reason,
                "saved_path": saved_path,
                "image_bytes": nbytes,
                "image_size": list(sz),
                "image_jpeg_b64": b64,
            }

    def pull_g3(
        self,
        source_frame_id: str,
        reason: str = "",
        expected_frame_id: Optional[str] = None,
        expected_captured_at_ms: Optional[int] = None,
        expected_session_id: Optional[str] = None,
        expected_window_id: Optional[str] = None,
        expected_privacy_epoch: Optional[int] = None,
        expected_capture_mode: Optional[str] = None,
        expected_capture_target_id: Optional[str] = None,
        expected_source_hwnd: Optional[int] = None,
        expected_source_pid: Optional[int] = None,
        expected_process_create_time: Optional[int] = None,
        expected_identity: Optional[Dict[str, Any]] = None,
        require_active_window: bool = False,
        require_healthy_stream: bool = False,
        require_complete: bool = True,
        request_context: Optional[RequestContext] = None,
    ) -> Dict[str, Any]:
        """Strictly frame-bound 3-frame horizontal storyboard anchored at source_frame_id (no cross-epoch/partial stitching)."""
        with self._lock:
            if request_context is not None:
                with self._control_lock:
                    allowed, error = self._check_request_unlocked(request_context)
                if not allowed:
                    return {"ok": False, "error": error}
            if self.privacy_blocked:
                self.stats["pulls_rejected"] += 1
                return {"ok": False, "error": f"privacy_blocked({self.privacy_reason})"}
            anchor = self.ring.get(source_frame_id)
            if anchor is None:
                self.stats["pulls_rejected"] += 1
                return {"ok": False, "error": f"frame_expired_or_not_found({source_frame_id})"}
            ok_id, err_id = self._verify_frame_identity_unlocked(
                anchor,
                expected_frame_id=expected_frame_id,
                expected_captured_at_ms=expected_captured_at_ms,
                expected_session_id=expected_session_id,
                expected_capture_mode=expected_capture_mode,
                expected_capture_target_id=expected_capture_target_id,
                expected_window_id=expected_window_id,
                expected_source_hwnd=expected_source_hwnd,
                expected_source_pid=expected_source_pid,
                expected_process_create_time=expected_process_create_time,
                expected_privacy_epoch=expected_privacy_epoch,
                expected_identity=expected_identity,
                require_active_window=require_active_window,
                require_healthy_stream=require_healthy_stream,
            )
            if not ok_id:
                self.stats["pulls_rejected"] += 1
                return {"ok": False, "error": err_id}

            if anchor.sentry_generation != self._sentry_generation or "sentry" in self._closed_consumers:
                return {"ok": False, "error": "incomplete_g3_evidence(stale_sentry_generation)"}
            bound_ev = self.events_by_frame_id.get(source_frame_id)
            if bound_ev is not None:
                if (
                    bound_ev.frame_id != anchor.frame_id
                    or bound_ev.session_id != anchor.session_id
                    or bound_ev.privacy_epoch != anchor.privacy_epoch
                    or bound_ev.window_id != anchor.window_id
                ):
                    self.stats["pulls_rejected"] += 1
                    return {"ok": False, "error": f"incomplete_g3_evidence(event_mismatch={bound_ev.event_id})"}
            bound_ids = list(bound_ev.g3_frame_ids) if bound_ev is not None else None
            triplet, g3_reason = self.ring.get_g3_triplet(
                source_frame_id, bound_frame_ids=bound_ids, require_complete=require_complete
            )
            if not triplet:
                self.stats["pulls_rejected"] += 1
                rejects = self.stats.setdefault("g3_rejection_states", {})
                code = g3_reason.split("(", 1)[0]
                rejects[code] = rejects.get(code, 0) + 1
                return {"ok": False, "error": g3_reason}
            ok, msg = self.policy.validate_pull_g3(source_frame_id)
            if not ok:
                self.stats["pulls_rejected"] += 1
                return {"ok": False, "error": msg}

            pw = 480
            ph = max(1, int(round(triplet[-1].height * (pw / float(triplet[-1].width)))))
            canvas = Image.new("RGB", (pw * len(triplet), ph + 24), (18, 22, 28))
            draw = ImageDraw.Draw(canvas)
            frame_ids = []
            panel_identities = []
            for idx, fr in enumerate(triplet):
                decoded = fr.decode_rgb()
                try:
                    panel = decoded.resize((pw, ph), Image.Resampling.LANCZOS)
                    canvas.paste(panel, (idx * pw, 24))
                finally:
                    decoded.close()
                label = f"T{idx + 1} | {fr.frame_id.split(':')[-1]} | {fr.timestamp_ms / 1000:.1f}s"
                draw.text((idx * pw + 8, 5), label, fill=(235, 242, 248))
                frame_ids.append(fr.frame_id)
                panel_identities.append(fr.identity())

            b64, nbytes, sz = encode_jpeg_b64(canvas, quality=88, max_width=None)
            self.stats["pulls_g3"] += 1
            saved_path = None
            if self.save_evidence_to_disk:
                self.evidence_dir.mkdir(parents=True, exist_ok=True)
                out_path = self.evidence_dir / f"g3_{triplet[-1].frame_index:05d}.jpg"
                out_path.write_bytes(base64.b64decode(b64))
                saved_path = str(out_path)
            return {
                "ok": True,
                "event_id": bound_ev.event_id if bound_ev else None,
                "session_id": anchor.session_id,
                "capture_mode": anchor.capture_mode,
                "capture_target_id": anchor.capture_target_id,
                "window_id": anchor.window_id,
                "source_hwnd": anchor.source_hwnd,
                "source_pid": anchor.source_pid,
                "source_process_create_time": anchor.source_process_create_time,
                "privacy_epoch": anchor.privacy_epoch,
                "source_frame_id": source_frame_id,
                "captured_at_ms": anchor.captured_at_ms,
                "evidence_identity": anchor.identity(),
                "panel_count": len(frame_ids),
                "panel_frame_ids": frame_ids,
                "panel_identities": panel_identities,
                "t_start_ms": triplet[0].timestamp_ms,
                "t_end_ms": triplet[-1].timestamp_ms,
                "reason": reason,
                "saved_path": saved_path,
                "image_bytes": nbytes,
                "image_size": list(sz),
                "image_jpeg_b64": b64,
            }

    def _stop_error_unlocked(self) -> str:
        if self._stop_state == "STOP_TIMEOUT":
            return "stop_timeout"
        if self._stop_state == "STOP_FAILED":
            return self._stop_result["error"]
        if self._stop_state == "STOPPED":
            return "runtime_stopped"
        return "runtime_stopping"

    def _start_blocked_by_stop(self) -> Optional[str]:
        with self._control_lock:
            if self._stop_state in ("QUIESCING", "STOPPING", "STOP_TIMEOUT", "STOP_FAILED"):
                return self._stop_error_unlocked()
            return None

    def _begin_stop(self) -> Tuple[threading.Event, float]:
        with self._control_lock:
            if self._stop_state in ("STARTING", "RUNNING"):
                self._stop_started = time.perf_counter()
                self._stop_state = "QUIESCING"
                self.stop_requested.set()
                self._epoch_cancel_event.set()
                for request in (self._startup_request, self._active_request, self._pending_capture):
                    if request is not None and request.result is None:
                        request.result = {"ok": False, "error": "runtime_stopping"}
                        request.done.set()
                self._pending_capture = None
                self._capture_wake.set()
                self._stop_state = "STOPPING"
                launch = True
            else:
                launch = False
            done, started = self._stop_done, self._stop_started
        if launch:
            # The shutdown worker may wait on a commit, a transport, or the
            # capture worker. None can delay the stop signal or its deadline.
            threading.Thread(target=self._finish_stop, name="ava-stop", daemon=True).start()
        return done, started

    def _finish_stop(self) -> None:
        with self._lock:
            was_running = self._running
            self._running = False
            inflight = self._cancel_all_inflight_transports_unlocked()
            for consumer, generation in self._active_consumers.items():
                self.ring.revoke_owner_leases(f"{consumer}:gen_{generation}")
            self._active_consumers.clear()
            worker = self._thread
        self._cancel_transports(inflight)
        if worker is not None:
            worker.join()
        self._capture_idle.wait()
        # The caller's two-second deadline is independent of this final join.
        # The existing shutdown worker waits for a definitive holder result.
        released, mutex_release = self._release_target_lock(timeout_s=None)
        with self._lock:
            if released:
                self._thread = None
            if self._purge_on_stop:
                self._ordinary_slot = None
                self._transient_queue.clear()
                self.delivered_cache.clear()
                self.rolling_memory.clear()
                self.ring.purge_all()
            result = {
                "ok": released,
                "was_running": was_running,
                "session_id": self._session_id,
                "privacy_epoch": self.privacy_epoch,
                "capture_status": self.capture_status,
                "last_capture_error": self.last_capture_error,
                "ram_mb": self.ring.approx_ram_mb(),
                "budget": self.budget.snapshot(),
                "stats": dict(self.stats),
                "capture_metrics": {key: dict(value) for key, value in self._capture_metrics.items()},
                "evidence_cache": self.ring.cache_metrics(),
                "mutex_release_ms": self._mutex_release_ms,
                "mutex_release": mutex_release,
            }
            with self._control_lock:
                self._startup_request = None
                self._active_request = None
                self._stop_state = "STOPPED" if released else "STOP_FAILED"
                if released:
                    self._stopped_count += 1
                elif mutex_release is not None and mutex_release["mutex_released"] is True:
                    result["error"] = "mutex_handle_close_failed"
                    result["recovery"] = "restart_ava_desktop"
                else:
                    result["error"] = "mutex_release_failed"
                    result["recovery"] = "restart_ava_desktop"
                result.update(
                    stop_state=self._stop_state,
                    stop_elapsed_ms=(time.perf_counter() - self._stop_started) * 1000,
                    stopped_count=self._stopped_count,
                )
                self._stop_result = result
                self._stop_done.set()

    def stop_watch(self, caller_role: str = "owner") -> Dict[str, Any]:
        if caller_role != "owner":
            with self._control_lock:
                return {
                    "ok": False,
                    "error": "observer_cannot_stop_runtime",
                    "runtime_role": str(caller_role),
                    "still_running": not self.stop_requested.is_set() and self._stop_state == "RUNNING",
                }
        done, started = self._begin_stop()
        finished = done.wait(timeout=max(0.0, started + self.STOP_TIMEOUT_S - time.perf_counter()))
        with self._control_lock:
            if not finished and self._stop_state == "STOPPING" and self._stop_done is done:
                self._stop_state = "STOP_TIMEOUT"
            if self._stop_done is not done:
                # A concurrent start may replace the already-completed stop.
                return {"ok": True, "was_running": True, "stop_state": "STOPPED"}
            if self._stop_state in ("STOPPED", "STOP_FAILED"):
                return dict(self._stop_result) or {"ok": True, "was_running": False, "stop_state": "STOPPED"}
            return {
                "ok": False, "error": self._stop_error_unlocked(), "stop_state": self._stop_state,
                "stop_elapsed_ms": (time.perf_counter() - started) * 1000,
            }
