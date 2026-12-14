"""Windows target mutexes and the in-process target registry."""

import ctypes
from ctypes import wintypes as wt
import hashlib
import os
import threading
from typing import Any, Dict, Optional, Tuple


_PROCESS_TARGET_LOCK_GUARD = threading.Lock()
_PROCESS_ACTIVE_TARGETS: Dict[str, str] = {}
_K32_MUTEX_DLL = None
_K32_MUTEX_INIT_LOCK = threading.Lock()

_WAIT_OBJECT_0 = 0x00000000
_WAIT_ABANDONED = 0x00000080
_WAIT_TIMEOUT = 0x00000102
_WAIT_FAILED = 0xFFFFFFFF


def _get_k32_mutex():
    """Return a private kernel32 WinDLL with 64-bit-safe HANDLE signatures for Named Mutex ops."""
    global _K32_MUTEX_DLL
    if _K32_MUTEX_DLL is not None:
        return _K32_MUTEX_DLL
    with _K32_MUTEX_INIT_LOCK:
        if _K32_MUTEX_DLL is None:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateMutexW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.LPCWSTR]
            k32.CreateMutexW.restype = wt.HANDLE
            k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
            k32.WaitForSingleObject.restype = wt.DWORD
            k32.ReleaseMutex.argtypes = [wt.HANDLE]
            k32.ReleaseMutex.restype = wt.BOOL
            k32.CloseHandle.argtypes = [wt.HANDLE]
            k32.CloseHandle.restype = wt.BOOL
            _K32_MUTEX_DLL = k32
    return _K32_MUTEX_DLL


class Win32TargetMutexLock:
    """Atomic Windows Named Mutex per capture target (cross-process + in-process + crash-safe).

    Design invariants:
    - Keyed per capture_target_id (`Local\\AVA_TargetLock_<sha256[:32]>`) so different windows/monitors
      can run concurrently while two processes/runtimes targeting the SAME capture target are mutually excluded.
    - Acquired & released on a dedicated lightweight holder thread so `ReleaseMutex(h)` ALWAYS executes on the
      exact Win32 thread that owns the mutex even when `stop_watch()` is called from another thread.
    - If the owning process crashes (`TerminateProcess` / `os._exit`), Windows kernel automatically releases/abandons
      the mutex (`WAIT_ABANDONED` / fresh `WAIT_OBJECT_0`) with zero stale lock files and zero risk of deleting
      another live process's lock.
    - Release verifies `caller_owner_id == self.owner_id` so non-owners can never unlock another owner's target.
    """

    def __init__(
        self,
        target_key: str,
        mutex_name: str,
        owner_id: str,
        recovered_abandoned: bool,
        release_ev: threading.Event,
        holder_thread: threading.Thread,
        holder_state: Dict[str, Any],
    ):
        self.target_key = target_key
        self.mutex_name = mutex_name
        self.owner_id = owner_id
        self.owner_pid = os.getpid()
        self.recovered_abandoned = bool(recovered_abandoned)
        self._release_ev = release_ev
        self._thread = holder_thread
        self._holder_state = holder_state

    @staticmethod
    def build_mutex_name(target_key: str) -> str:
        norm = str(target_key or "").strip()
        if not norm:
            raise ValueError("empty_target_key")
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]
        return f"Local\\AVA_TargetLock_{digest}"

    @classmethod
    def acquire(cls, target_key: str, owner_id: str) -> Tuple[bool, str, Optional["Win32TargetMutexLock"]]:
        norm_key = str(target_key or "").strip()
        norm_owner = str(owner_id or "").strip()
        if not norm_key or not norm_owner:
            return False, "invalid_target_lock_args", None
        mutex_name = cls.build_mutex_name(norm_key)

        # 1. In-process atomic guard (prevents same-thread Win32 Mutex re-entrancy across two AVARuntimes!)
        with _PROCESS_TARGET_LOCK_GUARD:
            if norm_key in _PROCESS_ACTIVE_TARGETS:
                return False, f"target_already_locked_in_process({norm_key})", None
            _PROCESS_ACTIVE_TARGETS[norm_key] = norm_owner

        # 2. OS-level Windows Named Mutex on a dedicated owner thread
        ready_ev = threading.Event()
        release_ev = threading.Event()
        state: Dict[str, Any] = {"acquired": False, "recovered_abandoned": False, "error": ""}

        def _holder():
            h = None
            owned = False
            try:
                k32 = _get_k32_mutex()
                h = k32.CreateMutexW(None, False, mutex_name)
                if not h:
                    err = ctypes.get_last_error()
                    state["error"] = f"create_mutex_failed({err})"
                    ready_ev.set()
                    return
                wait_rc = k32.WaitForSingleObject(h, 0)
                if wait_rc in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
                    owned = True
                    state["acquired"] = True
                    state["recovered_abandoned"] = (wait_rc == _WAIT_ABANDONED)
                    ready_ev.set()
                    release_ev.wait()
                elif wait_rc == _WAIT_TIMEOUT:
                    state["error"] = "target_already_locked_by_another_process"
                    ready_ev.set()
                else:
                    err = ctypes.get_last_error()
                    state["error"] = f"mutex_wait_failed({wait_rc},err={err})"
                    ready_ev.set()
            except Exception as exc:
                state["error"] = f"mutex_exception({type(exc).__name__}:{exc})"
                ready_ev.set()
            finally:
                result: Dict[str, Any] = {
                    "holder_thread_id": threading.get_native_id(),
                    "mutex_released": None,
                    "handle_closed": None,
                    "release_mutex_error": None,
                    "close_handle_error": None,
                }
                if owned:
                    try:
                        result["mutex_released"] = bool(k32.ReleaseMutex(h))
                        if not result["mutex_released"]:
                            result["release_mutex_error"] = ctypes.get_last_error()
                    except Exception as exc:
                        result["mutex_released"] = False
                        result["release_mutex_exception"] = type(exc).__name__
                if h:
                    try:
                        result["handle_closed"] = bool(k32.CloseHandle(h))
                        if not result["handle_closed"]:
                            result["close_handle_error"] = ctypes.get_last_error()
                    except Exception as exc:
                        result["handle_closed"] = False
                        result["close_handle_exception"] = type(exc).__name__
                if result["mutex_released"] is not False and result["handle_closed"] is not False:
                    with _PROCESS_TARGET_LOCK_GUARD:
                        if _PROCESS_ACTIVE_TARGETS.get(norm_key) == norm_owner:
                            _PROCESS_ACTIVE_TARGETS.pop(norm_key, None)
                # Only the holder writes this, once. Readers require thread exit
                # before interpreting the result, even if the last Win32 call returned.
                state["release_result"] = result

        th = threading.Thread(target=_holder, name=f"ava-mutex-{mutex_name[-8:]}", daemon=True)
        th.start()
        if not ready_ev.wait(timeout=3.0) or not state["acquired"]:
            release_ev.set()
            th.join(timeout=1.5)
            reason = state["error"] or "mutex_acquire_timeout"
            return False, f"{reason}({norm_key})", None

        lock_obj = cls(
            target_key=norm_key,
            mutex_name=mutex_name,
            owner_id=norm_owner,
            recovered_abandoned=bool(state["recovered_abandoned"]),
            release_ev=release_ev,
            holder_thread=th,
            holder_state=state,
        )
        msg = "ok_recovered_abandoned" if lock_obj.recovered_abandoned else "ok"
        return True, msg, lock_obj

    def request_release(self, caller_owner_id: str) -> bool:
        if str(caller_owner_id or "") != self.owner_id:
            return False
        self._release_ev.set()
        return True

    def release_result(self) -> Optional[Dict[str, Any]]:
        """No final result exists until the owning thread has exited."""
        if self._thread.is_alive():
            return None
        result = self._holder_state.get("release_result")
        return dict(result) if result is not None else None

    def release(self, caller_owner_id: str, *, timeout_s: Optional[float] = 2.0) -> bool:
        """Compatibility result: True only for confirmed complete cleanup."""
        if not self.request_release(caller_owner_id):
            return False
        self._thread.join(timeout=timeout_s)
        result = self.release_result()
        return result is not None and result["mutex_released"] is True and result["handle_closed"] is True

    def info(self) -> Dict[str, Any]:
        result = self.release_result()
        return {
            "locked": result is None or result["mutex_released"] is not True,
            "target_key": self.target_key,
            "mutex_name": self.mutex_name,
            "owner_id": self.owner_id,
            "owner_pid": self.owner_pid,
            "recovered_abandoned": self.recovered_abandoned,
            "release_result": result,
        }
