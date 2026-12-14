"""Strict integer parsing and shared request budget accounting."""

import re
import threading
from typing import Any, Dict, Optional, Tuple
import uuid


def parse_strict_int(val: Any) -> Tuple[bool, Optional[int]]:
    """Lossless integer parser for identity fields: rejects bool, float, decimal/scientific strings, etc."""
    if val is None:
        return True, None
    if isinstance(val, bool) or isinstance(val, float):
        return False, None
    if isinstance(val, int):
        return True, val
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"[+-]?\d+", s, flags=re.ASCII):
            try:
                return True, int(s)
            except ValueError:
                return False, None
        return False, None
    return False, None


class SharedBudgetTracker:
    """Thread-safe shared total budget with atomic call+token reservation, settlement, and per-channel sub-quotas.

    Invariants:
    - Dispatch reserves a call slot and estimated tokens atomically against the global and channel limits.
      Actual provider usage can exceed the estimate, which blocks additional reservations when it exhausts the budget.
    - Aborted-before-send requests call release_reservation(res_id) -> 0 ghost call, 0 leaked reserved tokens.
    - Sent requests (succeeded, errored, or discarded in-flight by privacy) call settle_reservation(res_id, actual_tokens=...)
      replacing the reservation with reported usage, or retaining the estimate when the provider reports no usage.
    """

    def __init__(
        self,
        total_max_calls: int = 200,
        total_max_tokens: int = 400_000,
        channel_quotas: Optional[Dict[str, Dict[str, int]]] = None,
        default_text_estimate: int = 250,
        default_vision_estimate: int = 800,
    ):
        self._lock = threading.RLock()
        self.total_max_calls = int(total_max_calls)
        self.total_max_tokens = int(total_max_tokens)
        self.default_text_estimate = max(0, int(default_text_estimate))
        self.default_vision_estimate = max(0, int(default_vision_estimate))
        self.channel_quotas: Dict[str, Dict[str, int]] = channel_quotas or {
            "ask": {"max_calls": 100, "max_tokens": 200_000},
            "sentry": {"max_calls": 100, "max_tokens": 200_000},
            "mcp": {"max_calls": 100, "max_tokens": 200_000},
        }
        self.total_calls = 0
        self.total_reserved_calls = 0
        self.total_tokens = 0
        self.total_reserved_tokens = 0
        self.total_discarded_privacy = 0
        self.total_unreported_calls = 0
        self.total_estimated_tokens = 0
        self.channels: Dict[str, Dict[str, int]] = {}
        self._active_reservations: Dict[str, Dict[str, Any]] = {}

    def _ensure(self, ch: str) -> Dict[str, int]:
        if ch not in self.channels:
            self.channels[ch] = {
                "calls": 0,
                "reserved_calls": 0,
                "succeeded": 0,
                "tokens": 0,
                "reserved_tokens": 0,
                "discarded_privacy": 0,
                "unreported_calls": 0,
                "estimated_tokens": 0,
            }
        return self.channels[ch]

    def estimate_for_request(self, has_vision: bool = True) -> int:
        with self._lock:
            return self.default_vision_estimate if has_vision else self.default_text_estimate

    def configure(
        self,
        total_max_calls: Optional[int] = None,
        total_max_tokens: Optional[int] = None,
        channel_quotas: Optional[Dict[str, Dict[str, int]]] = None,
        default_text_estimate: Optional[int] = None,
        default_vision_estimate: Optional[int] = None,
    ) -> None:
        with self._lock:
            if total_max_calls is not None:
                self.total_max_calls = int(total_max_calls)
            if total_max_tokens is not None:
                self.total_max_tokens = int(total_max_tokens)
            if default_text_estimate is not None:
                self.default_text_estimate = max(0, int(default_text_estimate))
            if default_vision_estimate is not None:
                self.default_vision_estimate = max(0, int(default_vision_estimate))
            if channel_quotas:
                for k, v in channel_quotas.items():
                    cur = dict(self.channel_quotas.get(k) or {"max_calls": self.total_max_calls, "max_tokens": self.total_max_tokens})
                    cur.update(dict(v))
                    self.channel_quotas[k] = cur

    def acquire_reservation(self, channel: str, estimated_tokens: int = 0) -> Tuple[bool, str, Optional[str]]:
        """Atomically reserve 1 call slot + estimated_tokens across both channel sub-quota and global total budget."""
        ok_est, est_parsed = parse_strict_int(0 if estimated_tokens is None else estimated_tokens)
        if not ok_est or est_parsed is None or est_parsed < 0:
            return False, "invalid_token_estimate", None
        est = est_parsed
        with self._lock:
            ch = self._ensure(channel)
            cq = self.channel_quotas.get(channel) or {"max_calls": self.total_max_calls, "max_tokens": self.total_max_tokens}
            ch_max_calls = int(cq.get("max_calls", self.total_max_calls))
            ch_max_tokens = int(cq.get("max_tokens", self.total_max_tokens))

            eff_total_calls = self.total_calls + self.total_reserved_calls
            eff_total_tokens = self.total_tokens + self.total_reserved_tokens
            eff_ch_calls = ch["calls"] + ch["reserved_calls"]
            eff_ch_tokens = ch["tokens"] + ch["reserved_tokens"]

            if eff_total_calls + 1 > self.total_max_calls:
                return False, f"total_call_budget_exhausted({eff_total_calls}/{self.total_max_calls})", None
            if (est > 0 and eff_total_tokens + est > self.total_max_tokens) or (est == 0 and eff_total_tokens >= self.total_max_tokens):
                return False, f"total_token_budget_exhausted({eff_total_tokens}+{est}/{self.total_max_tokens})", None
            if eff_ch_calls + 1 > ch_max_calls:
                return False, f"{channel}_call_budget_exhausted({eff_ch_calls}/{ch_max_calls})", None
            if (est > 0 and eff_ch_tokens + est > ch_max_tokens) or (est == 0 and eff_ch_tokens >= ch_max_tokens):
                return False, f"{channel}_token_budget_exhausted({eff_ch_tokens}+{est}/{ch_max_tokens})", None

            res_id = f"br:{channel}:{uuid.uuid4().hex[:10]}"
            self.total_reserved_calls += 1
            self.total_reserved_tokens += est
            ch["reserved_calls"] += 1
            ch["reserved_tokens"] += est
            self._active_reservations[res_id] = {"channel": channel, "estimated_tokens": est}
            return True, "ok", res_id

    def admit_reservation(self, reservation_id: str) -> Tuple[bool, str]:
        """Recheck quotas at execution after any concurrent provider settlement."""
        with self._lock:
            info = self._active_reservations.get(reservation_id)
            if info is None or info.get("admitted"):
                return False, "reservation_inactive"
            channel = info["channel"]
            ch = self._ensure(channel)
            quota = self.channel_quotas.get(channel, {})
            calls = quota.get("max_calls", self.total_max_calls)
            tokens = quota.get("max_tokens", self.total_max_tokens)
            if self.total_calls + self.total_reserved_calls > self.total_max_calls:
                return False, "total_call_budget_exhausted"
            if self.total_tokens >= self.total_max_tokens or self.total_tokens + self.total_reserved_tokens > self.total_max_tokens:
                return False, "total_token_budget_exhausted"
            if ch["calls"] + ch["reserved_calls"] > calls:
                return False, f"{channel}_call_budget_exhausted"
            if ch["tokens"] >= tokens or ch["tokens"] + ch["reserved_tokens"] > tokens:
                return False, f"{channel}_token_budget_exhausted"
            info["admitted"] = True
            return True, "ok"

    def release_reservation(self, reservation_id: Optional[str]) -> bool:
        """Release an unused reservation when a request is aborted BEFORE reaching transport (0 cloud call)."""
        if not reservation_id:
            return False
        with self._lock:
            info = self._active_reservations.pop(reservation_id, None)
            if info is None:
                return False
            ch = self._ensure(info["channel"])
            est = info["estimated_tokens"]
            self.total_reserved_calls = max(0, self.total_reserved_calls - 1)
            self.total_reserved_tokens = max(0, self.total_reserved_tokens - est)
            ch["reserved_calls"] = max(0, ch["reserved_calls"] - 1)
            ch["reserved_tokens"] = max(0, ch["reserved_tokens"] - est)
            return True

    def settle_reservation(
        self,
        reservation_id: Optional[str],
        actual_tokens: Optional[int] = None,
        *,
        sent: bool = True,
        succeeded: bool = True,
        discarded_by_privacy: bool = False,
    ) -> bool:
        """Account for reported usage or retain the estimate when a sent call has no usage report."""
        if not reservation_id:
            return False
        with self._lock:
            info = self._active_reservations.pop(reservation_id, None)
            if info is None:
                return False
            channel = info["channel"]
            est = info["estimated_tokens"]
            ch = self._ensure(channel)
            self.total_reserved_calls = max(0, self.total_reserved_calls - 1)
            self.total_reserved_tokens = max(0, self.total_reserved_tokens - est)
            ch["reserved_calls"] = max(0, ch["reserved_calls"] - 1)
            ch["reserved_tokens"] = max(0, ch["reserved_tokens"] - est)
            if not sent:
                return True
            ok_usage, reported = parse_strict_int(actual_tokens)
            if not ok_usage or reported is None or reported < 0:
                self.total_unreported_calls += 1
                self.total_estimated_tokens += est
                ch["unreported_calls"] += 1
                ch["estimated_tokens"] += est
                t = est
            else:
                t = reported
            self.total_calls += 1
            ch["calls"] += 1
            self.total_tokens += t
            ch["tokens"] += t
            if succeeded:
                ch["succeeded"] += 1
            if discarded_by_privacy:
                self.total_discarded_privacy += 1
                ch["discarded_privacy"] += 1
            return True

    def reserve_call(self, channel: str, estimated_tokens: int = 0) -> Tuple[bool, str]:
        """Backward-compatible immediate call reservation (checks both completed & in-flight reservations)."""
        ok, msg, res_id = self.acquire_reservation(channel, estimated_tokens=estimated_tokens)
        if not ok or res_id is None:
            return False, msg
        # Legacy callers immediately consume the call slot without calling settle_reservation()
        self.settle_reservation(res_id, actual_tokens=0, sent=True, succeeded=False)
        return True, "ok"

    def record_usage(
        self,
        channel: str,
        tokens: int,
        succeeded: bool = True,
        discarded_by_privacy: bool = False,
    ) -> None:
        with self._lock:
            ch = self._ensure(channel)
            t = max(0, int(tokens or 0))
            self.total_tokens += t
            ch["tokens"] += t
            if succeeded:
                ch["succeeded"] += 1
            if discarded_by_privacy:
                self.total_discarded_privacy += 1
                ch["discarded_privacy"] += 1

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "total_calls": self.total_calls,
                "total_reserved_calls": self.total_reserved_calls,
                "total_max_calls": self.total_max_calls,
                "total_tokens": self.total_tokens,
                "total_reported_tokens": self.total_tokens - self.total_estimated_tokens,
                "total_reserved_tokens": self.total_reserved_tokens,
                "total_max_tokens": self.total_max_tokens,
                "token_budget_mode": "estimated_admission",
                "total_token_overrun": max(0, self.total_tokens - self.total_max_tokens),
                "total_unreported_calls": self.total_unreported_calls,
                "total_estimated_tokens": self.total_estimated_tokens,
                "active_reservations": len(self._active_reservations),
                "total_discarded_privacy": self.total_discarded_privacy,
                "channels": {k: dict(v) for k, v in self.channels.items()},
                "quotas": {k: dict(v) for k, v in self.channel_quotas.items()},
            }
