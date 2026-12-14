"""Single-process owner for the desktop Ask and Sentry consumers."""

from pathlib import Path
from threading import RLock

from ava_ask_core import AVAAskSession
from ava_core import AVARuntime
from ava_desktop_watch import process_sentry_event


class AVADesktop:
    def __init__(self, *, runtime=None, **ask_options):
        self.runtime = runtime if runtime is not None else AVARuntime()
        self.ask = AVAAskSession(runtime=self.runtime, owns_runtime=False, on_demand_refresh=True, **ask_options)
        self._lifecycle_lock = RLock()
        self._sentry_counters = {}

    def start(self, **target):
        with self._lifecycle_lock:
            if self.runtime._running and not self.runtime.stop_requested.is_set():
                stopped = self.stop()
                if not stopped["ok"]:
                    return stopped
            result = self.runtime.start_watch(sentry_enabled=False, purge_on_stop=True, **target)
            if result["ok"]:
                self._sentry_counters = dict(calls=0, attempts=0, cloud_errors=0, tot_tok=0)
                attached = self.ask.start()
                if not attached["ok"]:
                    self.stop()
                    return attached
            return result

    @property
    def _sentry_cloud(self):
        return self.runtime.sentry_cloud_status()[0]

    def set_sentry(self, enabled, *, cloud=None):
        with self._lifecycle_lock:
            if cloud and not self.ask.api_key:
                return {"ok": False, "error": "sentry_api_key_missing"}
            result = self.runtime.set_sentry_enabled(enabled)
            if result["ok"] and cloud is not None:
                self.set_sentry_cloud(cloud)
            return result

    def set_sentry_cloud(self, enabled):
        if enabled and not self.ask.api_key:
            return {"ok": False, "error": "sentry_api_key_missing"}
        return self.runtime.set_sentry_cloud(enabled)

    def stop(self):
        # Stop the capture worker before waiting for the Ask poller or a bind.
        self.ask._poll_stop.set()
        result = self.runtime.stop_watch()
        if result["ok"]:
            with self._lifecycle_lock:
                if not self.runtime._running and self.runtime._stop_state == "STOPPED":
                    self.ask.stop()
        return result

    def read_sentry(self):
        rt = self.runtime
        with self._lifecycle_lock, rt._lock:
            if not rt._sentry_enabled or rt.stop_requested.is_set():
                return {"ok": False, "error": "sentry_disabled"}
            budget = rt.budget.snapshot()
            cloud, _, generation = rt.sentry_cloud_status()
            channel = budget["channels"].get("sentry", {})
            quota = budget["quotas"]["sentry"]
            estimate = rt.budget.estimate_for_request(has_vision=True)
            can_send = cloud and (
                budget["total_calls"] + budget["total_reserved_calls"] < budget["total_max_calls"]
                and channel.get("calls", 0) + channel.get("reserved_calls", 0) < quota["max_calls"]
                and budget["total_tokens"] + budget["total_reserved_tokens"] + estimate <= budget["total_max_tokens"]
                and channel.get("tokens", 0) + channel.get("reserved_tokens", 0) + estimate <= quota["max_tokens"]
                and rt.policy.images_sent < rt.policy.max_images
            )
            state = rt.get_state(include_image=can_send, consume_without_image=not can_send,
                                 pin_delivered=False, enforce_settle=True, desktop_sentry=True,
                                 sentry_cloud_generation=generation if can_send else None)
            if not state.get("ok") or not state.get("event_id"):
                return state
            ctx = state.pop("_sentry_context")
            delivery = state.pop("_sentry_delivery", None)
            counters = self._sentry_counters
            start_ms = rt._t0_ms
        event = {
            "ok": True, "event_id": state["event_id"],
            "timestamp_ms": state["timestamp_ms"], "window_title": state["window_title"],
            "dedup_status": state["dedup_status"],
            "display_scope": (ctx.session_id, ctx.target_generation, ctx.privacy_epoch,
                              ctx.consumer_generation, ctx.window_scope),
            "cloud_status": "not_requested" if not cloud or can_send else "budget_rejected",
        }
        if delivery is not None:
            try:
                directory = rt.journal.folder if getattr(rt, "journal", None) else Path(__file__).resolve().parent / "sessions" / ctx.session_id
                directory.mkdir(parents=True, exist_ok=True)
                rec = process_sentry_event(
                    rt, state, sess_dir=directory, log_path=getattr(rt, "anonymous_sink", directory / "watch_log.jsonl"), t0_mono_ms=start_ms,
                    cloud=True, save_images=False, mode=state["temporal_mode"], task="",
                    base_url=self.ask.base_url, api_key=self.ask.api_key, model=self.ask.model,
                    max_calls=quota["max_calls"], counters=counters, verbose=False,
                    admitted_context=ctx, admitted_reservation_id=delivery.reservation_id,
                )
                if not delivery.accepted:
                    return {"ok": False, "error": rec["cloud_status"]}
                event.update(cloud_status=rec["cloud_status"])
                enabled, _, active_generation = rt.sentry_cloud_status()
                if enabled and ctx.sentry_cloud_generation == active_generation and rec.get("ai_reply"):
                    event.update(ai_reply=rec["ai_reply"], sentry_cloud_generation=ctx.sentry_cloud_generation)
            finally:
                rt.finish_sentry_delivery(delivery)
        return event

    def display_allowed(self, channel, result):
        rt = self.runtime
        with rt._lock:
            if channel == "sentry" and result.get("ai_reply"):
                enabled, _, generation = rt.sentry_cloud_status()
                if not enabled or result.get("sentry_cloud_generation") != generation:
                    return False
            return (rt._running and not rt.stop_requested.is_set() and not rt.privacy_blocked
                    and rt.capture_status == "ok" and rt._active_consumers.get(channel) is not None
                    and result.get("display_scope") == (
                        rt._session_id, rt._target_generation, rt.privacy_epoch,
                        rt._active_consumers[channel], rt._active_request_window,
                    ))
