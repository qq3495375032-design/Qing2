"""Desktop-only gates. The provider is never enabled by a timer or an event."""
import time
from collections import Counter, deque
from pathlib import Path

from ava_budget import SharedBudgetTracker
from ava_core import TransportCancelledError
from ava_desktop import AVADesktop
from telemetry import Audit, Log, Null, rid

# Additional ceilings only. A missing channel has no allowance.
LIMITS = {"sentry": 6, "ask": 8}


class Budget(SharedBudgetTracker):
    def __init__(self, clock=time.monotonic, limits=LIMITS, **kw):
        super().__init__(**kw)
        self.clock, self.limits = clock, dict(limits)
        self.starts = deque()
        self.misses, self.until = Counter(), Counter()

    def check(self, channel, pending=False):
        now = self.clock()
        while self.starts and self.starts[0][0] <= now - 60:
            self.starts.popleft()
        count = sum(c == channel for _, c in self.starts)
        if pending:
            count += sum(i['channel'] == channel and not i.get('admitted')
                         for i in self._active_reservations.values())
        if now < self.until[channel]:
            return 'cooldown'
        if count >= self.limits.get(channel, 0):
            return 'rolling_limit'

    def acquire_reservation(self, channel, estimated_tokens=0):
        with self._lock:
            error = self.check(channel, True)
            if error:
                return False, error, None
            return super().acquire_reservation(channel, estimated_tokens)

    def admit_reservation(self, reservation_id):
        with self._lock:
            info = self._active_reservations.get(reservation_id)
            if not info:
                return False, 'reservation_inactive'
            channel = info['channel']
            error = self.check(channel)
            if error:
                return False, error
            result = super().admit_reservation(reservation_id)
            if result[0]:
                self.starts.append((self.clock(), channel))
            return result

    def settle_reservation(self, reservation_id, actual_tokens=None, **kwargs):
        with self._lock:
            info = self._active_reservations.get(reservation_id)
            before = self.total_unreported_calls
            result = super().settle_reservation(reservation_id, actual_tokens, **kwargs)
            if info and result and kwargs.get('sent', True):
                c = info['channel']
                if self.total_unreported_calls > before:
                    self.misses[c] += 1
                    if self.misses[c] >= 2:
                        self.until[c] = self.clock() + min(60, 5 * 2 ** min(4, self.misses[c]-2))
                else:
                    self.misses[c] = 0
            return result


class Guard(Audit):
    budget_factory = Budget
    anonymous_sink = Null()
    ask_allowed = False
    history_safe = False
    invalidate = None

    def consent_scope(self):
        return (self._session_id, self._target_generation, self._sentry_cloud_generation,
                self.privacy_epoch, self._context_epoch)

    def reset_evidence(self):
        self._context_epoch += 1
        self._active_request_window = None
        self._ordinary_slot = None
        self._transient_queue.clear()
        self._sentry_first_sample = True
        self.events.clear()
        self.events_by_frame_id.clear()
        self.events_by_id.clear()
        self.rolling_memory.clear()
        self.delivered_cache.clear()
        self.ring.purge_all()
        self._committed_requests.clear()
        if self.invalidate:
            self.invalidate()

    def revoke(self):
        with self._lock:
            self.ask_allowed = False
            self.reset_evidence()
            handles = self._cancel_all_inflight_transports_unlocked()
        self._cancel_transports(handles)

    def _enter_privacy_block(self, *a, **kw):
        self.reset_evidence()
        return super()._enter_privacy_block(*a, **kw)

    def _observe_capture_context(self, title, source):
        before = self._active_request_window
        super()._observe_capture_context(title, source)
        after = self._active_request_window
        if before and before != after:
            self.reset_evidence()
            self._active_request_window = (*after[:5], self._context_epoch, title)

    def make_request_context(self, *a, **kw):
        ctx, reason = super().make_request_context(*a, **kw)
        if ctx and self.journal:
            self.journal.record('queue', request=rid(ctx), channel=ctx.consumer_id)
        return ctx, reason

    def _check_send_unlocked(self, ctx, evidence):
        if not ctx:
            return False, 'missing_context'
        if self.offline or (ctx.consumer_id == 'ask' and not self.ask_allowed):
            return False, 'offline' if self.offline else 'revoked'
        if not self.history_safe and (ctx.consumer_id!='ask' or len(evidence)!=1 or
                self.ring.latest_for_ask(ctx.window_scope) is not self.ring.get(evidence[0]['frame_id'])):
            return False, 'page_unknown'
        if ctx.consumer_id=='sentry' and self.policy.images_sent>=self.policy.max_images:
            return False, 'image_limit'
        if not evidence or any(
            self.ring.get(e['frame_id']) is None or
            self.ring.get(e['frame_id']).window_scope != ctx.window_scope for e in evidence
        ):
            return False, 'missing_evidence'
        return super()._check_send_unlocked(ctx, evidence)

    def accept_transport_request(self, *a, **kw):
        ctx = kw.get('request_context')
        result = ((False, 'offline', None, None) if self.offline or not ctx or not kw.get('reservation_id')
                  else super().accept_transport_request(*a, **kw))
        if self.journal:
            self.journal.record('admit' if result[0] else 'blocked', request=rid(ctx),
                                reason=result[1].split('(')[0])
        return result

    def execute_transport_request(self, tx_id):
        with self._lock:
            entry = self._inflight_transports.get(tx_id)
        try:
            return super().execute_transport_request(tx_id)
        except Exception as exc:
            sent = not isinstance(exc, TransportCancelledError) or exc.sent
            if self.journal and entry:
                self.journal.record('discarded' if sent else 'blocked', request=rid(entry.context),
                                    reason='transport' if sent else 'late_gate')
            raise

    def reserve_request(self, ctx, estimated_tokens):
        result = super().reserve_request(ctx, estimated_tokens)
        if not result[0] and self.journal:
            self.journal.record('blocked',request=rid(ctx),reason=result[1].split('(')[0])
        return result

    def pull_g3(self,*a,**kw):
        # Multi-frame supplements must use the same packet gate, never a second call.
        return dict(ok=False,error='use_history_packet')

    def set_sentry_cloud(self, enabled, **kw):
        if (self.offline or not self.history_safe) and enabled:
            return dict(ok=False, error='offline')
        result = super().set_sentry_cloud(enabled, **kw)
        if not enabled and result['ok']:
            with self._lock:
                self.reset_evidence()
        return result


class Desktop(AVADesktop):
    def __init__(self, runtime, folder=None):
        super().__init__(runtime=runtime, save_text_log=False)
        self.folder = folder or Path(__file__).resolve().parent.parent / 'runs'
        self.log = None
        runtime.invalidate = self.clear
        # The scoped index owns evidence. Do not keep a second chat/timeline cache.
        self.ask._sync_timeline_once = lambda: None
        self.ask._start_poller = lambda: None

    def clear(self):
        with self.ask._lock:
            self.ask._clear_context_state()
            self.ask.timeline.clear()

    def start(self, **target):
        if self.runtime._capture_fn is None and (not target.get('hwnd') or
                target.get('full_screen') or target.get('allow_screen_fallback')):
            return dict(ok=False, error='locked_window_required')
        if self.runtime._running:
            return dict(ok=False, error='already_running')
        self.runtime._observe_new_session()
        result = super().start(**target)
        if result['ok']:
            try:
                self.log = self.runtime.journal = Log(self.runtime, 'offline' if self.runtime.offline
                    else 'unlisted', self.folder/self.runtime._session_id)
            except Exception:
                super().stop()
                raise
        return result

    def stop(self):
        if self.runtime._running:
            self.runtime.revoke()
        result = super().stop()
        if self.log:
            if self.runtime.budget.snapshot()['active_reservations']:
                self.log.count['workers_unfinished'] = 1
            self.log.close()
        return result


    def read_sentry(self):
        rt = self.runtime
        rt.tls.poll = None
        try:
            return super().read_sentry()
        finally:
            if rt.tls.poll and self.log:
                self.log.record('poll',**rt.tls.poll)

    def confirm_cloud(self, requested, confirm):
        """Snapshot the user's choice before Tk enters its nested modal loop."""
        rt = self.runtime
        with rt._control_lock:
            scope = rt.consent_scope()
        if requested and (rt.offline or not self.ask.api_key or not confirm()):
            return False
        with rt._lock:
            if requested and (rt.privacy_blocked or rt.capture_status != 'ok'):
                return False
            return rt.set_sentry_cloud(requested, expected=scope)['ok']
