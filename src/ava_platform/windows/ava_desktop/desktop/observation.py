"""A bounded metadata ledger. Pixel ownership stays with the runtime Ring."""
from collections import deque
from dataclasses import dataclass, field
import re
from ava_ring_buffer import triple_lock_diff, encode_jpeg_bytes
from guard import Guard


@dataclass(frozen=True)
class Ref:
    key: str
    ms: int
    seq: int
    scope: tuple

    @classmethod
    def read(cls, f):
        return cls(f.frame_id, f.timestamp_ms, f.frame_index,
                   (f.session_id, f.target_generation, f.privacy_epoch,
                    f.sentry_generation, f.context_epoch, *f.window_scope[:5]))


@dataclass
class Event:
    number: int
    start: int
    last: int
    refs: list
    related: tuple
    state: str = 'CHANGING'
    end: int | None = None
    reason: str = ''
    confirmed: bool = False
    gaps: set = field(default_factory=set)

    def close(self, t, why):
        self.end, self.reason = t, why
        self.confirmed = why == 'STABLE' and not self.gaps
        self.state = 'VISUALLY_STABLE' if self.confirmed else 'UNCONFIRMED'
        if not self.confirmed:
            self.gaps.add(why)


@dataclass
class EvidenceWindow:
    requested: tuple
    actual: tuple | None
    refs: tuple
    expired: tuple
    events: tuple
    reasons: set
    confirmed: bool
    visibility: str = 'UNKNOWN'

    @property
    def observation_integrity(self):
        if not self.refs:
            return 'UNKNOWN'
        return 'PARTIAL' if self.reasons else 'COMPLETE'


class Index:
    def __init__(self):
        self.events = deque(maxlen=32)
        self.current = None
        self.last_seen = -1
        self.version = 0
        self.serial = 0
        self.loss = set()

    @property
    def active(self):
        if self.events and self.events[-1].end is None:
            return self.events[-1]

    def interrupt(self, why, t):
        if self.active:
            self.active.close(t, why)
        self.loss.add(why)
        self.version += 1
        self.current = None

    def observe(self, ref, t, changed, rt):
        if self.last_seen >= 0 and (t < self.last_seen or t-self.last_seen > 1250):
            self.interrupt('INTERRUPTED', t)
        self.last_seen = t
        ev = self.active
        if ev and t-ev.start >= rt.max_coalesce_wait_ms:
            ev.close(t,'TIMEOUT')
            ev = None
        if changed and self.current:
            self.version += 1
            if not ev:
                self.serial += 1
                related = (self.events[-1].number,) if self.events and t-self.events[-1].last <= 5000 else ()
                ev = Event(self.serial,t,t,[self.current],related)
                self.events.append(ev)
            ev.state = 'CHANGING'
            ev.refs.append(ref)
            if len(ev.refs)>12:
                ev.refs.pop(2)
                ev.gaps.add('TRUNCATED')
        elif ev:
            ev.state = 'CANDIDATE'
            if t-ev.refs[-1].ms >= rt.settle_ms:
                ev.close(t,'STABLE')
        if ev:
            ev.last = t
        self.current = ref


class Observer(Guard):
    def __init__(self, *a, **kw):
        self.index = Index()
        self.memory = False
        self.packet_times = deque()
        self.capture_epoch = 0
        super().__init__(*a, **kw)

    def reset_evidence(self):
        self.capture_epoch += 1
        self.index = Index()
        self.events_by_id.clear()
        super().reset_evidence()

    def _resolve_watch_target(self,*a,**kw):
        result = super()._resolve_watch_target(*a,**kw)
        if self._capture_fn is None and (isinstance(result,dict) or result[:4] != getattr(self,'expected_target',None)):
            return {'ok':False,'error':'window_changed'}
        return result

    def set_sentry_enabled(self,enabled,*a,**kw):
        result = super().set_sentry_enabled(enabled,*a,**kw)
        if result['ok'] and not enabled:
            self.revoke()
        return result

    def _capture_once(self, *a, **kw):
        self.tls.capture_epoch = self.capture_epoch
        return super()._capture_once(*a, **kw)

    def _capture_current(self, task, scheduled):
        return self.tls.capture_epoch == self.capture_epoch and super()._capture_current(task,scheduled)

    def _accept_capture_status(self,*a,**kw):
        ok = super()._accept_capture_status(*a,**kw)
        if not ok and not self.privacy_blocked:
            self.reset_evidence()
            self.index.interrupt('INTERRUPTED', self.now())
        return ok

    def _prepare_frame(self, im,title,source,synthetic_t_ms,capture_reason,**kw):
        prev = self.index.current
        t = self.now() if synthetic_t_ms is None else synthetic_t_ms
        if prev is None or t-prev.ms >= self.settle_ms or not self.history_safe:
            kw['force_retain'] = True
        proposal = super()._prepare_frame(im,title,source,synthetic_t_ms,capture_reason,**kw)
        if proposal is None and prev and self.valid(prev):
            self.index.observe(prev,t,False,self)
        return proposal

    def _publish_frame(self,*a,**kw):
        prev = self.index.current
        before = self.ring.get(prev.key) if prev else None
        if not self.memory or not self.history_safe:
            # A current-only source cannot contribute even a protected predecessor.
            self.ring.purge_all()
            self._ordinary_slot = None
            self._transient_queue.clear()
            self.events.clear()
            self.events_by_id.clear()
            self.events_by_frame_id.clear()
            self.delivered_cache.clear()
            self.rolling_memory.clear()
        self.ring.strict_total = True
        event = super()._publish_frame(*a,**kw)
        f = self.ring.latest_for_ask(self._active_request_window)
        if not f or f.frame_index != a[6]:
            self.index.interrupt('NOT_RETAINED',a[2][0])
            return event
        changed = False
        if before and self.index.current:
            g,p,k = triple_lock_diff(before.signature,f.signature)
            changed = g > .004 or p > .015 or k > .08
        if not self.memory or not self.history_safe:
            self.index.events.clear()
            self.index.current = None
            if changed:
                self.index.version += 1
        self.index.observe(Ref.read(f),f.timestamp_ms,changed,self)
        for mapping in (self.events_by_id,self.events_by_frame_id):
            while len(mapping)>50:
                mapping.pop(next(iter(mapping)))
        return event

    def valid(self, ref):
        f = self.ring.get(ref.key)
        return (ref.key in self.ring._frame_ids and f is not None and ref == Ref.read(f) and self._running and self._sentry_enabled
                and not self.privacy_blocked and not self.stop_requested.is_set()
                and self.capture_status == 'ok' and f.window_scope == self._active_request_window
                and ref.scope[:5] == (self._session_id,self._target_generation,self.privacy_epoch,
                                      self._sentry_generation,self._context_epoch))

    def remember(self, enable):
        with self._lock:
            self.memory = bool(enable and self.history_safe)
            self.ask_allowed = False
            self.reset_evidence()
            handles = self._cancel_all_inflight_transports_unlocked()
        self._cancel_transports(handles)
        return self.memory


def intent(question):
    past = any(s in question for s in ('刚才','之前','刚刚','历史','上一','发生','回放','回顾','前面','上次','弹窗','秒前'))
    now = any(s in question for s in ('现在','当前','建议','接下来','怎么办','怎么做','此刻'))
    return 'mixed' if now and past else 'history' if past else 'current' if now else 'clarify'


def select_d(rt, kind, question):
    """Under rt._lock. Choose the pre-state, first transient, last transition and current."""
    idx = rt.index
    t = idx.last_seen
    missing, expired, selected, events = set(), [], [], []
    end = t
    if kind != 'current':
        match = re.search(r'(\d{1,5})\s*秒前',question)
        if match:
            end = t-1000*int(match[1])
        elif idx.events and kind=='history':
            end = min(t,idx.events[-1].last)
        if t-end>5000 and kind=='mixed':
            missing.add('SPAN')
        if not rt.memory or not rt.history_safe:
            missing.add('PAGE_UNKNOWN' if not rt.history_safe else 'MEMORY_OFF')
        else:
            events = [e for e in idx.events if e.start <= end and e.last >= end-5000]
            if events and events[0].refs[0].ms<end-5000 and events[-1].refs[0].ms>=end-5000:
                events = events[1:]
            if not events:
                missing.add('INDEX_EVICTED' if idx.serial>32 and end < idx.events[0].start else 'NO_EVENT')
            else:
                missing.update(idx.loss)
                if len(events)>1 and sum(len(e.refs) for e in events)>4:
                    missing.add('NOT_SELECTED')
                for ev in events:
                    missing.update(ev.gaps)
                    if not ev.confirmed or ev.end is None or ev.end>end:
                        missing.add('UNCONFIRMED')
                    for ref in ev.refs:
                        if end-5000 <= ref.ms <= end:
                            if not rt.valid(ref):
                                expired.append(ref)
                            elif ref not in selected:
                                selected.append(ref)
                        elif ref.ms < end-5000:
                            missing.add('SPAN')
                if expired:
                    missing.add('EXPIRED')
    requested = (t,t) if kind=='current' else (end-5000,end)
    if kind!='history':
        if idx.current and rt.valid(idx.current):
            if idx.current not in selected:
                selected.append(idx.current)
        else:
            missing.add('NO_CURRENT')
    selected.sort(key=lambda x:x.seq)
    if selected and selected[-1].ms-selected[0].ms>5000:
        missing.add('SPAN')
        selected = [r for r in selected if selected[-1].ms-r.ms<=5000]
    if len(selected)>4:
        selected = selected[:2]+selected[-2:]
        missing.add('NOT_SELECTED')
    actual = (selected[0].ms,selected[-1].ms) if selected else None
    return EvidenceWindow(requested,actual,tuple(selected),tuple(expired),
                          tuple(e.number for e in events),missing,
                          bool(events) and all(e.confirmed for e in events) and not missing)


class EvidencePackager:
    def build(self, rt, window, ctx):
        images = []
        identities = []
        for ref in window.refs:
            with rt._lock:
                if not rt.valid(ref) or not rt._check_request_unlocked(ctx)[0]:
                    raise PermissionError
                f = rt.ring.get(ref.key)
                identities.append(f.identity())
                data = f.jpeg_bytes
            if len(data)>160*1024:
                with f.decode_rgb() as im:
                    data = encode_jpeg_bytes(im,quality=75,max_width=768)[0]
            if len(data)+sum(map(len,images))>655360:
                raise OverflowError
            images.append(data)
        if len(images)>4 or (images and window.actual[1]-window.actual[0]>5000):
            raise OverflowError
        return tuple(images),tuple(identities)
