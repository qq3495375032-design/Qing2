import ctypes, contextlib
import copy,re,hashlib,threading,collections,time,json
from pathlib import Path
def resources():
 k=ctypes.windll.kernel32;h=ctypes.c_void_p(-1);handles=ctypes.c_ulong()
 k.GetProcessHandleCount(h,ctypes.byref(handles))
 class Mem(ctypes.Structure):
  _fields_=[('cb',ctypes.c_uint32),('fault',ctypes.c_uint32)]+[(n,ctypes.c_size_t) for n in 'peak rss a b c d e f private'.split()]
 m=Mem();m.cb=ctypes.sizeof(m)
 ok=ctypes.windll.psapi.GetProcessMemoryInfo(h,ctypes.byref(m),m.cb)
 return dict(cpu_s=round(time.process_time(),4),rss=m.rss if ok else None,private=m.private if ok else None,handles=handles.value,gdi=ctypes.windll.user32.GetGuiResources(h,0),python_threads=threading.active_count())
def usage(t):
 return {k:t[k] for k in ('total','img','txt','out','cached','usage_reported') if type(t.get(k)) in (int,bool)}
class Log:
 maxbytes=524288
 def __init__(self,rt,model,folder,interval=10):
  self.rt=rt;self.model=model if model=='offline' or re.fullmatch(r'(?i)(qwen|deepseek|glm|kimi|gpt)[a-z0-9.:_-]{0,64}',model or '') and 'sk-' not in model.lower() else 'unlisted'
  self.folder=folder;folder.mkdir(parents=True,exist_ok=False)
  self.lock=threading.RLock();self.done=threading.Event();self.count=collections.Counter();self.interval=interval
  self.begin=time.monotonic();self.last=0;self.final=False
  self.beat('start')
  (self.folder/'unfinished.flag').write_text('no confirmed clean exit',encoding='ascii')
  self.thread=threading.Thread(target=self.loop,daemon=True,name='audit-heartbeat');self.thread.start()
 def loop(self):
  while not self.done.wait(self.interval):self.beat('heartbeat')
 def record(self,kind,**fields):
  with self.lock:
   self.count[kind]+=1
   if kind=='sentry':self.count['outcome_'+fields['status']]+=1
   if kind=='commit' and not fields['ok']:self.count['rejected_'+fields['reason']]+=1
   if kind=='sentry' and fields.get('status','').startswith('discarded'):self.count['discard_known']+=fields.get('tokens') or 0
   line=json.dumps(dict(elapsed=round(time.monotonic()-self.begin,3),kind=kind,**fields))
   try:
    p=self.folder/'health.jsonl'
    if p.exists() and p.stat().st_size+len(line)+2>self.maxbytes:p.replace(self.folder/'previous.jsonl')
    with p.open('a',encoding='ascii') as f:f.write(line+'\n')
   except OSError:self.count['io_error']+=1
 def beat(self,kind):
  r=self.rt;b=r.budget.snapshot()
  stats={k:r.stats.get(k,0) for k in ('frames_captured','events_created','capture_failures','idle_static_skips','privacy_blocks','images_sent','ordinary_coalesced','transient_dropped_overflow','transient_dropped_expired')}
  channels={}
  for name in ['ask','sentry']:
   v=b['channels'].get(name,{})
   channels[name]=dict(reserved=v.get('reserved_calls',0),reserved_tokens=v.get('reserved_tokens',0),calls=v.get('calls',0),known=v.get('tokens',0)-v.get('estimated_tokens',0),estimated=v.get('estimated_tokens',0),unknown_calls=v.get('unreported_calls',0))
  cloud=r.sentry_cloud_status()[0]
  with self.lock:
   info=dict(cloud_authorized=cloud,budget_estimate_vision=r.budget.estimate_for_request(has_vision=True),memory_clears=getattr(r.rolling_memory,'clears',0),context_changes=dict(getattr(r,'delta',{})),model=self.model,seconds=round(time.monotonic()-self.begin,3),capture=stats,new_frames=stats['frames_captured']-self.last,privacy=bool(r.privacy_blocked),enabled=bool(r._sentry_enabled),runtime=r._stop_state,channels=channels,known=b['total_reported_tokens'],estimated=b['total_estimated_tokens'],pending=b['active_reservations'],counters=dict(self.count),resources=resources())
   self.last=stats['frames_captured']
   self.record(kind,**info)
   if kind in ('stopped','stop_incomplete'):
    p=self.folder/'summary.tmp'
    try:
     p.write_text(json.dumps(dict(exit=kind,**info),indent=2),encoding='utf8');p.replace(self.folder/'summary.json')
     if kind=='stopped':(self.folder/'unfinished.flag').unlink(missing_ok=True)
    except OSError:self.count['io_error']+=1
 def close(self):
  if self.final:return
  self.done.set();self.thread.join(timeout=2)
  self.beat('stopped' if self.rt._stop_state=='STOPPED' and not self.count['workers_unfinished'] else 'stop_incomplete');self.final=True
class Null:
 def open(self,*a,**kw):return contextlib.nullcontext(self)
 def write(self,data):return len(data)
from ava_core import AVARuntime
OUT=Path(__file__).resolve().parents[2]/'outputs'/'5.13.1'
def rid(ctx):
 return hashlib.sha256(ctx.request_id.encode()).hexdigest()[:16] if ctx else None
def tabs(s):
 hit=re.search(r'(?:另外|其他|另有|还有|以及|和|及)\s*(\d+)\s*个(?:页面|标签页)|(\d+)\s+other\s+tabs?',s or '',re.I)
 return (hit[1] or hit[2]) if hit else None
class Memory(collections.deque):
 clears=0
 def clear(self):
  self.clears+=1
  super().clear()
class Audit(AVARuntime):
 journal=None
 def __init__(self,*args,live=False,**kwargs):
  self.offline=not live
  self.delta=collections.Counter()
  self.created=collections.OrderedDict()
  self.pending=collections.OrderedDict()
  self.tls=threading.local()
  self.confirm=lambda d:('cancel',None)
  self.threshold=(.5,1500000)
  super().__init__(*args,**kwargs)
  self.rolling_memory=Memory(self.rolling_memory,maxlen=self.rolling_memory.maxlen)
 def _observe_new_session(self):
  self.delta.clear();self.rolling_memory.clears=0
  self.created.clear();self.pending.clear();self.journal=None
 def now(self):return int(time.perf_counter()*1000)-self._t0_ms
 def _observe_capture_context(self,title,source):
  before=self._active_request_window
  super()._observe_capture_context(title,source)
  after=self._active_request_window
  if before:
   change=before[:5]!=after[:5];rename=before[-1]!=after[-1]
   a,b=tabs(before[-1]),tabs(after[-1])
   self.delta.update(identity=int(change),title=int(rename),title_only=int(rename and not change),tabs=int(a!=None and b!=None and a!=b),tab_unknown=int(rename and (a==None or b==None)))
 def _route_event_to_slots(self,ev,now_ms):
  self.created[ev.event_id]=self.now()
  if len(self.created)>64:self.created.popitem(last=False)
  return super()._route_event_to_slots(ev,now_ms)
 def get_state(self,*args,**kw):
  if not kw.get('desktop_sentry'):return super().get_state(*args,**kw)
  with self._lock:
   start=self.now();ev=self._ordinary_slot
   quiet=self._ordinary_last_change_ms+self.settle_ms
   cap=self._ordinary_first_change_ms+self.max_coalesce_wait_ms
   r=super().get_state(*args,**kw)
   k=r.get('event_id')
   if k:
    created=self.created.get(k)
    rule='transient';eligible=None
    if ev and ev.event_id==k:
     if ev.reason=='session_start' or ev.dedup_status in ('unchanged','revisit'):
      rule='immediate';eligible=created
     else:
      rule='quiet' if quiet<=cap else 'max_wait'
      eligible=max(created,min(quiet,cap)) if created!=None else None
    self.tls.poll=dict(request=rid(r.get('_sentry_context')),frame_ms=r.get('timestamp_ms'),created_ms=created,rule=rule,eligible_ms=eligible,poll_ms=start,obtained_ms=self.now())
   else:self.tls.poll=None
   return r
 def start_wire(self,ctx):
  if not ctx:return
  if self.journal:self.journal.record('send',request=rid(ctx),channel=ctx.consumer_id)
  self.pending[ctx.request_id]=(dict(self.delta),self.rolling_memory.clears)
  if len(self.pending)>64:self.pending.popitem(last=False)
 def wire(self,entry):
  ctx=entry.context;log=self.journal
  t=self.now();end=None;status='exception'
  try:
   result=entry.transaction.execute()
   end=self.now();status='returned';return result
  except Exception as exc:
   status='cancelled' if 'cancel' in type(exc).__name__.lower() else 'tls' if 'SSL' in str(exc) else 'timeout' if 'timed out' in str(exc) else 'disconnect' if 'closed' in str(exc) else 'other'
   raise
  finally:
   self.tls.wire=(log,dict(request=rid(ctx),start_ms=t,response_ms=end,finished_ms=self.now(),status=status,channel=ctx.consumer_id if ctx else None))
 def execute_transport_request(self,tx_id):
  self.tls.wire=None
  try:return super().execute_transport_request(tx_id)
  finally:
   if self.tls.wire:
    log,v=self.tls.wire;self.tls.wire=None
    if log:log.record('transport',**v)
 def _check_request_unlocked(self,ctx):
  result=super()._check_request_unlocked(ctx)
  if getattr(self.tls,'commit',None) is ctx:
   before=self.pending.get(ctx.request_id)
   old=ctx.window_scope;new=self._active_request_window
   same=old[:5]==new[:5] if old and new else None
   changed=old[-1]!=new[-1] if old and new else None
   flags=dict(page_unknown=not self.history_safe, title=changed, target=ctx.target_generation!=self._target_generation,context=ctx.context_epoch!=self._context_epoch,privacy=ctx.privacy_epoch!=self.privacy_epoch,
    revoked=(ctx.consumer_id=='ask' and not self.offline and not self.ask_allowed) or self._active_consumers.get(ctx.consumer_id)!=ctx.consumer_generation or (ctx.sentry_cloud_generation!=None and (not self._sentry_cloud_enabled or ctx.sentry_cloud_generation!=self._sentry_cloud_generation)),
    identity=same is False,title_only=same is True and changed is True)
   self.tls.snapshot=dict(check_ms=self.now(),same_identity=same,title_changed=changed,changes={k:self.delta[k]-before[0].get(k,0) for k in self.delta} if before else None,clears=self.rolling_memory.clears-before[1] if before else None,flags=flags)
  return result
 def atomic_commit(self,*a,**kw):
  ctx=kw.get('request_context');log=self.journal
  self.tls.commit=ctx;self.tls.snapshot={}
  try:r=AVARuntime.atomic_commit(self,*a,**kw)
  finally:self.tls.commit=None
  if ctx and log:
   reason=r[1] if r[1] in ('ok','window_changed','target_changed','session_changed','privacy_epoch_changed','consumer_closed','runtime_stopped','sentry_cloud_revoked','privacy_blocked','request_already_committed') else 'other'
   log.record('commit',outcome='committed' if r[0] else 'discarded',request=rid(ctx),channel=ctx.consumer_id,ok=r[0],reason=reason,commit_ms=self.now() if r[0] else None,**self.tls.snapshot)
  return r
 def pull_crop(self,source_frame_id,box,*args,**kw):
  ctx=kw.get('request_context')
  if not ctx:return dict(ok=False,error='missing_context')
  with self._lock:
   with self._control_lock:ok,why=self._check_request_unlocked(ctx)
   if not ok:return dict(ok=False,error=why)
   fr=self.ring.get(source_frame_id)
   if fr is None:return dict(ok=False,error='frame_expired')
   w,h=fr.width,fr.height
   del fr
   policy=copy.copy(self.policy);policy.per_event_pulls=copy.deepcopy(self.policy.per_event_pulls)
   try:ok,why,b=policy.validate_pull_crop(source_frame_id,box)
   except (ValueError,TypeError):return dict(ok=False,error='invalid_box')
   if not ok:return dict(ok=False,error=why)
  def span(l,r,n):
   m=min(n,32);left=max(0,min(n-m,round(l*n)))
   return max(m,min(n,round(r*n))-left)
  x,y=span(b[0],b[2],w),span(b[1],b[3],h)
  fraction,limit=self.threshold
  if x*y>0: # every extra call needs consent
   decision,region=self.confirm(dict(width=x,height=y,fraction=x*y/(w*h),bounds=b,
       large=x*y>limit or x*y>fraction*w*h,
       cost='首轮已发送。高清补图将额外调用一次，费用无法预估。取消不会退还首轮费用。'))
   if decision not in ('confirm','smaller','known','cancel'):decision='cancel'
   if self.journal:self.journal.record('hd',request=rid(ctx),decision=decision,pixels=x*y,percent=round(100*x*y/(w*h),2))
   if decision=='smaller':
    if not region or len(region)!=4 or not (b[0]<=region[0]<region[2]<=b[2] and b[1]<=region[1]<region[3]<=b[3] and region[2]-region[0]>=.05 and region[3]-region[1]>=.05 and span(region[0],region[2],w)*span(region[1],region[3],h)<x*y):
     return dict(ok=False,error='缩小选区无效，未发送高清图')
    box=region
   elif decision!='confirm':
    return dict(ok=False,keep_overview=decision=='known',error='沿用已有信息，请参考当前对话；未经高清核实' if decision=='known' else '已取消高清，首轮仍计费')
  return super().pull_crop(source_frame_id,box,*args,**kw)
