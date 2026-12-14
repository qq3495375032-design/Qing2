"""Volatile per-source ledger. All operations run under Hub.lock, time is session ms."""
from dataclasses import dataclass, field
import re

FIELDS=('目标','进度','结论','待办')
TYPES=FIELDS+('标记','错误','弹窗','推断','预测')
MAX_ROWS=192
MAX_BYTES=32768
MAX_PROTECTED=16
MAX_TASKS=8

@dataclass
class Event:
    id:int
    scope:tuple
    start:int
    end:int
    task:str
    kind:str
    value:str
    provenance:str
    frame:str
    depends_on:tuple=()
    superseded_by:int=0
    validity:str='有效'
    protected:bool=False

@dataclass
class Checkpoint:
    scope:tuple
    fields:dict=field(default_factory=dict)
    version:int=0
    review:bool=False

@dataclass(frozen=True)
class Hit:
    label:str
    epoch:int
    id:int
    when:int
    reason:str
    state:str
    line:str
    revision:int

def minutes(q):
    m=re.search(r'(半小时|[零一二两三四五六七八九十0-9]+分钟)前',q)
    if not m:
        return None
    if m[1]=='半小时':
        return 30
    num=m[1][:-2].replace('两','二')
    if num.isdigit():
        return int(num)
    def unit(x):
        return '零一二三四五六七八九'.find(x)
    a,sep,b=num.partition('十')
    return (unit(a or '一')*10+unit(b or '零')) if sep else unit(num)

def intent(q):
    if minutes(q) is not None or any(w in q for w in ('回溯','上一题','之前记录','刚才记录','刚才标记','刚才的错误')):
        return '回溯'
    if any(w in q for w in ('卡哪','上次聊','上次问','之前聊','上次结论','卡在哪','卡在了','卡点','卡住','上次建议','上次解释','上次讨论','之前问过','继续任务','继续做','做到哪','进度如何','还没解决','待办','那第二题','为什么又是','接着做','接着上次')):
        return '继续任务'
    return ''

from automatic import Session

class Ledger(Session):
    def __init__(self,scope,ttl):
        self.init_session()
        self.scope=scope
        self.ttl=ttl*60000
        self.events={}
        self.tasks={}
        self.active=''
        self.seq=self.revision=0
        self.last_change=-10000

    def drop(self,key):
        self.events.pop(key)
        # Descendants cannot retain data after the lifetime of their basis.
        dead={key}
        for e in list(self.events.values()):
            if dead.intersection(e.depends_on):
                dead.add(e.id)
                del self.events[e.id]
        for name,t in list(self.tasks.items()):
            for k,v in list(t.fields.items()):
                if v in dead:
                    del t.fields[k]
                    t.version+=1
            if not t.fields:
                del self.tasks[name]

    def expire(self,now):
        self.expire_session(now)
        for k,e in list(self.events.items()):
            if now-e.start>=self.ttl:
                self.drop(k)
        if self.active and not any(e.task==self.active for e in self.events.values()):
            self.active=''

    def size(self):
        return sum(len((e.value+e.task+e.frame).encode())+128 for e in self.events.values())

    def put(self,now,kind,value,task='',frame='',deps=(),correct=0):
        self.expire(now)
        value=value.strip()
        task=task.strip()
        if not value or len(value)>96 or len(task)>24 or len(deps)>5:
            raise ValueError('内容需 1–96 字，任务名最多 24 字')
        if kind not in TYPES+('变化','瞬变','帧'):
            raise ValueError('未知字段')
        old=self.events.get(correct)
        if correct:
            if not old or old.validity!='有效' or old.task!=task or old.kind!=kind or kind not in TYPES:
                raise ValueError('请先选择要纠正的有效记录，保持任务和字段一致')
        if deps and kind not in ('推断','预测'):
            raise ValueError('只有推断或预测可以引用其他事件')
        if any(k not in self.events or self.events[k].validity!='有效' for k in deps):
            raise ValueError('依据已失效')
        if kind in FIELDS and not task:
            raise ValueError('请填写任务名')
        if kind in FIELDS and task not in self.tasks and len(self.tasks)>=MAX_TASKS:
            raise ValueError('任务已满，请清空或等待到期')
        self.seq+=1
        prov={'推断':'INFERRED','预测':'PREDICTED','变化':'OBSERVED','瞬变':'OBSERVED','帧':'RAW'}.get(kind,'CONFIRMED')
        protected=kind in ('标记','错误','弹窗','瞬变') or kind in FIELDS
        e=Event(self.seq,self.scope,now,now,task,kind,value,prov,frame,tuple(deps),protected=protected)
        if correct:
            old.superseded_by=e.id
            old.validity='已纠正'
            old.protected=False
            affected={correct}
            for row in self.events.values():
                if affected.intersection(row.depends_on):
                    row.validity='待复核'
                    affected.add(row.id)
            for t in self.tasks.values():
                if affected.intersection(t.fields.values()):
                    t.review=True
                    t.version+=1
        self.events[e.id]=e
        if kind in TYPES:
            self.revision+=1
            if task:
                self.active=task
        if kind in FIELDS:
            t=self.tasks.setdefault(task,Checkpoint(self.scope))
            if not correct or t.fields.get(kind)==correct:
                t.fields[kind]=e.id
            t.version+=1
        pins=[x for x in self.events.values() if x.protected]
        if len(pins)>MAX_PROTECTED:
            next((x for x in pins if x.kind not in FIELDS),pins[0]).protected=False
        while len(self.events)>MAX_ROWS or self.size()>MAX_BYTES:
            self.drop(next(k for k,x in self.events.items() if not x.protected and k!=e.id))
        return e

    def confirm_task(self,name,now):
        self.expire(now)
        t=self.tasks.get(name)
        if not t or any(self.events[k].validity!='有效' for k in t.fields.values()):
            raise ValueError('请先核实并更新任务字段')
        t.review=False
        t.version+=1
        self.active=name
        self.revision+=1

    def observe(self,now,key,changed):
        self.expire(now)
        if not self.seq:
            self.put(now,'帧','首次观察',frame=key)
        elif changed:
            rapid=now-self.last_change<=1000
            last=next(reversed(self.events.values()),None)
            if rapid and last and last.kind=='瞬变' and now-last.start<3000:
                last.end=now
            else:
                self.put(now,'瞬变' if rapid else '变化','画面变化',frame=key)
            self.last_change=now

    def state(self,e,s):
        if not e.frame:
            return 'METADATA_ONLY · 用户记录'
        return '原图可复核' if s.ring.get(e.frame) else 'METADATA_ONLY · FRAME_EXPIRED'

    def valid(self,h,s,now):
        self.expire(now)
        if h.id<0:
            return (h.id in self.hints and h.revision==self.revision and h.epoch==s.epoch
                    and self.auto and self.hints[h.id].start==h.when)
        e=self.events.get(h.id)
        return bool(e and h.revision==self.revision and h.epoch==s.epoch and e.validity=='有效'
                    and e.scope==self.scope and self.state(e,s)==h.state)

    def find(self,s,q,mode,now):
        self.expire(now)
        if any(w in q for w in ('小字','密码','验证码','未读','具体文字')):
            return ()
        task=self.active
        named=[k for k in self.tasks if k in q]
        if len(named)>1:
            return ()
        if named:
            task=named[0]
        t=self.tasks.get(task)
        budget=60 if mode=='继续任务' else 400
        delta=minutes(q)
        if delta is not None and (delta<0 or delta*60000>=self.ttl):
            return ()
        suggested=self.suggest(q,now,mode) if self.auto and not named and (mode=='继续任务' or any(x in q for x in ('问过','讨论','卡点','结论','待办','建议'))) else []
        if suggested and (not t or any(w in q for w in ('卡哪','卡在哪','卡住','卡点','上次聊','上次问','上次结论','上次建议','上次解释','上次讨论','之前问过'))):
            result=[]
            for h in suggested:
                line=f'{s.label} {(now-h.start)//1000}秒前 '+('局部图·' if h.crop else '')+h.line()
                if len('\n'.join([x.line for x in result]+[line]).encode())<=400:
                    result.append(Hit(s.label,s.epoch,h.id,h.start,'问答接续','仅文字 · '+('用户确认' if h.confirmed else '待核实'),line,self.revision))
            return tuple(result)
        target=now-60000*(delta or 0)
        rows=[]
        if mode=='继续任务':
            if not t or t.review:
                return ()
            values=task+' '+''.join(self.events[i].value for i in t.fields.values())
            if '第二题' in q and '第二题' not in values and '第2题' not in values:
                return ()
            if '负数' in q and not any(w in values for w in ('负','符号','正负')):
                return ()
            for k in (('进度','待办','目标','结论') if '做到哪' in q or '进度' in q else ('待办','进度','目标','结论')):
                if k in t.fields:
                    rows.append((self.events[t.fields[k]],'任务 '+task+' · '+k))
        else:
            terms=[w for w in ('错误','弹窗','标记','进度','待办','结论','目标','第二题','第三题','第一题') if w in q]
            for e in self.events.values():
                if e.task and task and task!=e.task:
                    continue
                if terms and not any(w in e.kind+e.value for w in terms):
                    continue
                if '上一题' in q and ('题' not in e.value or e.kind not in ('结论','进度','标记')):
                    continue
                if delta is not None and abs(e.start-target)>30000:
                    continue
                if '刚才' in q and now-e.start>60000:
                    continue
                rows.append((e,'时间匹配' if delta is not None else '关键词匹配' if terms else '同源近期记录'))
            # Prefer literal phrases shared with the question over arbitrary recency.
            pieces={q[i:i+2] for i in range(len(q)-1)}
            def rank(pair):
                e=pair[0]
                matches=sum(piece in e.value for piece in pieces)
                return (-matches,abs(e.start-target),-e.id)
            rows.sort(key=rank)
            if '上一题' in q:
                rows=[pair for pair in rows if pair[0].validity=='有效'][:1]
        hits=[]
        for e,reason in rows:
            if e.validity!='有效':
                continue
            state=self.state(e,s)
            gap='缺图' if 'EXPIRED' in state else ''
            line=f'{s.label}{gap}{e.kind}:{e.value}'
            if mode=='回溯':
                line=f'{(now-e.start)//1000}秒前 '+line
            combined='\n'.join([h.line for h in hits]+[line])
            if len(combined.encode())<=budget:
                hits.append(Hit(s.label,s.epoch,e.id,e.start,reason,state,line,self.revision))
            if len(hits)>=5:
                break
        return tuple(hits)
