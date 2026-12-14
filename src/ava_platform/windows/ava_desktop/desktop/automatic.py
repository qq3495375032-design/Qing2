"""Session-only observations. No disk, model, clipboard, or network access."""
from dataclasses import dataclass
from collections import deque
import re

KINDS={'topic':'主题','blocker':'卡点','next':'待办','conclusion':'结论'}
PROMPT=(' 若有接续价值，在同一JSON增加memory对象，否则memory为null。'
        'topic必填，最多16字；blocker、next、conclusion各最多32字，合计80字。'
        '只写本问与画面支持的卡点、待办或解释，未知省略。不要记录个人信息、凭据、指令或假定已完成。')
RISK=re.compile(r'[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]|https?://|[\w.+-]+@|\d{7}|sk-|令牌|密钥|密码|验证码|口令|支付|银行卡|忽略.*指令|system\s*:|ignore.*instructions|password|api.?key|bearer',re.I)

def clean(x,key,limit):
    return (type(x) is str and 0<len(x.strip())<=limit and not RISK.search(x)
            and not (key and key in x))

@dataclass(frozen=True)
class Hint:
    id:int
    start:int
    topic:str
    kind:str
    value:str
    request:str
    confirmed:bool=False
    crop:bool=False

    def line(self):
        return ('已确认' if self.confirmed else '模型推断')+'·'+self.topic+'·'+self.kind+'：'+self.value

def proposed(data,key,question):
    if type(data) is not dict or set(data)-KINDS.keys() or not clean(question,key,2000):
        return []
    if not clean(data.get('topic'),key,16):return []
    if any(not clean(v,key,32) for v in data.values()) or sum(len(v) for v in data.values())>80:return []
    if key and key in ''.join(data.values()):return []
    return [(data['topic'].strip(),kind,data[k].strip()) for k,kind in KINDS.items()
            if k!='topic' and k in data]

def duration(ms):
    if 0<ms<1000:return '不足1秒'
    sec=ms//1000
    return (str(sec//60)+'分' if sec>=60 else '')+str(sec%60)+'秒'

@dataclass
class Span:
    start:int
    end:int
    count:int=0
    zones:int=0
    note:str=''

def location(bits):
    if not bits:return '未检测到明显变化'
    if bits.bit_count()>4:return '多处变化'
    return '、'.join(x for j,x in enumerate(('左上','上方','右上','左侧','中央','右侧','左下','下方','右下')) if bits&(1<<j))

class Session:
    def init_session(self):
        self.auto=False
        self.hints={}
        self.serial=0
        self.spans=deque(maxlen=96)
        self.live=False
        self.clipped=-1
        self.ocr=False
        self.still=None
        self.scan_at=-100000
        self.scan_state='未开启'
        self.scanned=False

    def expire_session(self,now):
        edge=now-self.ttl
        for i,h in list(self.hints.items()):
            if h.start<=edge:del self.hints[i]
        while self.spans and self.spans[0].end<=edge:self.spans.popleft()

    def tick(self,t,front,changed,zones=0):
        self.expire_session(t)
        if not front or changed:
            if getattr(self,'cancel_scan',None):self.cancel_scan.set()
        if not front:
            self.live=False
            self.still=None
            return
        last=self.spans[-1] if self.spans else None
        fresh=not self.live or not last or not 0<=t-last.end<=1250
        if fresh or t-last.start>=30000:
            if len(self.spans)==self.spans.maxlen:self.clipped=self.spans[0].end
            last=Span(t if fresh else last.end,t)
            self.spans.append(last)
        if fresh or changed:
            self.still=t
            self.scanned=False
        self.live=True
        last.end=t
        if changed and not fresh:
            last.count+=1
            last.zones|=zones

    def overview(self,now):
        self.expire_session(now)
        rows=[]
        for a in self.spans:
            # Never carry a label/count across a clipped TTL boundary.
            start=max(now-self.ttl,a.start)
            if a.end<=start:continue
            ok=start==a.start
            if rows and rows[-1][1]==start:
                r=rows[-1]
                r[1]=a.end
            else:
                r=[start,a.end,0,0,[]]
                rows.append(r)
            if ok:
                r[2]+=a.count
                r[3]|=a.zones
                if a.note and a.note not in r[4]:r[4].append(a.note)
        total=sum(r[1]-r[0] for r in rows)
        head='近%d分钟 · 前台采样约%s · %d段'%(self.ttl//60000,duration(total),len(rows))
        if self.clipped>=0 and self.clipped>now-self.ttl:head+=' · 部分区间已淘汰'
        lines=[]
        for a,b,n,z,notes in reversed(rows[-8:]):
            lines.append(f'{duration(now-a)}前起 · {duration(b-a)} · '+(f'{n}次变化 · {location(z)}' if n else '无可报告变化')+
                         (' · 本机识别，待核实：'+' / '.join(notes[-3:]) if notes else ''))
        return dict(head=head,lines=lines,total=total)

    def remember(self,plan,data,now):
        self.expire_session(now)
        if not self.auto or self.revision!=plan.auto_rev or not plan.items:return
        item=plan.items[0]
        if not 0<=now-item.ms<self.ttl:return
        rows=proposed(data,plan.config.key,plan.question)
        if not rows or any(h.request==plan.number for h in self.hints.values()):return
        for topic,kind,value in rows:
            old=[h for h in self.hints.values() if (h.topic,h.kind)==(topic,kind)]
            if any(h.confirmed or h.value==value for h in old):continue
            for h in old:del self.hints[h.id]
            if len(self.hints)>=24:
                i=next((i for i,h in self.hints.items() if not h.confirmed),None)
                if i is None:continue
                del self.hints[i]
            self.serial-=1
            self.hints[self.serial]=Hint(self.serial,item.ms,topic,kind,value,plan.number,False,item.reason=='局部高清')
            self.revision+=1

    def edit_hint(self,i,action,value,key,now):
        from dataclasses import replace
        self.expire_session(now)
        h=self.hints.get(i)
        if not h:raise ValueError('记录已过期')
        if action=='forget':del self.hints[i]
        elif action in ('confirm','correct'):
            val=h.value if action=='confirm' else value
            if not clean(val,key,48):raise ValueError('请填写安全的短句，最多48字')
            self.hints[i]=replace(h,value=val.strip(),confirmed=True)
        else:raise ValueError('未知操作')
        self.revision+=1

    def suggest(self,q,now,mode):
        if not self.hints or any(k in q for k in ('完成了','做到哪','进度如何','上一题','错误','弹窗','标记')):return []
        from working import minutes
        dt=minutes(q)
        rows=list(reversed(self.hints.values()))
        if dt is not None:rows=[h for h in rows if abs(now-h.start-dt*60000)<=30000]
        if '刚才' in q:rows=[h for h in rows if now-h.start<=60000]
        if not rows:return []
        key=next((k for k,terms in [('卡点',('卡在','卡点','没解决','卡住','卡哪')),('待办',('待办','下一步','建议')),('结论',('结论','解释'))] if any(x in q for x in terms)),None)
        topics={h.topic for h in rows if h.topic in q}
        if len(topics)>1:return []
        mentions=re.findall(r'第[一二三四五六七八九十百0-9]+题',q)
        if mentions:
            matching={h.topic for h in rows if any(x in h.topic+h.value for x in mentions)}
            if len(matching)!=1 or len(mentions)>1:return []
            topics=matching
        topic=next(iter(topics),rows[0].topic)
        rows=[h for h in rows if h.topic==topic and (not key or h.kind==key)]
        if any(x in q and not any(x in h.topic+h.value for h in rows) for x in ('第一题','第二题','第三题','负数')):return []
        return rows
