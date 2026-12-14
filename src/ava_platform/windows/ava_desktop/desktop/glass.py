"""AVA desktop adapter. A private pipe, no HTTP server. Authority stays in Desk."""
import base64
import ctypes as ct
from ctypes import wintypes as wt
from collections import deque
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from PIL import Image
import vision as v
from vision import ASK,DENY,SESSION,Blocked,Target
from request_flow import Desk,Config,settings,route,KINDS
from experience import scene

ROOT=Path(__file__).resolve().parents[1]
UI=ROOT/'glass'
DEMO=Target(-1,0,0,'演示牌桌',demo=True)
POLICIES=(DENY,ASK,SESSION)
NAMES={'Chrome_WidgetWin_1':'浏览器或应用','MozillaWindowClass':'Firefox','OpusApp':'Word',
       'XLMAIN':'Excel','PPTFrameClass':'PowerPoint','Notepad':'记事本','UnityWndClass':'Unity 窗口','UnrealWindow':'游戏窗口'}

def jpg(data):
    return 'data:image/jpeg;base64,'+base64.b64encode(data).decode('ascii')

def thumb(pic):
    with io.BytesIO() as out:
        pic.thumbnail((840,510),Image.Resampling.LANCZOS)
        pic.save(out,'JPEG',quality=86)
        return jpg(out.getvalue())

def dimensions(i):
    return '×'.join(map(str,i.pixels))

def private_loop(d,started):
    # Out-of-context WinEvent hooks require a live owning message pump.
    u=v.u
    watch=v.BoundaryWatch(d)
    msg=wt.MSG()
    started.put(watch)
    try:
        while not d.stop.is_set():
            while u.PeekMessageW(ct.byref(msg),None,0,0,1):
                u.TranslateMessage(ct.byref(msg))
                u.DispatchMessageW(ct.byref(msg))
            d.stop.wait(.012)
    finally:
        watch.close()

class Glass:
    def __init__(self,desk,host=0,watch=None,testing=False):
        self.d,self.host,self.watch,self.testing=desk,host,watch,testing
        self.selected=[]
        self.focus=''
        self.options={}
        self.displays=[]
        self.pending=None
        self.due=0
        self.count=5
        self.moves=[]
        self.flash=0
        self.meta=None
        self._binding=None
        self._ticket=None
        self.log=deque(maxlen=90)
        self.prefs=v.Preferences(Path(os.environ.get('LOCALAPPDATA','.'))/'AVA-51442'/'preferences.json')

    def source(self,a):
        s=self.d.sources.get(a.get('label'))
        if not s or a.get('epoch')!=s.epoch:
            raise Blocked('窗口或权限已改变，请重新选择。')
        return s

    def ticket(self):
        # Bind one explicit gesture to the mode, provider and visible source grants.
        # Frame churn is expected. A new epoch or a changed source list is not.
        d=self.d
        signature=(d.paused,d.mode,id(d.config),tuple(
            (k,d.sources[k].epoch,d.sources[k].policy) if k in d.sources else (k,None)
            for k in self.selected))
        if self._binding!=signature or not self._ticket:
            self._binding=signature
            self._ticket=uuid.uuid4().hex
        return self._ticket

    def plan(self,a):
        p=self.d.preview
        if not p or p.number!=a.get('number'):
            raise Blocked('预览已失效，请重新预览。')
        self.d.check(p)
        return p

    def enumerate(self):
        if self.testing or not self.watch or not all(self.watch.handles):
            raise Blocked('窗口事件监听不可用，已停止选择。')
        self.watch.serial.clear()
        self.options={}
        self.displays=v.monitors()
        options=[]
        for t,title in v.choices():
            if t.pid==self.host or title.startswith('AVA   ·   5.14.'):
                continue
            key=uuid.uuid4().hex
            self.options[key]=t
            self.watch.serial[t.hwnd]=0
            options.append(dict(id=key,title=title[:85],hwnd=t.hwnd,safe=t.safe,product=t.desktop_name,localOption=t.local_session,app=t.app,
                                active=any(s.target==t for s in self.d.sources.values())))
        return dict(options=options,displays=[f'显示器 {i+1} · {r[2]-r[0]}×{r[3]-r[1]}' for i,r in enumerate(self.displays)],
                    monitor=self.displays.index(self.d.monitor)+1 if self.d.monitor in self.displays else 0)

    def grant(self,a):
        d=self.d
        if self.testing or not self.watch or not all(self.watch.handles) or d.paused:
            raise Blocked('请先恢复采集并确认窗口监听可用。')
        ts=[self.options[k] for k in dict.fromkeys(a['ids'])]
        if not ts or any(t.pid==self.host or self.watch.serial.get(t.hwnd)!=0 or v.identify(t.hwnd)!=t for t in ts):
            raise Blocked('请刷新并重新选择窗口。')
        screen=self.displays[a['screen']-1] if a['screen'] else None
        if screen and screen not in v.monitors():
            raise Blocked('显示器已变化，请刷新。')
        for t in ts:
            v.title_digest(t)
            v.layout(t,screen)
        if len({t.hwnd for t in ts}|{s.target.hwnd for s in d.sources.values()})>24:
            raise Blocked('最多观察 24 个窗口。')
        d.view(screen)
        for idx,t in enumerate(ts):
            s=d.grant(t,bool(a['memory'] and t.safe),a['policy'])
            if idx==0:
                self.focus=s.label
                self.selected=[s.label]
            if a.get('save') and t.app:
                self.prefs.save(t,s.memory,s.policy)
        self.options.clear()
        self.watch.serial.clear()
        d.preview=None

    def preview(self,a):
        d=self.d
        kind=a['mode']
        purpose=a.get('purpose','自动')
        q=a['q'].strip()
        if kind not in KINDS or purpose not in ('自动','回溯','继续任务','仅当前'):
            raise Blocked('请重新选择模式。')
        single=d.sources.get(self.selected[0]) if len(self.selected)==1 else None
        if single and not single.history_safe and kind in ('自动','随问看图') and route(q,kind) in ('history','mixed'):
            kind='当前'
        if kind=='自动' and self.selected and route(q)=='text' and not d.mode:
            kind='随问看图'
        p=d.prepare(self.selected,q,kind,a.get('hd',False),a.get('link'),purpose)
        if a.get('hd'):
            i=p.items[0]
            if len(p.items)!=1 or not i.hd or not single:
                d.preview=None
                raise Blocked('高清仅支持单个当前窗口。')
        return p

    def crop(self,a):
        p=self.plan(a)
        if len(p.items)!=1 or not p.items[0].hd or p.kind!='current':
            raise Blocked('请选择单窗口局部高清。')
        i=p.items[0]
        x,y,r,b=map(int,a['rect'])
        if not (0<=x<r<=i.pixels[0] and 0<=y<b<=i.pixels[1] and min(r-x,b-y)>=16):
            raise Blocked('请在图内拖选稍大一点的区域。')
        with Image.open(io.BytesIO(i.data)) as pic, pic.crop((x,y,r,b)) as cut:
            data,size=v.encode_jpeg_bytes(cut,quality=94)
        if len(data)>655360:
            raise Blocked('裁切后超过 640 KiB，请缩小范围。')
        new=replace(p,items=(replace(i,data=data,pixels=size,reason='局部高清'),),context='',
                    number=uuid.uuid4().hex[:12])
        self.d.check(new)
        self.d.preview=new

    def command(self,a):
        d=self.d
        op=a['op']
        if op=='sync':
            return
        if op=='list':
            return self.enumerate()
        if op=='dropList':
            self.options.clear()
            if self.watch:
                self.watch.serial.clear()
        elif op=='pref':
            t=self.options[a['id']]
            pref=self.prefs.load().get(t.app)
            if not t.app or not isinstance(pref,list) or len(pref)!=2 or pref[1] not in POLICIES:
                raise Blocked('此应用没有已保存的偏好。')
            return dict(memory=bool(t.safe and pref[0]),policy=pref[1])
        elif op=='grant':
            self.grant(a)
        elif op=='demo':
            if d.paused:
                raise Blocked('请先恢复采集。')
            s=d.grant(DEMO,True,DENY)
            self.selected=[s.label]
            self.focus=s.label
            self.count,self.moves,self.flash,self.due=5,[],0,0
            d.preview=None
        elif op=='move':
            if not any(s.target.demo for s in d.sources.values()) or d.paused:
                raise Blocked('请先启动合成演示。')
            self.moves={'play':[-1,-1],'draw':[1],'flash':[]}[a['what']]
            self.flash=1 if a['what']=='flash' else 0
            self.due=0
        elif op=='view':
            s=self.source(a)
            self.focus=s.label
        elif op=='toggle':
            s=self.source(a)
            if s.label in self.selected:
                self.selected.remove(s.label)
            else:
                self.selected.append(s.label)
            self.focus=s.label
            d.preview=None
        elif op=='policy':
            s=self.source(a)
            if a['policy'] not in POLICIES:
                raise Blocked('未知权限。')
            if s.policy!=a['policy']:
                minutes=0 if s.local_only else s.minutes
                d.grant(s.target,s.memory,a['policy'])
                if minutes:
                    d.tier(s.label,minutes)
        elif op=='remove':
            d.remove(self.source(a).label)
        elif op=='pause':
            d.pause(not d.paused)
        elif op=='reset':
            d.reset_all()
            d.pause(False)
            self.meta=None
            self.log.clear()
            self.pending=None
            self.options.clear()
        elif op=='openLocal':
            source=self.source(a)
            d.open_local_session(source.label,source.epoch,a.get('minutes'),a.get('consent'))
            self.meta=None
        elif op=='tier':
            source=self.source(a)
            d.tier(source.label,a['minutes'])
            if source.book:
                source.book.auto=a.get('auto') is True
                source.book.ocr=a.get('ocr') is True and not source.target.demo
                if source.book.ocr:source.book.scan_state='等待前台画面稳定'
        elif op=='tryMemory':
            s=self.source(a)
            if not (s.target.demo and s.book and s.book.auto and s.current and not d.mode and not d.job and not d.paused):
                raise Blocked('仅限离线合成演示，请先启用工作记忆和随答暂记。')
            from types import SimpleNamespace
            d.invalidate(s.label)
            stub=SimpleNamespace(items=[SimpleNamespace(ms=d.now(),reason='合成')],
                auto_rev=s.book.revision,config=SimpleNamespace(key=''),number=uuid.uuid4().hex,
                question='演示中抽牌结算了吗？')
            s.book.remember(stub,dict(topic='合成演示·抽牌',blocker='手牌变化是否已经结束',next='核对结算后的手牌数量'),d.now())
        elif op=='hint':
            s=self.source(a)
            if not s.book or not s.book.auto or d.paused:raise Blocked('请重新打开记忆')
            if d.provider is v.capture and not s.target.demo:
                try:
                    if v.title_digest(s.target)!=s.stamp:raise Blocked('窗口已变化')
                except Blocked:
                    d.boundary(s.label,'窗口变化')
                    raise
            try:s.book.edit_hint(a['id'],a['action'],a.get('value',''),d.config.key if d.config else '',d.now())
            except ValueError as err:raise Blocked(str(err))
            d.invalidate(s.label)
            self.meta=None
        elif op=='disable':
            d.disable_memory()
        elif op=='forget':
            d.boundary(self.source(a).label,'记忆已清除')
        elif op=='note':
            s=self.source(a)
            d.note_event(s.label,s.epoch,a['task'],a['kind'],a['value'],a.get('correct',0),
                         (a['depends'],) if a.get('depends') else ())
        elif op=='confirmTask':
            s=self.source(a)
            if not s.book:
                raise Blocked('请先开启工作记忆。')
            try:
                s.book.confirm_task(a['task'],d.now())
            except ValueError:
                raise Blocked('请先核实并更新任务字段。')
            d.invalidate(s.label)
        elif op=='local':
            d.configure()
            self.pending=None
        elif op=='load':
            if self.testing:
                raise Blocked('自测不读密钥。')
            self.pending=settings()
            return dict(url=self.pending.url,model=self.pending.model)
        elif op=='discard':
            self.pending=None
        elif op=='config':
            if self.testing:
                raise Blocked('自测禁止联网。')
            config=self.pending if a['saved'] else Config(a['url'].strip(),a['model'].strip(),a['key'].strip()).check()
            if not config:
                raise Blocked('请重新读取配置。')
            self.pending=None
            d.configure(config)
        elif op=='preview':
            self.preview(a)
        elif op=='discardPlan':
            d.preview=None
        elif op=='trim':
            p=self.plan(a)
            if p.hits:
                d.omit(p,a['id'])
            else:
                item=p.items[a['index']]
                d.trim(p,lambda i:i.label!=item.label if a.get('source') else i is not item)
        elif op=='crop':
            self.crop(a)
        elif op in ('send','direct'):
            if not a.get('approved'):
                raise Blocked('需要主动发送。')
            if op=='direct':
                if d.preview or a.get('ticket')!=self.ticket() or d.job or d.paused:
                    raise Blocked('来源、配置或预览状态已变化，本次未发送。')
                self._ticket=None
                if a.get('hd'):
                    raise Blocked('局部高清请先选择裁切范围。')
                # Same immutable plan, permission, reservation and write checks as preview.
                p=self.preview(a)
                if p.denied:
                    raise Blocked('部分来源不可用，请核对剩余内容后确认。')
            else:
                p=self.plan(a)
                if p.question!=a['q'].strip():
                    raise Blocked('请核对本次提问与预览。')
            if self.testing and p.config:
                raise Blocked('自测禁止联网。')
            job=d.begin(p,approved=True,subset=bool(a.get('subset')))
            self.meta=(p.number,p.question,[dimensions(i) for i in p.items],p.config.model if p.config else '仅本地',
                       bool(p.config),job.t0)
            def execute():
                job.run()
                with d.lock:
                    if self.meta and self.meta[0]==p.number:
                        self.meta=(*self.meta[:-1],-max(1,round((time.perf_counter()-job.t0)*1000)))
            threading.Thread(target=execute,daemon=False).start()
        elif op=='cancel':
            d.invalidate()
            self.meta=None
        else:
            raise Blocked('操作不可用。')

    def evidence(self,p):
        return dict(number=p.number,q=p.question,kind=p.kind,denied=p.denied,tokens=p.tokens,size=p.size,
                    auto=p.auto_rev>=0,text=p.text,system=p.system if p.config else '',purpose=p.purpose,
                    context=bool(p.context),items=[dict(src=jpg(i.data),label=i.label,role=i.role,size=dimensions(i),
                    age=round((p.anchor-i.ms)/1000,1),why=i.reason,hd=i.hd) for i in p.items],
                    hits=[dict(id=h.id,label=h.label,line=h.line,why=h.reason,state=h.state,
                               age=(p.anchor-h.when)//1000) for h in p.hits])

    def snapshot(self,a):
        d=self.d
        now=d.now()
        d.expire_books()
        if not d.paused and time.monotonic()>=self.due:
            for s in d.sources.values():
                if s.target.demo:
                    if self.moves:
                        self.count=max(0,min(8,self.count+self.moves.pop(0)))
                    d.feed(s,scene(self.count,self.flash>0))
                    self.flash=max(0,self.flash-1)
                    self.due=time.monotonic()+.5
        self.selected=[k for k in self.selected if k in d.sources]
        if self.focus not in d.sources:
            self.focus=next(iter(d.sources),'')
        f=d.sources.get(self.focus)
        rows=[]
        for s in d.sources.values():
            ready=not d.paused and s.current is not None and now-s.seen<=2000
            rows.append(dict(label=s.label,epoch=s.epoch,name='合成牌桌' if s.target.demo else s.target.desktop_name or NAMES.get(s.target.cls,s.target.cls),
                         hwnd=s.target.hwnd,ready=ready,status='已暂停' if d.paused else s.status if not s.current or ready else '等待更新',
                         memory=s.minutes if s.minutes else 0 if s.memory else -1,safe=s.target.safe,localOption=s.target.local_session,localOnly=s.local_only,verified=bool(s.target.app),product=s.target.desktop_name,
                         policy=s.policy,selected=s.label in self.selected,demo=s.target.demo))
        state=dict(rows=rows,ticket=self.ticket(),focus=self.focus,paused=d.paused,online=d.mode,model=d.config.model if d.config else '',
                   url=d.config.url if d.config else '',busy=bool(d.job),screen=bool(d.monitor),preview=None,
                   frame=None,task=None,answer=None,debug=d.debug,usage=d.last_usage)
        if f and not d.paused and f.current and now-f.seen<=2000:
            fr=f.current
            screen=d.monitor and not f.target.demo
            group=[s for s in d.sources.values() if not s.target.demo and s.current and now-s.seen<=2000] if screen else [f]
            zoom=a.get('zoom') is True
            key=('full:' if zoom else '')+':'.join(f'{s.label}-{s.epoch}-{s.current.frame_id}' for s in group)+self.focus
            state['frame']=dict(id=key,width=d.monitor[2]-d.monitor[0] if screen else fr.width,
                                height=d.monitor[3]-d.monitor[1] if screen else fr.height,buffered=len(f.frames()) if f.memory else 0,ms=f.seen,updated=time.strftime('%H:%M:%S',time.localtime(time.time()-(now-f.seen)/1000)))
            if key!=a.get('frame'):
                if zoom and not screen:
                    state['frame']['src']=jpg(fr.jpeg_bytes)
                else:
                    with (v.screen_image(group,d.monitor,(1920,1200) if zoom else (840,510)) if screen else fr.decode_rgb()) as pic:
                        if zoom:
                            state['frame']['src']=jpg(v.encode_jpeg_bytes(pic,quality=89)[0])
                        else:
                            state['frame']['src']=thumb(pic)
        if f and f.book and not d.paused:
            book=f.book
            task=book.tasks.get(book.active)
            fields={k:book.events[i].value for k,i in task.fields.items() if book.events[i].validity=='有效'} if task else {}
            state['task']=dict(name=book.active,fields=fields,review=bool(task and task.review),count=len(book.events)+len(book.hints),
                auto=book.auto,ocr=book.ocr,scan=book.scan_state,summary=book.overview(now),
                hints=[dict(id=h.id,topic=h.topic,kind=h.kind,value=h.value,confirmed=h.confirmed,crop=h.crop,time=h.start)
                       for h in reversed(book.hints.values())])
            if a.get('drawer')=='memory':
                state['events']=[dict(id=e.id,task=e.task,kind=e.kind,value=e.value,valid=e.validity,
                     state=book.state(e,f),time=e.start,by=e.superseded_by,origin=e.provenance)
                     for e in reversed(book.events.values())]
        if d.preview:
            try:
                d.check(d.preview)
                p=d.preview
                state['preview']=self.evidence(p) if a.get('known')!=p.number else dict(number=p.number)
            except Blocked as err:
                d.preview=None
                state['notice']=str(err)
        answer=d.visible()
        if d.result and answer and self.meta:
            number,q,sizes,model,cloud,t0=self.meta
            if t0>0:
                elapsed=round((time.perf_counter()-t0)*1000)
                self.meta=(number,q,sizes,model,cloud,-max(1,elapsed))
            head,_,body=answer.partition('\n')
            state['answer']=dict(id=number,q=q,body=body,model=model,sizes=sizes,
                stale='过时' in head,ms=-self.meta[-1],usage=d.last_usage.split(' · ')[-1] if cloud and number in d.last_usage else '',
                noted=any(h.request==number for k in d.result.labels if d.sources[k].book for h in d.sources[k].book.hints.values()),
                scope=list(d.result.scope),keep=not d.result.hits and all(d.sources[k].memory for k in d.result.labels))
        if (not d.job and not d.result) or (d.job and d.job.cancelled.is_set()):
            self.meta=None
        b=d.budget.snapshot()
        c=b['channels'].get('ask',{})
        state['budget']=dict(calls=100-c.get('calls',0)-c.get('reserved_calls',0),
            tokens=200000-c.get('tokens',0)-c.get('reserved_tokens',0),images=80-d.images,
            actual=b['total_reported_tokens'],reserved=b['total_reserved_tokens'],estimate=b['total_estimated_tokens'],
            missing=b['total_unreported_calls'])
        if not self.log or self.log[-1][1]!=d.debug:
            self.log.append((now,d.debug))
        if a.get('drawer')=='settings':
            state['log']=list(self.log)
        return state

    def handle(self,a):
        with self.d.lock:
            try:
                extra=self.command(a)
                return dict(state=self.snapshot(a),extra=extra)
            except Blocked as e:
                return dict(error=str(e),state=self.snapshot(a))
            except Exception:
                self.d.pause(True)
                return dict(error='界面请求异常，已暂停。请检查选项后恢复。',state=self.snapshot({}))


def build(out):
    program=Path(os.environ['ProgramFiles'])
    lib=program/'Microsoft Office/root/Office16/ADDINS/Microsoft Power Query for Excel Integrated/bin'
    if os.getenv('AVA_WEBVIEW2_SDK'):
        lib=Path(os.environ['AVA_WEBVIEW2_SDK'])
    comp=Path(os.environ['WINDIR'])/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    dlls=[lib/('Microsoft.Web.WebView2.'+n+'.dll') for n in ('Core','WinForms')]
    if not all(x.is_file() for x in [comp,*dlls,lib/'WebView2Loader.dll']):
        raise RuntimeError('找不到 WebView2 x64 组件。请查看玻璃版使用说明。')
    exe=out/'AVA.Desktop.exe'
    subprocess.run([str(comp),'/nologo','/target:winexe','/platform:x64',*[f'/reference:{x}' for x in dlls],
                    f'/out:{exe}',str(UI/'Host.cs')],check=True,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    return [str(exe),str(lib),str(UI),str(out/'WebView')]

def main():
    test='--check' in sys.argv
    d=Desk()
    if test:
        (ROOT/'outputs').mkdir(exist_ok=True)
    started=queue.Queue()
    if not test:
        pump=threading.Thread(target=private_loop,args=(d,started),daemon=True)
        pump.start()
        watch=started.get(timeout=6)
    else:
        watch=None
    with tempfile.TemporaryDirectory(prefix='ava-ui-',ignore_cleanup_errors=True) as tmp:
        args=build(Path(tmp))
        if test:
            args.append(str(ROOT/'outputs'))
        host=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
        ui=Glass(d,host.pid,watch,test)
        if not test:
            threading.Thread(target=d.loop,daemon=True).start()
        passed=False
        try:
            for line in host.stdout:
                msg=json.loads(line)
                if test and msg['op']=='checked':
                    print('WebView2 self-check',msg.get('report'),flush=True)
                    passed=bool(msg.get('ok'))
                    break
                reply=ui.handle(msg)
                reply['test']=test
                host.stdin.write((json.dumps(reply,ensure_ascii=True,separators=(',',':'))+'\n').encode())
                host.stdin.flush()
        except (BrokenPipeError,OSError):
            pass
        finally:
            d.stop.set()
            d.reset_all()
            d.configure()
            if not test:
                pump.join(2)
            try:
                host.stdin.close()
            except OSError:
                pass
            host.stdout.close()
            try:
                host.wait(timeout=4)
            except subprocess.TimeoutExpired:
                host.terminate()
                host.wait()
        if host.returncode or test and not passed:
            raise RuntimeError('WebView2 没有正常完成启动或自测。')

if __name__=='__main__':
    try:
        main()
    except Exception:
        if sys.stderr is not None or '--check' in sys.argv:
            raise
        ct.windll.user32.MessageBoxW(None,'窗口已关闭。请检查 WebView2 Runtime 和 x64 组件，或使用旧界面入口。','AVA · 启动或运行失败',16)
        sys.exit(1)
