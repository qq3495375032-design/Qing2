"""Per-instance authorization, Win32 directed capture and one shared evidence pool."""
import ctypes as ct
from ctypes import wintypes as wt
from dataclasses import dataclass
from collections import deque
import hashlib
import numpy as np
import json
import os
from pathlib import Path
import threading
import time
import uuid

from PIL import Image, ImageDraw
import win_capture as win
from ava_target_lock import Win32TargetMutexLock
from ava_ring_buffer import (BoundedRingBuffer, FrameRecord, compute_grid_signature,
                             triple_lock_diff, encode_jpeg_bytes)
from observation import Index, Ref
from guard import Budget
from working import Ledger

DENY, ASK, SESSION = '禁止', '每次询问', '会话内允许'
# Only the explicitly opened, data-free diagnostics window can opt into self-observation.
SELF_WINDOWS=set()
NATIVE = {'UnityWndClass','UnrealWindow','SDL_app','GLFW30','LWJGL','Notepad',
          'MSPaintApp','Photo_Lightweight_Viewer','OpusApp','XLMAIN','PPTFrameClass'}
LIMIT = 16 * 1024 * 1024
u = win.user32
u.GetClassNameW.argtypes = [wt.HWND,wt.LPWSTR,ct.c_int]
u.GetWindowLongW.argtypes = [wt.HWND,ct.c_int]
u.GetWindowLongW.restype = wt.LONG
u.GetClientRect.argtypes = [wt.HWND,ct.POINTER(wt.RECT)]
u.ClientToScreen.argtypes = [wt.HWND,ct.POINTER(wt.POINT)]
k = win.kernel32
k.QueryFullProcessImageNameW.argtypes = [wt.HANDLE,wt.DWORD,wt.LPWSTR,ct.POINTER(wt.DWORD)]


class Blocked(Exception):
    """Only fixed, display-safe causes."""


@dataclass(frozen=True)
class Target:
    hwnd: int
    pid: int
    birth: int
    cls: str
    app: str = ''
    demo: bool = False
    desktop_name: str = ""

    @property
    def safe(self):
        return self.demo or self.cls in NATIVE

    @property
    def local_session(self):
        # This is a whole-window grant, never a promise of page identity.
        recognized=(self.desktop_name in ('Codex','Antigravity','Antigravity IDE')
                    and self.cls.casefold() in ('chrome_widgetwin_1','chrome_widgetwin_0'))
        return (not self.safe and self.hwnd>0 and self.pid>0 and self.birth>0
                and self.pid!=os.getpid() and bool(self.app) and bool(self.cls)
                and (recognized or not self.cls.casefold().startswith(('chrome_', 'mozillawindow', 'ieframe',
                        'internet explorer', 'applicationframewindow','windows.ui.core',
                        'webview','cef','progman','workerw','#32770','shell_','credential',
                        'cascadia_hosting_window_class','consolewindowclass','cabinetwclass'))))

    @property
    def key(self):
        return win.build_window_target_id(self.hwnd,self.pid,self.birth)


CODEX_FAMILY='openai.codex_2p2nqsd0c76g0'

def package_family(handle):
    buf=ct.create_unicode_buffer(256)
    size=wt.DWORD(len(buf))
    fn=k.GetPackageFamilyName
    fn.argtypes=[wt.HANDLE,ct.POINTER(wt.DWORD),wt.LPWSTR]
    fn.restype=wt.LONG
    return buf.value.casefold() if fn(handle,ct.byref(size),buf)==0 else ''

def desktop_product(path,family):
    # Never authorize on a title, window class alone, or executable basename alone.
    if family.casefold()==CODEX_FAMILY and path.name.casefold()=='codex.exe':
        return 'Codex'
    roots=[Path.home()/'AppData'/'Local'/'Programs']
    roots.extend(Path(os.environ[x]) for x in ('ProgramFiles','ProgramFiles(x86)') if os.environ.get(x))
    for product in ('Antigravity','Antigravity IDE'):
        if path.name.casefold()!=product.casefold()+'.exe':continue
        if any(path==base/product/(product+'.exe') for base in roots):return product
    return ''

def app_identity(pid):
    h=k.OpenProcess(0x1000,False,pid)
    if not h:return '',''
    try:
        name=ct.create_unicode_buffer(32768)
        n=wt.DWORD(len(name))
        family=package_family(h)
        got_path=k.QueryFullProcessImageNameW(h,0,name,ct.byref(n))
        if family==CODEX_FAMILY and (not got_path or Path(name.value).name.casefold()=='codex.exe'):
            # WindowsApps may deny stat(). Package identity is supplied by Windows.
            return hashlib.sha256(('msix|'+family).encode()).hexdigest(),'Codex'
        if not got_path:return '',''
        path=Path(name.value).resolve(strict=True)
        st=path.stat()
        if not st.st_ino:return '',''
        digest=hashlib.sha256(f'{str(path).casefold()}|{st.st_dev}|{st.st_ino}|{st.st_mtime_ns}|{st.st_size}'.encode()).hexdigest()
        return digest,desktop_product(path,family)
    except (OSError,ValueError,RuntimeError):
        return '',''
    finally:
        k.CloseHandle(h)

def identify(hwnd):
    identity = win.get_window_identity(hwnd)
    pid = identity['source_pid']
    birth = identity['source_process_create_time']
    cls = ct.create_unicode_buffer(256)
    if not pid or (pid==os.getpid() and hwnd not in SELF_WINDOWS) or not birth or not u.GetClassNameW(hwnd,cls,len(cls)):
        raise Blocked('应用自身或身份不可验证')
    digest,product=app_identity(pid) if pid!=os.getpid() else ('','')
    return Target(hwnd,pid,birth,cls.value,digest,desktop_name=product)


def choices():
    # Titles live only in the transient chooser, never the persisted preference store.
    out=[]
    for item in win.list_windows():
        if item['sensitive']:
            continue
        try:
            t=identify(item['hwnd'])
            if t.cls in ('Progman','WorkerW'):
                continue
            if (t.pid,t.birth)==(item['pid'],item['process_create_time']):
                layout(t,None)
                out.append((t,item['title']))
        except Blocked:
            continue
    return out


def monitors():
    rects=[]
    callback=ct.WINFUNCTYPE(wt.BOOL,wt.HANDLE,wt.HDC,ct.POINTER(wt.RECT),wt.LPARAM)
    @callback
    def add(handle,dc,ptr,param):
        r=ptr.contents
        rects.append((r.left,r.top,r.right,r.bottom))
        return True
    if not u.EnumDisplayMonitors(None,None,add,0):
        return []
    return rects


def intersect(a,b):
    x,y,r,d=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])
    return (x,y,r,d) if x<r and y<d else None


def relative(rect,origin):
    return tuple(v-origin[i%2] for i,v in enumerate(rect))


@dataclass(frozen=True)
class Layout:
    outer: tuple
    client: tuple
    covers: tuple = ()


def layout(t,monitor):
    h=t.hwnd
    if u.IsIconic(h):
        raise Blocked('窗口已最小化，请先恢复')
    if not u.IsWindowVisible(h):
        raise Blocked('窗口已隐藏，请重新显示')
    ct.set_last_error(0)
    ex=u.GetWindowLongW(h,-20)
    if not ex and ct.get_last_error():
        raise Blocked('无法核验窗口样式，已暂停')
    # WS_EX_NOREDIRECTIONBITMAP (0x00200000) is a rendering choice.
    # Keep independent transparency, DWM visibility and occlusion checks.
    WS_EX_LAYERED, WS_EX_TRANSPARENT = 0x80000, 0x20
    if ex & WS_EX_TRANSPARENT:
        raise Blocked('透明穿透窗口，已暂停')
    if ex & WS_EX_LAYERED:
        # Only uniform alpha=255, with no colour key or per-pixel alpha.
        alpha,flags=ct.c_ubyte(),wt.DWORD()
        if (not u.GetLayeredWindowAttributes(wt.HWND(h),None,ct.byref(alpha),ct.byref(flags))
                or flags.value!=2 or alpha.value!=255):
            raise Blocked('分层窗口透明度未知或非完全不透明，已暂停')
    cloaked=wt.DWORD()
    if ct.windll.dwmapi.DwmGetWindowAttribute(ct.c_void_p(h),14,ct.byref(cloaked),4)!=0:
        raise Blocked('无法核验系统窗口可见性')
    if cloaked.value:
        raise Blocked('系统隐藏了窗口，请切回它所在的桌面')
    valid,outer=win.try_get_window_rect(h)
    c=wt.RECT()
    p=wt.POINT()
    if not valid or not u.GetClientRect(h,ct.byref(c)) or not u.ClientToScreen(h,ct.byref(p)):
        raise Blocked('坐标未知')
    client=(p.x,p.y,p.x+c.right,p.y+c.bottom)
    if intersect(outer,client)!=client:
        raise Blocked('缩放或边界不一致')
    if (outer[2]-outer[0])*(outer[3]-outer[1])>34_000_000:
        raise Blocked('窗口过大，已暂停')
    if monitor is None:
        if not any(intersect(client,m) for m in monitors()):
            raise Blocked('已移出屏幕')
        return Layout(outer,client)
    if monitor not in monitors():
        raise Blocked('显示器已变化')
    region=intersect(client,monitor)
    if not region:
        raise Blocked('不在所选显示器')
    above=[]
    found=[]
    @win.WNDENUMPROC
    def visit(hwnd,_):
        if hwnd==h:
            found.append(True)
            return False
        if u.IsWindowVisible(hwnd) and not u.IsIconic(hwnd):
            ok,box=win.try_get_window_rect(hwnd)
            if not ok:
                return False
            cut=intersect(region,box)
            if cut:
                above.append(cut)
        return True
    u.EnumWindows(visit,0)
    if not found:
        raise Blocked('遮挡关系未知')
    return Layout(outer,region,tuple(above))


def clip(im,placement):
    r=placement.outer
    if im.size!=(r[2]-r[0],r[3]-r[1]):
        raise Blocked('缩放不一致，丢弃')
    crop=im.crop(relative(placement.client,r))
    mask=Image.new('1',crop.size,1)
    for rect in placement.covers:
        x,y,a,b=relative(rect,placement.client)
        ImageDraw.Draw(mask).rectangle((x,y,a-1,b-1),fill=0)
    if not mask.getbbox():
        raise Blocked('已完全遮挡')
    return Image.composite(crop,Image.new('RGB',crop.size),mask)


def title_digest(t):
    if identify(t.hwnd)!=t:
        raise Blocked('窗口实例已失效')
    ok,title=win.try_get_window_title(t.hwnd)
    if not ok or not title or win.is_sensitive_title(title)[0]:
        raise Blocked('敏感或未知标题')
    return hashlib.sha256(title.encode()).digest()


def capture(t,monitor,authorize):
    before=title_digest(t)
    pos=layout(t,monitor)
    im,title,status,meta=win.capture_target_with_identity(t.hwnd,allow_screen_fallback=False,
            expected_pid=t.pid,expected_process_create_time=t.birth,authorize_grab=authorize)
    if status!='ok' or im is None:
        if status=='hw_black_no_fallback':
            raise Blocked('窗口未返回图像，请恢复窗口后重试')
        if status=='window_black_frame':
            raise Blocked('窗口返回黑帧，请换普通非视频页面测试')
        if status in ('window_closed','window_recycled_mismatch','window_identity_unverifiable'):
            raise Blocked('窗口实例已失效')
        if status.startswith('privacy_blocked'):
            raise Blocked('隐私保护已阻止采集')
        if status=='title_window_mismatch':
            raise Blocked('窗口标题正在变化，等待稳定')
        raise Blocked('未取得窗口画面，正在重试')
    with im:
        if (meta.get('capture_target_id')!=t.key or meta.get('capture_mode')!='single_window'
                or hashlib.sha256(title.encode()).digest()!=before or title_digest(t)!=before
                or layout(t,monitor)!=pos):
            raise Blocked('采集期间身份或可见区域变化')
        region=clip(im,pos)
        if win._is_mostly_black(region):
            region.close()
            raise Blocked('可见区域接近全黑，请检查遮挡或切换普通页面')
        return region,before,pos


class Source:
    settle_ms=1500
    max_coalesce_wait_ms=5000

    def __init__(self,target,number,memory,policy,token=None):
        self.target=target
        self.label=f'W{number}'
        self.token=token
        self.policy=policy
        self.local_only=False
        self.history_safe=target.safe
        self.minutes=0
        self.session=""
        self.memory=memory and target.safe
        self.epoch=0
        self.reset('等待采集')

    def reset(self,status):
        if self.local_only:
            self.local_only=False
            self.memory=False
            self.history_safe=False
            self.minutes=0
        prior=getattr(self,'book',None)
        if getattr(prior,'cancel_scan',None):prior.cancel_scan.set()
        self.epoch+=1
        self.book=Ledger((self.session,self.label,self.target.key,self.epoch,'demo' if self.target.demo else 'window'),self.minutes) if self.minutes and self.memory else None
        self.status=status
        self.index=Index()
        self.ring=BoundedRingBuffer(max_frames=24,max_bytes=LIMIT)
        self.current=None
        self.stamp=None
        self.pos=None
        self.masks={}
        self.version=0
        self.seen=-1

    def valid(self,ref):
        f=self.ring.get(ref.key)
        return f is not None and Ref.read(f)==ref and f.privacy_epoch==self.epoch

    def frames(self):
        if self.memory:
            return list(self.ring._frames)
        return [self.current] if self.current else []


class Hub:
    def __init__(self,clock=time.monotonic,provider=capture):
        self.lock=threading.RLock()
        self.clock=clock
        self.origin=clock()
        self.provider=provider
        self.sources={}
        self.next_id=0
        self.seq=0
        self.monitor=None
        self.paused=False
        self.owner=uuid.uuid4().hex
        self.budget=Budget(clock)
        self.packets=deque()
        self.images=0
        self.mode=False
        self.config=None
        self.preview=None
        self.job=None
        self.result=None
        self.debug='离线 · 自动云分析关闭'
        self.stop=threading.Event()

    def now(self):
        return int((self.clock()-self.origin)*1000)

    def invalidate(self,label=None):
        if self.preview and (label is None or label in self.preview.labels):
            self.preview=None
        if self.result and (label is None or label in self.result.labels):
            self.result=None
        if self.job and (label is None or label in self.job.plan.labels):
            self.job.cancel()
        self.debug='范围变化 · 已清理相关证据'

    def grant(self,t,memory=False,policy=DENY):
        with self.lock:
            if t.pid==os.getpid() and (t.hwnd not in SELF_WINDOWS or memory or policy!=DENY):
                raise Blocked('AVA 仅允许独立状态窗本地观察，不记忆、不外发')
            if policy not in (DENY,ASK,SESSION) or (not t.demo and not t.hwnd):
                raise Blocked('授权无效')
            if not t.demo and self.provider is capture:
                title_digest(t)
            prior=next((s for s in self.sources.values() if s.target.hwnd==t.hwnd),None)
            if prior and prior.target!=t:
                self.remove(prior.label)
                raise Blocked('窗口已更换，请刷新后重新授权')
            if prior:
                self.invalidate(prior.label)
                prior.memory=bool(memory and t.safe)
                prior.minutes=0
                prior.reset('授权变化')
                prior.policy=policy
                return prior
            if len(self.sources)>=24:
                raise Blocked('已达 24 来源总限额')
            token=None
            if not t.demo:
                ok,_,token=Win32TargetMutexLock.acquire(t.key,self.owner)
                if not ok:
                    raise Blocked('目标已锁定')
            self.next_id+=1
            s=Source(t,self.next_id,memory,policy,token)
            s.session=self.owner
            self.sources[s.label]=s
            return s

    def open_local_session(self,label,epoch,minutes,consent):
        with self.lock:
            s=self.sources.get(label)
            if (not s or consent is not True or s.epoch!=epoch or self.paused or self.job
                    or not s.target.local_session or s.local_only or type(minutes) is not int
                    or minutes not in (5,15,30) or not s.current or not s.stamp or self.now()-s.seen>2000):
                raise Blocked('请核实当前窗口，等待画面稳定，再明确授权本次窗口记忆')
            stamp=s.stamp
            if self.provider is capture:
                try:
                    if title_digest(s.target)!=stamp:raise Blocked('窗口发生变化')
                except Blocked:
                    self.boundary(label,'窗口已变化，取消授权')
                    raise
            self.invalidate(label)
            s.reset('本机窗口记忆，等待新画面')
            s.policy=DENY
            s.local_only=True
            s.history_safe=True
            s.memory=True
            s.minutes=minutes
            s.stamp=stamp
            s.book=Ledger((s.session,s.label,s.target.key,s.epoch,'window-local'),minutes)

    def remove(self,label):
        with self.lock:
            s=self.sources.pop(label,None)
            if s:
                self.invalidate(label)
                s.reset('已撤权')
                if s.token:
                    s.token.release(self.owner)

    def reset_all(self):
        with self.lock:
            self.invalidate()
            for key in list(self.sources):
                self.remove(key)

    def pause(self,value):
        with self.lock:
            self.paused=value
            self.invalidate()
            for s in self.sources.values():
                s.reset('已暂停' if value else '等待采集')

    def view(self,monitor):
        with self.lock:
            if monitor!=self.monitor:
                self.monitor=monitor
                self.pause(self.paused)

    def boundary(self,label,reason):
        with self.lock:
            s=self.sources.get(label)
            if s:
                self.invalidate(label)
                s.reset(reason)

    def sample(self,s):
        with self.lock:
            if self.paused or self.sources.get(s.label) is not s or s.target.demo:
                return
            epoch=s.epoch
            screen=self.monitor
        try:
            def authorized():
                with self.lock:
                    return not self.paused and self.sources.get(s.label) is s and epoch==s.epoch
            front=False
            if self.provider is capture:
                front=win.user32.GetForegroundWindow()==s.target.hwnd
                im,stamp,pos=capture(s.target,screen,authorized)
            else:
                im,stamp,pos=self.provider(s.target,screen)
            with im:
                self.feed(s,im,stamp,pos,epoch,front and win.user32.GetForegroundWindow()==s.target.hwnd)
            if self.provider is capture:
                with self.lock:
                    if s.epoch==epoch and s.book and s.book.ocr:
                        from local_text import schedule
                        def valid():
                            return win.user32.GetForegroundWindow()==s.target.hwnd and title_digest(s.target)==s.stamp
                        schedule(self,s,self.now(),valid)
        except Exception as exc:
            with self.lock:
                if self.sources.get(s.label) is not s or epoch!=s.epoch:
                    return
                if isinstance(exc,Blocked) and str(exc) in ('窗口实例已失效','应用自身或身份不可验证'):
                    self.remove(s.label)
                    self.debug='窗口已关闭或身份失效，已撤权'
                else:
                    self.boundary(s.label,str(exc) if isinstance(exc,Blocked) else '采集异常，已暂停显示')

    def loop(self):
        while not self.stop.is_set():
            start=self.clock()
            with self.lock:
                active=list(self.sources.values())
            for s in active:
                self.sample(s)
            self.stop.wait(max(.05,.5-(self.clock()-start)))

    def feed(self,s,im,stamp=b'demo',pos=None,epoch=None,front=False):
        # No raw desktop frame ever enters this function.
        with self.lock:
            if self.paused or self.sources.get(s.label) is not s:
                return
            epoch=s.epoch if epoch is None else epoch
            if epoch!=s.epoch:
                return
            t=self.now()
        sig=compute_grid_signature(im)
        data,size=encode_jpeg_bytes(im,quality=91,max_width=2560)
        with self.lock:
            if self.paused or self.sources.get(s.label) is not s or epoch!=s.epoch:
                return
            if s.stamp is not None and s.stamp!=stamp:
                self.boundary(s.label,'上下文变化')
            old=s.current
            changed=False
            if old:
                g,p,v=triple_lock_diff(sig,old.signature)
                changed=g>.004 or p>.015 or v>.08
            if s.book:
                zones=0
                if changed and (front or s.target.demo):
                    grid=np.abs(sig-old.signature).reshape(10,8,16,8,3).mean((1,3,4))
                    for y,x in zip(*np.nonzero(grid>.015)):
                        zones|=1<<(3*(int(y)*3//10)+int(x)*3//16)
                s.book.tick(t,front or s.target.demo,changed,zones)
            s.pos,s.stamp,s.seen=pos,stamp,t
            s.status='观察中' if not pos or not pos.covers else '部分遮挡'
            if changed:
                s.version+=1
            if old and not changed and t-old.timestamp_ms<1500 and s.memory:
                if s.memory:
                    s.index.observe(Ref.read(old),t,False,s)
                return
            self.seq+=1
            f=FrameRecord(f'{s.label}-{self.seq}',self.seq,t,'',*size,data,sig,
                hashlib.sha256(data).hexdigest(),len(data)+sig.nbytes,session_id=self.owner,
                window_id=s.label,target_generation=s.epoch,privacy_epoch=s.epoch,
                context_epoch=s.epoch,capture_target_id=s.target.key)
            if not s.memory:
                s.current=None
                s.masks.clear()
            while True:
                pool=[(x,y) for x in self.sources.values() for y in x.frames()]
                if len(pool)<24 and sum(y.total_retained_bytes() for _,y in pool)+f.approx_bytes<=LIMIT:
                    break
                if not pool:
                    self.boundary(s.label,'帧超过总限额')
                    return
                src,victim=min(pool,key=lambda pair:pair[1].frame_index)
                if src.memory:
                    src.ring._drop_sliding(victim)
                src.masks.pop(victim.frame_id,None)
                if src.current is victim:
                    src.status='缓存不足，等待新帧'
                    src.current=None
                    src.index.interrupt('EXPIRED',t)
            if s.memory:
                if not s.ring.push(f):
                    self.boundary(s.label,'无法保留帧')
                    return
                s.index.observe(Ref.read(f),t,changed,s)
            s.current=f
            if s.book:
                s.book.observe(t,f.frame_id,changed)
            s.masks[f.frame_id]=bool(pos and pos.covers)


class Preferences:
    """Suggestions only. Never persist a grant, HWND, title, path or credential."""
    def __init__(self,path):
        self.path=Path(path)

    def load(self):
        try:
            data=json.loads(self.path.read_text('utf8'))
            return data if isinstance(data,dict) else {}
        except (OSError,ValueError):
            return {}

    def save(self,t,memory,policy):
        if not t.app or t.demo:
            raise Blocked('应用身份未核实，只允许本次')
        data=self.load()
        data[t.app]=[bool(memory and t.safe),policy]
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.path.write_text(json.dumps(data),'utf8')


def screen_image(sources,monitor,wh):
    """Paint only authorized, already cropped frames. Never used as request input."""
    w,h=wh
    ratio=min(w/(monitor[2]-monitor[0]),h/(monitor[3]-monitor[1]))
    out=Image.new('RGB',(w,h),'#172e38')
    for s in sources:
        if not s.current or not s.pos or s.target.demo:
            continue
        r=relative(s.pos.client,monitor)
        x,y,a,b=[round(v*ratio) for v in r]
        if a<=x or b<=y:
            continue
        mask=Image.new('1',(a-x,b-y),1)
        for cover in s.pos.covers:
            box=relative(cover,s.pos.client)
            ImageDraw.Draw(mask).rectangle(tuple(round(v*ratio) for v in box),fill=0)
        with s.current.decode_rgb() as pic:
            out.paste(pic.resize(mask.size),(x,y),mask)
    return out


class BoundaryWatch:
    """Window lifecycle events only. Out-of-context callback lives on the Tk thread."""
    def __init__(self,desk):
        callback=ct.WINFUNCTYPE(None,wt.HANDLE,wt.DWORD,wt.HWND,wt.LONG,wt.LONG,wt.DWORD,wt.DWORD)
        u.SetWinEventHook.restype=wt.HANDLE
        u.SetWinEventHook.argtypes=[wt.DWORD,wt.DWORD,wt.HANDLE,callback,wt.DWORD,wt.DWORD,wt.DWORD]
        u.UnhookWinEvent.argtypes=[wt.HANDLE]
        self.serial={}
        @callback
        def notify(hook,event,hwnd,obj,child,thread,ms):
            if obj!=0 or child!=0 or not hwnd:
                return
            with desk.lock:
                if event==0x8001 and hwnd in self.serial:
                    self.serial[hwnd]+=1
                for s in list(desk.sources.values()):
                    if s.target.hwnd==hwnd:
                        if event==0x8001:
                            desk.remove(s.label)
                        else:
                            desk.boundary(s.label,'标题变化，旧上下文已清空')
        self.callback=notify
        self.handles=[u.SetWinEventHook(code,code,None,notify,0,0,2) for code in (0x8001,0x800C)]

    def close(self):
        for hook in self.handles:
            if hook:
                u.UnhookWinEvent(hook)
