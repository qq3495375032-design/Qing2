"""AVA 5.14.3. Importing or opening the application does not capture or load credentials."""
import ctypes
import working
import io
import os
import sys
import traceback
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image,ImageTk,ImageDraw

from experience import scene
from request_flow import Desk,Config,settings,SYSTEM,KINDS,route
from vision import (SELF_WINDOWS,ASK,DENY,SESSION,Target,Blocked,Preferences,BoundaryWatch,
                    choices,monitors,screen_image,identify,title_digest)

DEMO=Target(-1,0,0,'演示牌桌',demo=True)
CLOUD='真实模型问答'
LOCAL='离线回放'


def button(parent,text,command,accent=False):
    b=ttk.Button(parent,text=text,command=command,width=-1,style='Go.TButton' if accent else 'TButton')
    b.pack(side='left',padx=2,pady=2)
    return b


def row(parent):
    f=ttk.Frame(parent)
    f.pack(fill='x',pady=3)
    return f


def box(parent,text):
    f=ttk.LabelFrame(parent,text=text,padding=7)
    f.pack(fill='x',pady=3)
    return f


def combo(parent,var,values,width=13):
    c=ttk.Combobox(parent,state='readonly',textvariable=var,values=values,width=width)
    c.pack(side='left',padx=3)
    return c


def image(label,pic,size):
    pic.thumbnail(size)
    photo=ImageTk.PhotoImage(pic)
    label.configure(image=photo)
    label.image=photo


class Permissions:
    def __init__(self,app):
        self.a=app
        self.d=app.d
        self.win=tk.Toplevel(app.root)
        self.win.title('选择要观察的窗口')
        self.win.transient(app.root)
        self.win.bind('<Escape>',lambda e:self.close())
        f=ttk.Frame(self.win,padding=12)
        f.pack(fill='both',expand=True)
        line=row(f)
        ttk.Label(line,text='选择要观察的窗口',font=('Microsoft YaHei UI',14,'bold')).pack(side='left',padx=4)
        button(line,'刷新列表',self.refresh)
        self.search=tk.StringVar()
        ttk.Label(line,text='筛选').pack(side='left',padx=(12,4))
        ttk.Entry(line,textvariable=self.search,width=22).pack(side='left')
        self.search.trace_add('write',self.filter)
        self.extra=ttk.Frame(f)
        line=row(self.extra)
        button(line,'打开 AVA 状态窗',self.open_status)
        self.view=tk.StringVar(value='独立窗口视图')
        self.displays=monitors() if app.dpi else []
        self.names=['独立窗口视图']+[f'授权窗口全屏视图 · 屏幕 {i+1}  {r}' for i,r in enumerate(self.displays)]
        if self.d.monitor in self.displays:
            self.view.set(self.names[1+self.displays.index(self.d.monitor)])
        combo(line,self.view,self.names,47).bind('<<ComboboxSelected>>',self.set_view)
        self.scope_hint=ttk.Label(f)
        self.scope_hint.pack(anchor='w')
        self.update_hint()
        ttk.Label(f,text='点击窗口名称即可选中，可多选。只有点击下方开始按钮后，才会采集新窗口。').pack(anchor='w')
        table=ttk.Frame(f)
        table.pack(fill='both',expand=True,pady=5)
        bar=ttk.Scrollbar(table)
        bar.pack(side='right',fill='y')
        self.tree=ttk.Treeview(table,yscrollcommand=bar.set,selectmode='none',columns=('select','name','status','memo','out'),show='headings',height=10)
        for c,label,w in zip(self.tree['columns'],('选择','实例 / 临时标题','状态','记忆','模型外发'),(55,350,163,65,109)):
            self.tree.heading(c,text=label)
            self.tree.column(c,width=w,stretch=False)
        bar.config(command=self.tree.yview)
        self.tree.pack(fill='both',expand=True)
        self.tree.tag_configure('chosen',background='#ccefe6',foreground='#073f35')
        self.tree.bind('<Button-1>',self.pick)
        self.on=tk.BooleanVar()
        self.mem=tk.BooleanVar()
        self.remember=tk.BooleanVar()
        self.policy=tk.StringVar(value=DENY)
        self.appwide=tk.BooleanVar()
        line=row(f)
        self.memo=ttk.Checkbutton(line,text='记住刚才的画面（可追问）',variable=self.mem)
        self.memo.pack(side='left',padx=4)
        ttk.Label(line,text='外发').pack(side='left')
        combo(line,self.policy,(DENY,ASK,SESSION))
        button(line,'更多设置…',self.toggle_extra)
        line=row(self.extra)
        ttk.Checkbutton(line,text='整个应用（仅列出的实例）',variable=self.appwide).pack(side='left')
        ttk.Checkbutton(line,text='记住应用偏好',variable=self.remember).pack(side='left')
        button(line,'载入偏好',self.load)
        ttk.Label(self.extra,text='默认仅本次。偏好需手动载入再授权。新窗口不继承。浏览器与未知宿主只允许指定窗口当前图。').pack(anchor='w')
        self.tip=tk.StringVar()
        self.tip_label=ttk.Label(f,textvariable=self.tip,wraplength=730,foreground='#8e4924')
        self.tip_label.pack(anchor='w',pady=5)
        line=row(f)
        self.start=button(line,'开始实时观察',self.apply,True)
        self.start.configure(state='disabled')
        button(line,'停止观察所选窗口',self.revoke)
        button(line,'关闭',self.close)
        self.win.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh()
        self.update()

    def toggle_extra(self):
        if self.extra.winfo_manager():
            self.extra.pack_forget()
            self.appwide.set(False)
            self.remember.set(False)
        else:
            self.extra.pack(fill='x',before=self.tip_label)

    def update_hint(self):
        self.scope_hint.config(text=('独立窗口视图 · 可能显示被其他窗口遮住的内容。' if self.d.monitor is None
                              else self.view.get()+' · 只显示可见部分。'))

    def open_status(self):
        self.a.open_status()
        self.refresh()
        self.tip.set('AVA 状态窗只能勾选本地观察，记忆和外发必须关闭。主界面和配置窗口不可采集。')

    def set_view(self,*_):
        i=self.names.index(self.view.get())
        self.d.view(self.displays[i-1] if i else None)
        self.update_hint()
        self.a.clear()

    def active(self,t):
        return next((s for s in self.d.sources.values() if s.target==t),None)

    def refresh(self):
        self.checked=set()
        self.on.set(False)
        self.start.configure(state='disabled',text='开始实时观察')
        self.mem.set(False)
        self.policy.set(DENY)
        self.appwide.set(False)
        self.remember.set(False)
        self.tree.delete(*getattr(self,'targets',{}))
        self.targets={}
        self.a.watch.serial.clear()
        for i,(t,title) in enumerate(choices()):
            key=str(i)
            self.a.watch.serial[t.hwnd]=0
            self.targets[key]=t
            self.tree.insert('','end',iid=key,values=('□',f'{t.hwnd} · {title[:45]}','','',''))
        self.filter()
        self.tip.set('默认仅在本机看当前画面，不上传。' if self.targets else
                     '没有可选窗口。请将目标窗口从最小化恢复，打开普通非敏感页面，再点刷新列表。')

    def filter(self,*_):
        text=self.search.get().strip().casefold()
        for key in self.targets:
            if text in self.tree.set(key,'name').casefold():
                self.tree.move(key,'','end')
            else:
                self.tree.detach(key)
                self.checked.discard(key)
        self.mark()

    def mark(self):
        for key in self.targets:
            chosen=key in self.checked
            self.tree.item(key,tags=('chosen',) if chosen else ())
            self.tree.set(key,'select','☑' if chosen else '□')
        self.on.set(bool(self.checked))
        n=len(self.checked)
        self.start.config(text=f'开始实时观察（{n} 个窗口）' if n else '开始实时观察',
                          state='normal' if n else 'disabled')
        selected=[self.targets[k] for k in self.checked]
        can_mem=any(t.safe for t in selected)
        self.memo.config(state='normal' if can_mem else 'disabled')
        if not can_mem:
            self.mem.set(False)
        if not selected:
            self.tip.set('请点窗口名称选中要观察的窗口。')
        elif any(not t.safe for t in selected):
            self.tip.set('可用当前图提问。浏览器和未知窗口不保留历史图。授权包括后续页面，无法限定标签页。')
        else:
            self.tip.set('想问“刚才发生了什么”，请勾选“记住刚才的画面”。不需要联网就能开始观察。')

    def update(self):
        if not self.win.winfo_exists():
            return
        with self.d.lock:
            for key,t in self.targets.items():
                s=self.active(t)
                self.tree.set(key,'select','☑' if key in self.checked else '□')
                self.tree.set(key,'status',s.label+' '+s.status if s else '未观察')
                self.tree.set(key,'memo','开' if s and s.memory else '关' if t.safe else '仅当前')
                self.tree.set(key,'out',s.policy if s else DENY)
        self.timer=self.win.after(400,self.update)

    def pick(self,e):
        key=self.tree.identify_row(e.y)
        if not key:
            return
        if not self.checked:
            existing=self.active(self.targets[key])
            self.mem.set(bool(existing and existing.memory))
            self.policy.set(existing.policy if existing else DENY)
        elif key not in self.checked:
            self.policy.set(DENY)
        self.checked.symmetric_difference_update({key})
        self.mark()
        return 'break'

    def load(self):
        if len(self.checked)!=1:
            self.tip.set('请只勾选一个应用实例')
            return
        t=self.targets[next(iter(self.checked))]
        pref=self.a.prefs.load().get(t.app)
        if not t.app or not isinstance(pref,list) or len(pref)!=2 or pref[1] not in (DENY,ASK,SESSION):
            self.tip.set('未找到可信偏好')
            return
        self.mem.set(bool(pref[0] and t.safe))
        self.policy.set(pref[1])
        self.tip.set('偏好已载入，请核对后点开始实时观察。')

    def revoke(self):
        for key in self.checked:
            s=self.active(self.targets[key])
            if s:
                self.d.remove(s.label)
        self.a.clear()
        self.refresh()

    def apply(self):
        targets=[t for x,t in self.targets.items() if x in self.checked]
        if not targets:
            self.tip.set('请先勾选窗口')
            return
        if self.d.paused and self.d.sources:
            self.tip.set('观察已暂停，请关闭此面板，在主界面恢复采集后再添加窗口。')
            return
        if not all(self.a.watch.handles):
            self.tip.set('系统窗口事件监听不可用，未开始采集')
            return
        if self.appwide.get():
            if not all(t.safe and t.app for t in targets):
                self.tip.set('浏览器、未知宿主及身份不足的应用只能逐窗口授权')
                return
            targets=[t for t in self.targets.values() if t.safe and any(x.app==t.app for x in targets)]
        if self.remember.get() and any(not t.app for t in targets):
            self.tip.set('部分应用身份不足，请取消记住偏好')
            return
        note='本次将观察以下 HWND，后续新窗口不自动加入。\n'+', '.join(str(t.hwnd) for t in targets)
        note+=f'\n短期记忆：{"开" if self.mem.get() else "关"}    模型外发：{self.policy.get()}'
        if any(not t.safe for t in targets):
            note+='\n浏览器或未知宿主只看当前帧。授权包括此窗口后续页面，无法按标签页、网址或聊天对象限制。'
        if self.d.monitor is None:
            note+='\n独立窗口可能包含被其他窗口遮住的内容。'
        if (self.policy.get()!=DENY or self.appwide.get() or self.remember.get() or any(self.active(t) for t in targets)) and not messagebox.askokcancel('确认观察范围',note,parent=self.win):
            return
        added=[]
        try:
            for t in targets:
                if self.a.watch.serial.get(t.hwnd)!=0 or identify(t.hwnd)!=t:
                    raise Blocked('窗口变化，请刷新后重新选择')
            for t in targets:
                added.append(self.d.grant(t,self.mem.get(),self.policy.get()))
                if self.remember.get():
                    self.a.prefs.save(t,self.mem.get(),self.policy.get())
        except (OSError,Blocked) as exc:
            if added:
                self.a.activate(added)
            reason=str(exc) if isinstance(exc,Blocked) else '偏好保存失败，检查已授权列表'
            if reason=='目标已锁定':
                reason='这个窗口已被另一个 AVA 占用。请先停止旧版观察，再试一次。'
            self.tip.set((f'已授权 {len(added)} 个窗口。' if added else '')+reason)
            return
        self.a.activate(added)
        self.close()

    def close(self):
        self.win.after_cancel(self.timer)
        self.a.watch.serial.clear()
        self.targets.clear()
        self.a.permissions=None
        self.win.destroy()


class BookPanel:
    tiers={'仅观察':-1,'瞬时记忆':0,'工作记忆 5 分钟':5,'工作记忆 15 分钟':15,'工作记忆 30 分钟':30}

    def __init__(self,app,s):
        self.app,self.s,self.epoch=app,s,s.epoch
        w=self.win=tk.Toplevel(app.root)
        w.title(f'{s.label}  ·  会话工作记忆')
        w.protocol('WM_DELETE_WINDOW',self.close)
        f=ttk.Frame(w,padding=14)
        f.pack(fill='both',expand=True)
        bar=row(f)
        self.tier=tk.StringVar(value=next(k for k,v in self.tiers.items() if v==(s.minutes if s.memory else -1)))
        combo(bar,self.tier,tuple(self.tiers),20)
        button(bar,'应用并清除旧记录',self.apply,True)
        ttk.Label(bar,text='外发权限保持 '+s.policy).pack(side='left',padx=10)
        ttk.Label(f,text='工作记忆只在本次会话有效。先选择时限并应用，再填写任务。画面变化会自动记录，不自动识字。').pack(anchor='w')
        bar=row(f)
        self.task=tk.StringVar(value=s.book.active if s.book else '')
        self.kind=tk.StringVar(value='进度')
        self.value=tk.StringVar()
        ttk.Label(bar,text='任务名').pack(side='left')
        ttk.Entry(bar,textvariable=self.task,width=18).pack(side='left')
        combo(bar,self.kind,working.TYPES,8)
        ttk.Entry(bar,textvariable=self.value,width=40).pack(side='left',fill='x',expand=True)
        bar=row(f)
        button(bar,'新增记录',self.add,True)
        button(bar,'纠正选中记录',lambda:self.add(True))
        button(bar,'按选中记录推断',lambda:self.add(False,True))
        button(bar,'复核并继续此任务',self.confirm)
        button(bar,'关闭面板',self.close)
        ttk.Label(f,text='数值现在变了请新增。过去记错才用纠正，需保持任务名和字段一致。选中一条可载入任务名和字段。').pack(anchor='w')
        self.rows=ttk.Treeview(f,columns=('id','when','task','kind','value','state'),show='headings',height=11,selectmode='browse')
        for col,title,width in zip(self.rows['columns'],('ID','会话秒','任务','字段','内容','状态'),(45,62,110,58,245,185)):
            self.rows.heading(col,text=title)
            self.rows.column(col,width=width)
        scroll=ttk.Scrollbar(f,command=self.rows.yview)
        scroll.pack(side='right',fill='y')
        self.rows.config(yscrollcommand=scroll.set)
        self.rows.pack(fill='both',expand=True)
        self.rows.bind('<ButtonRelease-1>',self.select)
        self.info=tk.StringVar(value='示例：工程力学 / 待办 / 第二题符号。返回主界面问“那第二题呢”。')
        ttk.Label(f,textvariable=self.info,wraplength=720).pack(anchor='w')

    def select(self,event):
        key=self.rows.identify_row(event.y)
        if key:
            self.task.set(self.rows.set(key,'task'))
            self.kind.set(self.rows.set(key,'kind'))

    def apply(self):
        try:
            with self.app.d.lock:
                if self.s.epoch!=self.epoch:
                    self.close()
                    return
                self.app.d.tier(self.s.label,self.tiers[self.tier.get()])
                self.epoch=self.s.epoch
                self.task.set('')
                self.value.set('')
                self.app.clear()
                self.refresh()
                self.info.set('已应用。请等新画面出现再新增记录。')
        except Blocked as ex:
            self.info.set(str(ex))

    def confirm(self):
        with self.app.d.lock:
            if not self.s.book or self.s.epoch!=self.epoch:
                self.info.set('尚未开启工作记忆')
                return
            try:
                self.s.book.confirm_task(self.task.get().strip(),self.app.d.now())
                self.app.d.invalidate(self.s.label)
                self.info.set('已选择并复核此任务，原字段到期时间不变。')
            except ValueError as ex:
                self.info.set(str(ex))

    def add(self,correct=False,infer=False):
        keys=self.rows.selection()
        if (correct or infer) and not keys:
            self.info.set('请先选中对应的原记录。')
            return
        try:
            self.app.d.note_event(self.s.label,self.epoch,self.task.get(),'推断' if infer else self.kind.get(),
                                  self.value.get(),int(keys[0]) if correct else 0,(int(keys[0]),) if infer else ())
            self.value.set('')
            self.info.set('已纠正。有关推断和任务待复核，请核对后重新确认任务。' if correct else '已记录。')
            self.refresh()
        except Blocked as ex:
            self.info.set(str(ex))

    def refresh(self):
        s=self.s
        if s.epoch!=self.epoch or self.app.d.sources.get(s.label) is not s:
            self.close()
            return
        book=s.book
        keys={str(k) for k in book.events} if book else set()
        for key in set(self.rows.get_children())-keys:
            self.rows.delete(key)
        if book:
            for e in book.events.values():
                key=str(e.id)
                state=e.validity+(f' → #{e.superseded_by}' if e.superseded_by else '')
                state+=' · '+('有原图' if s.ring.get(e.frame) else '原图已过期')
                vals=(key,e.start//1000,e.task,e.kind,e.value,state)
                if not self.rows.exists(key):
                    self.rows.insert('',0,iid=key,values=vals)
                elif self.rows.set(key,'state')!=state:
                    self.rows.set(key,'state',state)

    def close(self):
        self.win.destroy()
        self.app.notebook=None


class Studio:
    def __init__(self,root,desk=None,testing=False):
        self.root=root
        root.tk.call('tk','scaling',min(1.55,float(root.tk.call('tk','scaling'))))
        self.d=desk or Desk()
        self.permissions=None
        self.notebook=None
        self.purpose=tk.StringVar(value='自动识别')
        self.diagnostics=None
        self.watch=None if testing else BoundaryWatch(self.d)
        self.prefs=Preferences(Path(os.environ.get('LOCALAPPDATA','.'))/'AVA-5143'/'preferences.json')
        self.dpi=False
        self.mode=tk.StringVar(value=LOCAL)
        self.kind=tk.StringVar(value='自动')
        self.link=tk.StringVar(value='自动追问')
        self.status=tk.StringVar()
        self.service=tk.StringVar()
        self.remaining=tk.StringVar()
        self.note=tk.StringVar()
        self.debug=tk.StringVar()
        self.q=tk.StringVar(value='刚才发生了什么')
        self.hd=tk.BooleanVar()
        self.steps=[]
        self.count=5
        self.popup=0
        self.due=0
        self.shown=None
        self.selection=set()
        self.inspect=None
        self.last=''
        self.last_preview_error=''
        self.timer=None
        root.title('AVA  5.14.3   /   实时观察 · 会话工作记忆')
        root.geometry(f'{min(1300,root.winfo_screenwidth()-45)}x{min(895,root.winfo_screenheight()-85)}')
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.build()
        for var in (self.q,self.kind,self.hd,self.link,self.purpose):
            var.trace_add('write',self.edit)
        if not testing:
            threading.Thread(target=self.d.loop,daemon=True).start()
        self.tick()

    def build(self):
        style=ttk.Style()
        style.theme_use('clam')
        style.configure('.',font=('Microsoft YaHei UI',10),background='#eff4f4',foreground='#153943')
        style.configure('TButton',padding=(6,4),background='#ffffff')
        style.configure('Go.TButton',background='#176c62',foreground='white')
        style.map('Go.TButton',background=[('active','#14574f'),('disabled','#829393')])
        style.configure('Treeview',rowheight=28,background='white',fieldbackground='white')
        header=tk.Frame(self.root,bg='#113743',padx=12,pady=8)
        header.pack(fill='x')
        tk.Label(header,text='AVA   /   观察台',fg='white',bg='#113743',font=('Microsoft YaHei UI',14,'bold')).pack(side='left',padx=8)
        self.start_btn=button(header,'开始实时观察',self.manage,True)
        button(header,'观察范围与权限',self.manage)
        self.pause_btn=button(header,'一键暂停',self.pause)
        self.stop_btn=button(header,'停止观察并清空',self.reset)
        tk.Label(header,textvariable=self.status,bg='#113743',fg='#b2f0df').pack(side='right',padx=8)
        self.welcome=tk.Frame(self.root,bg='#eff4f4')
        center=tk.Frame(self.welcome,bg='#eff4f4')
        center.place(relx=.5,rely=.45,anchor='center')
        tk.Label(center,text='想让 AVA 看哪个窗口？',font=('Microsoft YaHei UI',23,'bold'),
                 bg='#eff4f4',fg='#113743').pack(pady=10)
        tk.Label(center,text='选择一个游戏、浏览器或软件窗口，实时画面就会出现在这里。\n默认只在本机观察，不上传画面，不调用模型。',
                 font=('Microsoft YaHei UI',11),bg='#eff4f4',fg='#3b6269',justify='center').pack(pady=12)
        style.configure('Start.TButton',font=('Microsoft YaHei UI',14,'bold'),padding=(30,14),background='#176c62',foreground='white')
        style.map('Start.TButton',background=[('active','#14574f')])
        self.welcome_btn=ttk.Button(center,text='选择窗口，开始实时观察',style='Start.TButton',command=self.manage)
        self.welcome_btn.pack(pady=14)
        self.try_btn=ttk.Button(center,text='先试一下演示（不采屏）',command=lambda:self.start_demo(DENY))
        self.try_btn.pack(pady=6)
        self.chat_btn=ttk.Button(center,text='只问文字（不观察窗口）',command=self.text_mode)
        self.chat_btn.pack(pady=6)
        self.welcome_reason=tk.StringVar()
        ttk.Label(center,textvariable=self.welcome_reason,foreground='#924723').pack(pady=6)
        self.body=body=ttk.Frame(self.root,padding=(10,5))
        self.started=None
        self.chat_only=False
        top=row(body)
        combo(top,self.mode,(LOCAL,CLOUD),13).bind('<<ComboboxSelected>>',self.switch)
        button(top,'模型配置',self.configure)
        button(top,'关闭联网',self.offline)
        button(top,'所选窗口允许逐次询问',self.allow_ask)
        ttk.Label(top,textvariable=self.service,wraplength=745).pack(side='left',padx=6)
        ttk.Label(body,textvariable=self.remaining).pack(anchor='w')
        footer=ttk.Frame(body)
        footer.pack(side='bottom',fill='x')
        ttk.Label(footer,textvariable=self.debug,foreground='#924723',wraplength=1080).pack(anchor='w')
        panes=ttk.Panedwindow(body,orient='horizontal')
        panes.pack(fill='both',expand=True)
        left=ttk.Frame(panes,width=465)
        right=ttk.Frame(panes,width=690)
        panes.add(left,weight=4)
        panes.add(right,weight=6)
        f=box(left,'正在观察的窗口 · W1、W2 是窗口编号')
        self.sources=ttk.Treeview(f,columns=('use','id','kind','state','mem','out'),show='headings',height=4)
        for name,title,w in zip(self.sources['columns'],('问','来源','类型','观察状态','短期记忆','外发'),(32,40,65,89,76,85)):
            self.sources.heading(name,text=title)
            self.sources.column(name,width=w)
        self.sources.pack(fill='x')
        self.sources.bind('<ButtonRelease-1>',self.choose)
        line=row(f)
        button(line,'撤销所选',self.remove)
        button(line,'瞬时开关',self.toggle_memory)
        button(line,'清除记忆',self.forget)
        button(line,'查看下一窗口',self.cycle)
        line=row(left)
        self.work_btn=button(line,'工作记忆与任务',self.open_book,True)
        button(line,'关闭全部记忆',self.disable_books)
        button(line,'清空会话',self.reset)
        f=box(left,'合成演示 · 单独授权，不采屏')
        line=row(f)
        button(line,'启用演示',self.demo,True)
        button(line,'连续出两张',lambda:self.action('play'))
        button(line,'抽一张',lambda:self.action('draw'))
        button(line,'短暂弹窗',lambda:self.action('flash'))
        self.preview_title=ttk.Label(left,text='等待授权')
        self.preview_title.pack(anchor='w')
        self.grid=tk.BooleanVar(value=True)
        ttk.Checkbutton(left,text='多窗口分栏预览',variable=self.grid).pack(anchor='w')
        self.canvas=tk.Label(left,bg='#172e38',fg='#c6e8de',text='尚未采集')
        self.canvas.pack(fill='both',expand=True,pady=4)
        f=box(right,'提问与选证')
        line=row(f)
        combo(line,self.kind,tuple(KINDS),10)
        button(line,'随问看图',lambda:self.kind.set('随问看图'),True)
        button(line,'纯文字',self.text_mode)
        button(line,'刚才发生了什么',lambda:self.quick('刚才发生了什么','历史'))
        button(line,'现在该怎么做',lambda:self.quick('现在该怎么做','当前'))
        ttk.Checkbutton(line,text='高清复核',variable=self.hd).pack(side='left')
        line=row(f)
        self.entry=ttk.Entry(line,textvariable=self.q)
        self.entry.pack(side='left',fill='x',expand=True,ipady=4)
        self.entry.bind('<Return>',lambda e:self.prepare())
        combo(line,self.purpose,('自动识别','仅当前','继续任务','回溯'),9)
        button(line,'生成预览',self.prepare,True)
        self.current_btn=button(line,'用当前图预览',self.preview_current,True)
        line=row(right)
        self.go=button(line,'离线回放',self.send,True)
        self.go.configure(state='disabled')
        button(line,'取消请求',self.cancel)
        combo(line,self.link,('自动追问','接上轮','独立问'),9)
        button(line,'清空清单',self.edit)
        button(line,'清除上轮',self.clear_turn)
        self.details=ttk.Label(right,textvariable=self.note,foreground='#855122',wraplength=625)
        self.details.pack(anchor='w')
        self.strip=row(right)
        prompt_box=ttk.Frame(right)
        prompt_box.pack(fill='x',pady=3)
        scroll=ttk.Scrollbar(prompt_box)
        scroll.pack(side='right',fill='y')
        self.prompt=tk.Text(prompt_box,yscrollcommand=scroll.set,width=30,height=5,font=('Microsoft YaHei UI',9),wrap='word',relief='flat',padx=6,pady=4)
        scroll.config(command=self.prompt.yview)
        self.prompt.pack(fill='x')
        self.write(self.prompt,'勾选来源并生成预览。移除图片后会重新计算包大小。点击缩略图可查看实际 JPEG。')
        self.receipt=ttk.Label(right,text='回答')
        self.receipt.pack(anchor='w')
        scroll=ttk.Scrollbar(right)
        scroll.pack(side='right',fill='y')
        self.answer=tk.Text(right,yscrollcommand=scroll.set,width=30,height=6,font=('Microsoft YaHei UI',11),wrap='word',relief='flat',padx=9,pady=6)
        scroll.config(command=self.answer.yview)
        self.answer.pack(fill='both',expand=True,pady=3)
        self.write(self.answer,'')

    @staticmethod
    def write(widget,text):
        widget.config(state='normal')
        widget.delete('1.0','end')
        widget.insert('end',text)
        widget.config(state='disabled')

    def open_status(self):
        if self.diagnostics:
            self.diagnostics.lift()
            return
        self.diagnostics=win=tk.Toplevel(self.root)
        win.title('AVA · 可授权的本地状态窗')
        ttk.Label(win,text='AVA · 仅展示本地采集计数',padding=10).pack()
        ttk.Label(win,textvariable=self.status,padding=18).pack()
        win.update_idletasks()
        native=ctypes.windll.user32.GetAncestor
        native.restype=ctypes.c_void_p
        h=native(ctypes.c_void_p(win.winfo_id()),2)
        if h:
            SELF_WINDOWS.add(h)
        def end():
            SELF_WINDOWS.discard(h)
            for s in list(self.d.sources.values()):
                if s.target.hwnd==h:
                    self.d.remove(s.label)
            self.diagnostics=None
            win.destroy()
        win.protocol('WM_DELETE_WINDOW',end)

    def activate(self,added):
        if not added:
            return
        if self.d.paused and len(self.d.sources)==len(added):
            self.d.pause(False)
        self.chat_only=False
        self.focus=added[0].label
        # Multi-window observation never silently joins their evidence in an Ask.
        self.selection={self.focus}
        self.grid.set(True)
        self.hd.set(False)
        self.purpose.set('自动识别')
        self.kind.set('自动')
        self.q.set('现在该怎么做' if not added[0].memory else '刚才发生了什么')
        self.clear()
        self.d.debug='已选中 '+self.focus+' 用于提问。多窗口合答请自行勾选其他行。'

    def text_mode(self):
        self.chat_only=not bool(self.d.sources)
        self.purpose.set('自动识别')
        self.kind.set('纯文字')
        self.hd.set(False)
        if self.q.get() in ('刚才发生了什么','现在该怎么做'):
            self.q.set('')
        self.root.after(250,self.entry.focus_set)
        self.d.debug='纯文字不附图。追问时可附上一轮文字。' if self.d.mode else '先点「模型配置」启用真实模型。启用本身不发送问题。'

    def manage(self):
        if self.permissions:
            self.permissions.win.lift()
        else:
            self.permissions=Permissions(self)

    def edit(self,*_):
        self.last_preview_error=''
        with self.d.lock:
            self.d.preview=None
        self.render(None)

    def clear_turn(self):
        with self.d.lock:
            self.d.invalidate()
        self.edit()
        self.last=''
        self.write(self.answer,'')
        self.note.set('已清除上轮与待发预览。工作记忆和观察保持原设置。')

    def clear(self):
        self.edit()
        self.last=''
        self.write(self.answer,'')
        self.canvas.config(image='',text='等待授权画面')
        self.canvas.image=None

    def reset(self):
        self.chat_only=False
        self.purpose.set('自动识别')
        self.d.reset_all()
        if self.notebook:
            self.notebook.close()
        self.d.pause(False)
        self.selection.clear()
        self.steps=[]
        self.q.set('')
        self.clear()
        if self.permissions:
            self.permissions.close()

    def pause(self):
        if not self.d.sources:
            return
        self.d.pause(not self.d.paused)
        self.pause_btn.config(text='恢复采集' if self.d.paused else '一键暂停')
        self.clear()

    def choose(self,e):
        key=self.sources.identify_row(e.y)
        if key:
            self.selection.symmetric_difference_update({key})
            self.focus=key
            self.edit()

    def cycle(self):
        self.grid.set(False)
        keys=list(self.d.sources)
        if keys:
            focus=getattr(self,'focus',None)
            self.focus=keys[(keys.index(focus)+1)%len(keys)] if focus in keys else keys[0]

    def remove(self):
        for label in list(self.selection):
            self.d.remove(label)
        self.clear()

    def allow_ask(self):
        with self.d.lock:
            s=self.d.sources.get(next(iter(self.selection))) if len(self.selection)==1 else None
            if not s:
                self.note.set('请只勾选一个窗口，更改多个窗口请点「观察范围与权限」。')
                return
            if s.policy!=DENY:
                self.note.set(f'{s.label} 已允许外发（{s.policy}）。请生成预览。')
                return
            if s.target.pid==os.getpid():
                self.note.set('AVA 自身窗口不能外发。')
                return
            epoch=s.epoch
        msg=(f'{s.label}（窗口 {s.target.hwnd}）是否允许每次确认后发送预览图给模型？'
             '授权包括此窗口后续显示的页面。旧画面和相关请求会清除。现在不发送。')
        if not messagebox.askokcancel('允许逐次询问',msg,parent=self.root):
            return
        try:
            with self.d.lock:
                if (self.selection!={s.label} or self.d.sources.get(s.label) is not s
                        or s.epoch!=epoch or self.d.paused):
                    raise Blocked('观察已变化或暂停，请恢复后重试。')
                self.d.grant(s.target,s.memory,ASK)
            self.clear()
            self.note.set(f'{s.label} 已允许逐次询问。'+('等待新画面后生成预览。' if self.d.mode else '请点「模型配置」启用真实模型。'))
        except Blocked as e:
            self.note.set(str(e))

    def toggle_memory(self):
        with self.d.lock:
            s=self.d.sources.get(next(iter(self.selection))) if len(self.selection)==1 else None
            if not s:
                self.note.set('请只勾选一个要更改记忆的窗口。')
                return
            if not s.history_safe:
                self.note.set(f'{s.label} 仅支持当前画面，无法确认是否切换了页面。可用「随问看图」问当前内容。')
                return
            epoch=s.epoch
            enable=not s.memory
            policy=s.policy
        change='开启短期画面记忆，从下一帧开始记录' if enable else '关闭短期画面记忆'
        if not messagebox.askokcancel('短期记忆',f'{s.label} {change}？旧画面和相关请求将清空。外发权限保持「{policy}」。'):
            return
        try:
            with self.d.lock:
                if self.d.sources.get(s.label) is not s or epoch!=s.epoch or self.d.paused:
                    raise Blocked('观察已变化或暂停，请恢复后重试。')
                self.d.grant(s.target,enable,policy)
            self.clear()
            self.note.set(s.label+' 已'+change)
        except Blocked as e:
            self.note.set(str(e))

    def omit_hit(self,p,key):
        try:
            self.render(self.d.omit(p,key))
        except Blocked as e:
            self.render(None)
            self.note.set(str(e))

    def disable_books(self):
        self.d.disable_memory()
        self.purpose.set('自动识别')
        self.clear()
        if self.notebook:
            self.notebook.close()
        self.note.set('所有窗口已切为仅观察，历史、工作记忆与上轮已清除。')

    def open_book(self):
        if len(self.selection)!=1:
            self.note.set('请先单独勾选一个窗口，再打开工作记忆。')
            return
        s=self.d.sources.get(next(iter(self.selection)))
        if not s or not s.history_safe:
            self.note.set('此窗口无法识别页面连续性，仅支持观察。可用合成演示体验工作记忆。')
            return
        if self.notebook:
            self.notebook.close()
        self.notebook=BookPanel(self,s)

    def forget(self):
        for label in list(self.selection):
            self.d.boundary(label,'记忆已清除')
        self.clear()

    def demo(self):
        allow=messagebox.askyesnocancel('合成演示','是否允许主动 Ask 外发合成图？\n是：每次询问。否：仅本地。取消：不启用。',parent=self.root)
        if allow is not None:
            self.start_demo(ASK if allow else DENY)

    def start_demo(self,policy):
        self.count,self.popup,self.steps=5,0,[]
        s=self.d.grant(DEMO,True,policy)
        self.activate([s])
        self.d.feed(s,scene(5))
        self.due=time.monotonic()+.5
        self.clear()

    def action(self,name):
        if name=='play' and self.count>=2:
            self.steps=[-1,-1]
        if name=='draw' and self.count<6:
            self.steps=[1]
        if name=='flash':
            self.popup=2

    def quick(self,q,kind):
        self.q.set(q)
        self.purpose.set('自动识别')
        self.kind.set('自动')
        self.hd.set(False)
        self.prepare(kind)


    def offline(self):
        self.mode.set(LOCAL)
        self.d.configure()
        self.clear()

    def switch(self,*_):
        if self.mode.get()==LOCAL:
            self.offline()
        else:
            self.configure()

    def configure(self):
        self.mode.set(CLOUD if self.d.mode else LOCAL)
        win=tk.Toplevel(self.root)
        win.title('启用真实模型 · 仅本次进程')
        win.transient(self.root)
        f=ttk.Frame(win,padding=15)
        f.pack()
        ttk.Label(f,text='可使用已有百炼配置，或输入兼容 Chat Completions 的 HTTPS 服务。\n启用本身不发送。每次调用可能计费，自动分析保持关闭。').pack(anchor='w')
        fields=[]
        for title in ('服务根地址（如 https://服务域名/v1）','视觉模型名称','临时密钥（不保存）'):
            ttk.Label(f,text=title).pack(anchor='w',pady=(7,0))
            e=ttk.Entry(f,width=60,show='●' if fields and len(fields)==2 else '')
            e.pack(ipady=3)
            fields.append(e)
        note=tk.StringVar(value='已有配置来自本机 AVA-Live-Copilot 设置或 DASHSCOPE_API_KEY。')
        ttk.Label(f,textvariable=note,foreground='#904122').pack(anchor='w',pady=5)
        def submit(saved):
            try:
                c=settings() if saved else Config(*(e.get().strip() for e in fields)).check()
                warning='切换模型配置会取消待发请求并清除原有外发授权及相关画面。' if self.d.mode and self.d.config!=c else ''
                if not messagebox.askokcancel('确认服务',f'{c.url}\n{c.model}\n{warning}允许为后续主动提问使用此服务？',parent=win):
                    return
                self.d.configure(c)
                self.mode.set(CLOUD)
                win.destroy()
            except Blocked as ex:
                note.set(str(ex))
        line=row(f)
        button(line,'读取并启用已有配置',lambda:submit(True))
        button(line,'启用临时配置',lambda:submit(False),True)
        button(line,'取消，保持原设置',win.destroy)

    def preview_current(self):
        # Override routing for this preview only. Keep the question and future mode.
        self.prepare('当前')

    def prepare(self,override=None):
        self.last_preview_error=''
        try:
            choice=override or self.kind.get()
            q=self.q.get()
            single=self.d.sources.get(next(iter(self.selection))) if len(self.selection)==1 else None
            current_only=(choice in ('自动','随问看图') and single and not single.history_safe
                          and route(q,choice) in ('history','mixed'))
            link={'自动追问':None,'接上轮':True,'独立问':False}[self.link.get()]
            purpose='自动' if override or self.purpose.get()=='自动识别' else self.purpose.get()
            p=self.d.prepare(sorted(self.selection),q,'当前' if current_only else choice,self.hd.get(),link,purpose)
            self.render(p)
            if current_only:
                self.note.set('无历史图，只发送当前可见内容。'+self.note.get())
            if link and not p.context and not p.hits:
                self.note.set('无可复用的上轮问答。'+self.note.get())
        except Blocked as e:
            self.render(None)
            self.note.set(str(e))
            self.d.debug='未发送 · '+str(e)

    def zoom(self,item):
        if self.inspect:
            self.inspect.destroy()
        self.inspect=w=tk.Toplevel(self.root)
        w.title(item.label+' · 实际证据（等比例）')
        label=tk.Label(w)
        label.pack()
        with Image.open(io.BytesIO(item.data)) as im:
            image(label,im,(w.winfo_screenwidth()-80,w.winfo_screenheight()-100))

    def trim(self,p,item,source):
        try:
            self.render(self.d.trim(p,lambda i:i.label!=item.label if source else i is not item))
        except Blocked as ex:
            self.render(None)
            self.d.debug=str(ex)

    def render(self,p):
        if self.inspect:
            self.inspect.destroy()
            self.inspect=None
        self.shown=p
        for child in self.strip.winfo_children():
            child.destroy()
        self.go.config(state='normal' if p else 'disabled',
                       text='确认发送给模型' if (p.config if p else self.d.mode) else '离线回放')
        if not p:
            self.note.set(('纯文字不附图。可选择「独立问」不附上一轮。' if self.d.mode else '请先点「模型配置」启用真实模型，离线模式无法回答普通问题。') if self.kind.get()=='纯文字' else '')
            if self.kind.get()=='随问看图':
                self.note.set('每次预览都会选图。没有记忆时仅看当前图。点「纯文字」可停止附图。')
            self.write(self.prompt,'')
            return
        cost=f'预计预留 {p.tokens} Token，金额未知，可能计费' if p.config else '仅本地 · 模型不可见'
        if p.hits:
            self.note.set(f'{p.purpose} · {len(p.hits)} 条 · 记忆估算 {len(p.memory_text.encode())} Token · 不附图 · '+cost)
            self.go.config(text='确认发送记忆' if p.config else '本地查看')
            for h in p.hits:
                bar=row(self.strip)
                button(bar,'移除',lambda k=h.id:self.omit_hit(p,k))
                ttk.Label(bar,text=f'{h.label} #{h.id} · {(p.anchor-h.when)//1000} 秒前 · {h.reason[:18]} · {h.state}').pack(side='left')
            self.write(self.prompt,p.text+('\n\n系统指令\n'+p.system if p.config else ''))
            return
        scope='＋'.join(r for r in ('历史','当前') if any(r in i.role for i in p.items))
        if p.kind=='mixed' and '历史' not in scope:
            scope+='（缺少历史）'
        self.note.set(f'{scope}（固定预览，不随直播更新）· {len(p.items)} 图 · {p.size:,} 字节 · {cost}\n'+'；'.join(p.denied))
        if p.items and not p.config:
            self.note.set(self.note.get()+' 离线中，发送前请点「模型配置」启用模型并重新预览。')
        if p.kind=='text':
            self.note.set('纯文字 · 不发图 · '+cost)
            self.go.config(text='确认发送文字')
        if p.context:
            self.note.set('附上轮问答 · '+self.note.get())
        elif p.items and any(not self.d.sources[i.label].memory for i in p.items):
            self.note.set('不附旧对话 · '+self.note.get())
        for item in p.items:
            group=ttk.Frame(self.strip)
            group.pack(side='left',padx=2)
            label=tk.Label(group,cursor='hand2',bg='#122e38')
            label.pack()
            with Image.open(io.BytesIO(item.data)) as im:
                image(label,im,(130,76))
            ttk.Label(group,text=f'{item.pixels[0]}×{item.pixels[1]} · {item.reason}',font=('Microsoft YaHei UI',8)).pack()
            label.bind('<Button-1>',lambda e,i=item:self.zoom(i))
            ttk.Label(group,text=f'{item.label} {item.role} {(item.ms-p.anchor)/1000:+.1f}s',font=('Microsoft YaHei UI',8)).pack()
            line=row(group)
            button(line,'去图',lambda i=item:self.trim(p,i,False)).configure(width=4)
            button(line,'去来源',lambda i=item:self.trim(p,i,True)).configure(width=5)
        self.write(self.prompt,p.text+('\n\n系统指令\n'+p.system if p.config else ''))

    def send(self):
        p=self.shown
        if not p:
            return
        try:
            with self.d.lock:
                self.d.check(p)
            if p.denied and not messagebox.askokcancel('范围不完整','；'.join(p.denied)+'\n仅依据剩余清单继续？',parent=self.root):
                return
            # Clicking the explicit send button approves exactly the visible immutable plan.
            job=self.d.begin(p,approved=True,subset=True)
            self.render(None)
            self.d.debug='已准入，等待发送 · '+p.number
            threading.Thread(target=job.run,daemon=False).start()
        except Blocked as ex:
            msg=str(ex)
            if msg=='请先重新生成清单' and self.last_preview_error:
                msg=self.last_preview_error
            self.edit()
            self.note.set(msg)
            self.d.debug=msg

    def cancel(self):
        with self.d.lock:
            self.d.invalidate()
        self.clear()

    def tick(self):
        d=self.d
        with d.lock:
            d.expire_books()
            if self.notebook:
                self.notebook.refresh()
            sources=list(d.sources.values())
            keys=set(d.sources)
            self.selection.intersection_update(keys)
            for key in set(self.sources.get_children())-keys:
                self.sources.delete(key)
            for s in sources:
                if s.target.demo and not d.paused and time.monotonic()>=self.due:
                    if self.steps:
                        self.count+=self.steps.pop(0)
                    d.feed(s,scene(self.count,self.popup>0))
                    self.popup=max(0,self.popup-1)
                    self.due=time.monotonic()+.5
                label=s.label
                values=('☑' if label in self.selection else '□',label,'演示' if s.target.demo else str(s.target.hwnd),
                        s.status,f'{s.minutes}分钟' if s.book else f'开·{len(s.frames())}帧' if s.memory else '关' if s.history_safe else '仅当前',s.policy)
                if self.sources.exists(label):
                    self.sources.item(label,values=values)
                else:
                    self.sources.insert('','end',iid=label,values=values)
            n=sum(len(s.frames()) for s in sources)
            active=bool(sources) or self.chat_only
            if self.started!=active:
                self.started=active
                (self.welcome if active else self.body).pack_forget()
                (self.body if active else self.welcome).pack(fill='both',expand=True)
                self.stop_btn.configure(state='normal' if active else 'disabled')
                self.stop_btn.configure(text='返回首页' if self.chat_only else '停止观察并清空')
            self.pause_btn.configure(state='normal' if sources else 'disabled')
            self.pause_btn.configure(text='恢复采集' if d.paused else '一键暂停')
            self.start_btn.configure(text='添加观察窗口' if active else '开始实时观察')
            ready=sum(bool(s.current and d.now()-s.seen<=2000) for s in sources)
            if not sources:
                self.status.set('未采屏 · 纯文字' if self.chat_only else '尚未开始观察')
                self.welcome_reason.set(d.debug if '关闭或身份失效' in d.debug else '')
            elif d.paused:
                self.status.set('已暂停 · 点击恢复采集')
            elif ready:
                prefix='演示中 · 未采屏' if all(s.target.demo for s in sources) else '实时观察中'
                self.status.set(f'{prefix}   {ready}/{len(sources)} 个窗口有新画面   ·   缓存 {n} 帧')
            else:
                self.status.set('等待画面 · '+sources[0].status)
            self.service.set(f'{d.config.url}  ·  {d.config.model}  ·  已配置' if d.mode else '本地模式 · 不发送图片或文字')
            b=d.budget.snapshot()
            c=b['channels'].get('ask',{})
            self.remaining.set(f"Ask 剩余 {100-c.get('calls',0)-c.get('reserved_calls',0)} 次 / {max(0,200000-c.get('tokens',0)-c.get('reserved_tokens',0))} Token   ·   "
                f"已知 {b['total_reported_tokens']}   估算 {b['total_estimated_tokens']}   无回执 {b['total_unreported_calls']} 次   预留 {b['total_reserved_tokens']}   ·   本会话剩余 {80-d.images} 图")
            expired_note=''
            if d.preview:
                try:
                    d.check(d.preview)
                except Blocked as ex:
                    d.preview=None
                    expired_note=str(ex)
                    self.last_preview_error=expired_note
                    d.debug=expired_note
            if self.shown is not d.preview:
                self.render(d.preview)
                if expired_note:
                    self.note.set(expired_note)
            self.debug.set(d.debug)
            self.receipt.config(text=d.last_usage or '回答 · 暂无模型用量回执')
            answer=d.visible()
            if answer!=self.last:
                if not answer and self.last=='仅看不记 · 临时回答已清除' and d.result is None and not d.paused and not d.job:
                    pass
                else:
                    self.last=answer
                    self.write(self.answer,answer)
            focus=d.sources.get(getattr(self,'focus',None)) or (sources[0] if sources else None)
            wh=(max(180,self.canvas.winfo_width()-6),max(100,self.canvas.winfo_height()-6))
            if self.chat_only and not sources:
                self.preview_title.configure(text='未开启窗口观察')
                self.canvas.configure(image='',text='纯文字问答不需要选择窗口。\n启用模型后，输入问题，按回车预览。')
                self.canvas.image=None
            elif d.paused or not ready:
                why=focus.status if focus else ''
                if focus and focus.current:
                    why='画面超过 2 秒未更新'
                msg=('已暂停，点击上方「恢复采集」继续' if d.paused else
                     why+'\n保持窗口打开，AVA 会自动重试。不会改用整屏截图。')
                self.preview_title.configure(text='已暂停' if d.paused else '等待实时画面')
                self.canvas.configure(image='',text=msg,wraplength=380)
                self.canvas.image=None
            elif d.monitor and any(not s.target.demo for s in sources):
                self.preview_title.configure(text='授权窗口全屏视图 · 仅所选屏幕，合成演示不叠加')
                image(self.canvas,screen_image(sources,d.monitor,wh),wh)
            elif self.grid.get() and len(sources)>1 and not d.paused:
                blocked=next((x for x in sources if not x.current),None)
                self.preview_title.configure(text=(blocked.label+' · '+blocked.status if blocked else '独立分栏 · 可含被遮挡内容，合成演示单独标记'))
                mosaic=Image.new('RGB',wh,'#172e38')
                cw,ch=wh[0]//2,wh[1]//((len(sources)+1)//2)
                for n,s in enumerate(sources):
                    x,y=n%2*cw,n//2*ch
                    if s.current and d.now()-s.seen<=2000 and ch>24:
                        with s.current.decode_rgb() as pic:
                            pic.thumbnail((cw-5,ch-22))
                            mosaic.paste(pic,(x,y+18))
                    ImageDraw.Draw(mosaic).text((x,y),s.label+(' DEMO' if s.target.demo else ''),fill='white')
                image(self.canvas,mosaic,wh)
            elif focus and focus.current and d.now()-focus.seen<=2000:
                state='合成演示' if focus.target.demo else ('独立视图 · 只看当前画面' if not focus.history_safe else '独立窗口视图 · 可能包含被遮挡内容')
                self.preview_title.configure(text=f'{focus.label} {state} · 已更新至 {focus.seen/1000:.1f} 秒')
                with focus.current.decode_rgb() as im:
                    image(self.canvas,im,wh)
            else:
                self.preview_title.configure(text='尚无可用画面')
                self.canvas.configure(image='',text=('当前窗口画面已过时' if focus.current else focus.status) if focus else '等待观察授权或采集')
                self.canvas.image=None
        if self.timer:
            try:
                self.root.after_cancel(self.timer)
            except tk.TclError:
                pass
        self.timer=self.root.after(220,self.tick)

    def close(self):
        self.root.after_cancel(self.timer)
        if self.permissions:
            self.permissions.close()
        self.d.stop.set()
        self.d.reset_all()
        if self.watch:
            self.watch.close()
        self.root.destroy()


def report_ui_error(kind,tb):
    # No exception values, source lines, full paths, window titles or locals.
    if sys.stderr is not None:
        print('AVA Tk callback:',kind.__name__,file=sys.stderr)
        for frame,line in traceback.walk_tb(tb):
            print(f'  {Path(frame.f_code.co_filename).name}:{line} in {frame.f_code.co_name}',file=sys.stderr)


def detect_dpi():
    try:
        u=ctypes.windll.user32
        u.SetProcessDpiAwarenessContext.argtypes=[ctypes.c_void_p]
        u.SetProcessDpiAwarenessContext.restype=ctypes.c_bool
        if bool(u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))):
            return True
        get=u.GetThreadDpiAwarenessContext
        get.restype=ctypes.c_void_p
        eq=u.AreDpiAwarenessContextsEqual
        eq.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
        eq.restype=ctypes.c_bool
        cur=ctypes.c_void_p(get())
        return bool(eq(cur,ctypes.c_void_p(-4)) or eq(cur,ctypes.c_void_p(-3)))
    except AttributeError:
        return False


def main():
    dpi=detect_dpi()
    root=tk.Tk()
    def failed(kind,error,tb):
        app.d.pause(True)
        report_ui_error(kind,tb)
        app.pause_btn.config(text='恢复采集')
        app.clear()
        app.d.debug='界面异常，已暂停采集并阻断待发请求。请重新启动。'
    root.report_callback_exception=failed
    app=Studio(root)
    app.dpi=dpi
    root.mainloop()


if __name__=='__main__':
    main()
