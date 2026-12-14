"""Loopback only. The production HTTP client, serializer and parser remain in use."""
import base64
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time
import tkinter as tk
import unittest
from unittest.mock import patch
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'desktop'))
import vision as v
import request_flow as rf
from studio import Studio, CLOUD, DEMO, scene
from vision import ASK, DENY, SESSION, Target, Blocked, Layout
from request_flow import Config, Desk

DIRECTED=v.win.capture_target_with_identity
SERVICE=Config('https://test.invalid/v1','vision-test','not-a-real-secret')


class Fake(BaseHTTPRequestHandler):
    def log_message(self,*_):
        pass

    def do_POST(self):
        state=self.server.state
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        state.packets.append((self.path,body))
        state.arrived.set()
        state.release.wait(4)
        marker=secrets.token_hex(12)
        state.marker=marker
        answer=getattr(state,'reply',None) or json.dumps(dict(history='H-'+marker,current='C-'+marker))
        data={'choices':[{'message':{'content':answer}}]}
        if state.usage:
            data['usage']=dict(prompt_tokens=70,completion_tokens=19,total_tokens=89)
        raw=json.dumps(data).encode()
        try:
            self.send_response(state.code)
            self.send_header('Content-Length',str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except OSError:
            pass


class Flow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Fake)
        threading.Thread(target=cls.server.serve_forever,daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.server.state=self
        self.time=0
        self.packets=[]
        self.arrived=threading.Event()
        self.release=threading.Event()
        self.release.set()
        self.usage=True
        self.code=200
        self.marker=''
        self.d=Desk(lambda:self.time,self.provider)
        self.grabs=[]
        self.addCleanup(self.d.reset_all)
        self.addCleanup(self.release.set)
        for p in (patch('http.client.HTTPSConnection',side_effect=self.wire),
                  patch('request_flow.load_saved_bailian',side_effect=AssertionError('credentials')),
                  patch('vision.win.capture_target_with_identity',side_effect=AssertionError('pixels')),
                  patch('studio.choices',side_effect=AssertionError('enumeration'))):
            p.start()
            self.addCleanup(p.stop)

    def wire(self,host,port,**kw):
        self.assertEqual((host,port),('test.invalid',443))
        return http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=3)

    def provider(self,t,monitor):
        self.grabs.append(t.hwnd)
        return Image.new('RGB',(240,120),'blue'),b'LOCAL_SECRET',None

    def grant(self,n=1,policy=ASK,mem=True,cls='UnityWndClass'):
        return self.d.grant(Target(800000+n,300000+n,101,cls),mem,policy)

    def feed(self,s,color='red',stamp=b'PRIVATE_TITLE',pos=None):
        self.d.feed(s,Image.new('RGB',(240,120),color),stamp,pos)
        self.time+=.5

    def cards(self):
        s=self.d.grant(DEMO,True,ASK)
        for n in (5,4,3,3,3,3):
            self.d.feed(s,scene(n))
            self.time+=.5
        return s

    def plan(self,*src,q='现在',hd=False):
        if not self.d.mode:
            self.d.configure(SERVICE)
        return self.d.prepare([s.label for s in src],q,hd=hd)

    def send(self,p):
        j=self.d.begin(p,approved=True,subset=True)
        j.run()
        return j

    def payload(self):
        path,body=self.packets[-1]
        self.assertEqual(path,'/v1/chat/completions')
        self.assertEqual(body['model'],SERVICE.model)
        self.assertEqual(body['messages'][0]['content'],rf.SYSTEM)
        blocks=body['messages'][1]['content']
        return blocks[-1]['text'],[base64.b64decode(b['image_url']['url'].split(',')[1]) for b in blocks[:-1]]

    def delay(self,p,action):
        self.release.clear()
        job=self.d.begin(p,approved=True)
        w=threading.Thread(target=job.run)
        w.start()
        self.assertTrue(self.arrived.wait(3),self.d.debug)
        action()
        self.release.set()
        w.join(4)
        self.assertFalse(w.is_alive())
        return job


class A(Flow):
    def test_defaults(self):
        self.assertFalse(self.d.mode or self.d.sources or self.grabs)
        s=self.grant(policy=DENY,mem=False)
        self.d.sample(s)
        self.assertTrue(s.current)
        self.assertFalse(s.index.events or s.index.current or s.ring._frames)
        with self.assertRaises(Blocked):
            self.d.prepare([s.label],'刚才')
        self.send(self.d.prepare([s.label],'现在'))
        self.assertFalse(self.packets)
        self.assertEqual(self.d.budget.total_calls,0)

    def test_private_never_sent(self):
        game=self.grant()
        private=self.grant(2,DENY)
        self.feed(game,'red')
        self.feed(private,'blue',b'CHAT_SECRET')
        p=self.plan(game,private,q='现在 USER_CANARY')
        self.assertTrue(p.denied)
        with self.assertRaises(Blocked):
            self.d.begin(p,approved=True)
        self.send(p)
        body,images=self.payload()
        self.assertEqual(body,p.text)
        self.assertIn('USER_CANARY',body)
        self.assertEqual(images,[p.items[0].data])
        self.assertGreater(Image.open(io.BytesIO(images[0])).getpixel((10,10))[0],240)
        self.assertNotIn(private.label,body)
        for token in ('CHAT_SECRET','PRIVATE_TITLE',SERVICE.key):
            self.assertNotIn(token,json.dumps(self.packets))

    def test_no_retroactive(self):
        s=self.grant(policy=DENY)
        self.feed(s)
        self.feed(s,'blue')
        old=s.epoch
        self.d.grant(s.target,True,ASK)
        self.assertGreater(s.epoch,old)
        self.assertFalse(s.frames())
        self.feed(s,'green')
        with self.assertRaises(Blocked):
            self.plan(s,q='刚才')
        self.assertFalse(self.packets)

    def test_restart_reuse(self):
        s=self.grant()
        with self.assertRaises(Blocked):
            self.d.grant(Target(s.target.hwnd,s.target.pid,102,'UnityWndClass'),True,SESSION)
        self.assertFalse(self.d.sources)
        self.assertFalse(Desk().sources)
        self.d.sample(s)
        self.assertFalse(self.grabs)

    def test_preference(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref=v.Preferences(Path(tmp)/'settings.json')
            with self.assertRaises(Blocked):
                pref.save(DEMO,True,SESSION)
            t=Target(57,58,59,'UnityWndClass','a'*64)
            pref.save(t,True,ASK)
            self.assertEqual(pref.load()[t.app],[True,ASK])
            self.assertFalse(Desk().sources)


class B(Flow):
    def test_clip_overlap_negative(self):
        pos=Layout((-200,30,200,230),(-150,50,0,200),((-100,50,-50,200),))
        frame=v.clip(Image.new('RGB',(400,200),'red'),pos)
        self.assertEqual(frame.size,(150,150))
        self.assertEqual(frame.getpixel((70,50)),(0,0,0))
        s=self.grant()
        self.d.feed(s,frame,b'win',pos)
        out=v.screen_image([s],(-200,0,0,300),(200,300))
        self.assertGreater(out.getpixel((60,80))[0],230)
        self.assertLess(out.getpixel((120,80))[0],40)
        self.assertLess(s.current.decode_rgb().getpixel((70,50))[0],10)
        self.send(self.plan(s))
        text,images=self.payload()
        self.assertIn('遮挡',text)
        self.assertLess(Image.open(io.BytesIO(images[0])).getpixel((70,50))[0],10)

    def test_uncertain(self):
        s=self.grant()
        self.feed(s)
        self.d.provider=lambda *a:(_ for _ in ()).throw(Blocked('遮挡关系未知'))
        self.d.sample(s)
        self.assertFalse(s.current or s.frames())
        with self.assertRaises(Blocked):
            v.clip(scene(5),Layout((0,0,300,200),(0,0,300,200)))
        with self.assertRaises(Blocked):
            v.clip(scene(5),Layout((0,0,640,320),(0,0,640,320),((0,0,640,320),)))

    def test_minimized_transparent(self):
        t=self.grant().target
        with patch.object(v.u,'IsWindowVisible',return_value=1),patch.object(v.u,'IsIconic',return_value=1):
            with self.assertRaisesRegex(Blocked,'最小化'):
                v.layout(t,None)
        with patch.object(v.u,'IsWindowVisible',return_value=1),patch.object(v.u,'IsIconic',return_value=0),patch.object(v.u,'GetWindowLongW',return_value=0x80000):
            with self.assertRaisesRegex(Blocked,'透明'):
                v.layout(t,None)

    def test_browser_aba(self):
        b=self.grant(cls='Chrome_WidgetWin_1')
        self.assertFalse(b.memory)
        self.feed(b,'red',b'A')
        p=self.plan(b)
        self.feed(b,'blue',b'B')
        self.feed(b,'red',b'A')
        with self.assertRaises(Blocked):
            self.send(p)
        self.feed(b,'green',b'A')
        with self.assertRaises(Blocked):
            self.plan(b,q='刚才')
        self.send(self.plan(b))
        self.assertEqual(len(self.payload()[1]),1)
        self.assertFalse(b.ring._frames)

    def test_application_self(self):
        with self.assertRaises(Blocked):
            self.d.grant(Target(55,os.getpid(),120,'Notepad'))
        a=self.grant()
        b=self.grant(2,DENY,False,'Chrome_WidgetWin_1')
        for s in (a,b):
            self.d.sample(s)
        self.assertEqual(self.grabs,[800001,800002])


class C(Flow):
    def test_three_questions(self):
        s=self.cards()
        for q,count in [('刚才发生了什么',3),('现在该怎么做',1),('刚才和现在',4)]:
            p=self.plan(s,q=q)
            self.send(p)
            text,pics=self.payload()
            self.assertEqual(text,p.text)
            self.assertEqual(pics,[i.data for i in p.items])
            self.assertEqual(len(pics),count)
            self.assertNotIn('observation_integrity=',text)
            self.assertTrue('当前' in text or '历史' in text)
            self.assertNotIn('5 张',text)
            self.assertEqual(sorted(i.ms for i in p.items),[i.ms for i in p.items])
            self.assertIn(self.marker,self.d.visible())
        self.assertEqual(self.d.budget.total_tokens,267)

    def test_tk_random_response(self):
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        try:
            ui.start_demo(SESSION)
            self.d.configure(SERVICE)
            ui.mode.set(CLOUD)
            ui.q.set('现在')
            ui.prepare()
            ui.send()
            stop=time.monotonic()+3
            while time.monotonic()<stop and not self.d.result:
                root.update()
                time.sleep(.01)
            root.after(350,root.quit)
            root.mainloop()
            self.assertTrue(self.marker)
            self.assertIn('C-'+self.marker,ui.answer.get('1.0','end'))
            self.assertNotIn(SERVICE.key,ui.service.get())
            ui.reset()
            self.assertFalse(ui.answer.get('1.0','end').strip())
        finally:
            ui.close()

    def test_missing_auth(self):
        with self.assertRaisesRegex(Blocked,'缺少密钥'):
            self.d.configure(Config(SERVICE.url,'model',''))
        self.assertFalse(self.d.mode)
        self.code=401
        self.send(self.plan(self.cards()))
        self.assertIn('鉴权失败',self.d.debug)
        self.assertFalse(self.d.result)
        self.assertEqual(len(self.packets),1)

    def test_unknown(self):
        self.usage=False
        s=self.cards()
        self.send(self.plan(s))
        self.assertEqual(self.d.budget.total_estimated_tokens,800)
        self.assertEqual(self.d.budget.total_unreported_calls,1)


class D(Flow):
    def test_revoke_before(self):
        s=self.cards()
        p=self.plan(s)
        self.d.remove(s.label)
        with self.assertRaises(Blocked):
            self.send(p)
        self.assertFalse(self.packets or self.d.preview or s.frames())

    def test_pack_revoke(self):
        s=self.cards()
        orig=rf.pack
        def revoke(*a):
            self.d.remove(s.label)
            return orig(*a)
        with patch.object(rf,'pack',side_effect=revoke),self.assertRaises(Blocked):
            self.plan(s)
        self.assertFalse(self.packets)

    def test_connect_revoke(self):
        s=self.cards()
        orig=http.client.HTTPConnection.connect
        def cut(conn):
            orig(conn)
            self.d.remove(s.label)
        with patch.object(http.client.HTTPConnection,'connect',cut):
            self.send(self.plan(s))
        self.assertFalse(self.packets or self.d.budget.total_calls or self.d.budget.total_reserved_calls)

    def test_sent_revoke(self):
        s=self.cards()
        self.delay(self.plan(s),lambda:self.d.remove(s.label))
        self.assertFalse(self.d.result)
        self.assertEqual(len(self.packets),1)
        self.assertEqual(self.d.budget.total_calls,1)
        self.assertEqual(self.d.budget.total_unreported_calls,1)

    def test_remove_source(self):
        a,b=self.grant(),self.grant(2)
        self.feed(a,'red')
        self.feed(b,'blue')
        old=self.plan(a,b)
        p=self.d.trim(old,lambda i:i.label!=b.label)
        with self.assertRaises(Blocked):
            self.send(old)
        self.send(p)
        text,images=self.payload()
        self.assertNotIn(b.label,text)
        self.assertEqual(images,[p.items[0].data])
        self.assertLess(Image.open(io.BytesIO(images[0])).getpixel((5,5))[2],20)

    def test_hd(self):
        s=self.cards()
        self.send(self.plan(s))
        p=self.plan(s,hd=True)
        self.d.pause(True)
        with self.assertRaises(Blocked):
            self.send(p)
        self.assertEqual(len(self.packets),1)
        self.assertEqual(self.d.budget.total_tokens,89)

    def test_confirmation_bound(self):
        s=self.cards()
        p=self.plan(s)
        with self.assertRaises(Blocked):
            self.d.begin(p)
        self.d.configure(Config(SERVICE.url,'changed',SERVICE.key))
        with self.assertRaises(Blocked):
            self.send(p)
        self.assertFalse(self.packets)


class E(Flow):
    def test_slow_mixed(self):
        s=self.cards()
        def more():
            for _ in range(4):
                self.d.feed(s,scene(2))
                self.time+=.5
        self.delay(self.plan(s,q='刚才和现在'),more)
        self.assertEqual(len(s.index.events),2)
        self.assertIn('H-'+self.marker,self.d.visible())
        self.assertIn('C-'+self.marker,self.d.visible())
        self.assertIn('过时',self.d.visible())

    def test_parallel(self):
        s=self.cards()
        p=self.plan(s)
        j=self.d.begin(p,approved=True)
        with self.assertRaises(Blocked):
            self.plan(s)
        j.cancel()
        j.run()
        self.assertFalse(self.d.budget.total_reserved_calls or self.packets)

    def test_budget(self):
        s=self.cards()
        self.d.budget.total_max_tokens=799
        with self.assertRaises(Blocked):
            self.send(self.plan(s))
        self.assertFalse(self.packets)

    def test_breaker(self):
        self.usage=False
        s=self.cards()
        for _ in range(2):
            self.send(self.plan(s))
        with self.assertRaises(Blocked):
            self.send(self.plan(s))
        self.time+=5
        self.d.feed(s,scene(3))
        self.usage=True
        self.send(self.plan(s))
        self.assertEqual(len(self.packets),3)
        self.assertEqual(self.d.budget.total_tokens,1689)

    def test_pool(self):
        a,b,c=self.grant(),self.grant(2),self.grant(3,DENY,False)
        for i in range(48):
            s=(a,b,c)[i%3]
            self.feed(s,'green' if i%2 else 'red')
            pool=[f for x in (a,b,c) for f in x.frames()]
            self.assertLessEqual(len(pool),24)
            self.assertLessEqual(sum(f.total_retained_bytes() for f in pool),v.LIMIT)
        self.assertEqual(len(pool),24)
        self.assertFalse(c.index.events)

    def test_rollover(self):
        s=self.cards()
        self.d.packets.append((self.time,48,7864320))
        with self.assertRaises(Blocked):
            self.send(self.plan(s))
        self.time+=60
        self.d.feed(s,scene(3))
        self.send(self.plan(s))
        self.assertEqual(len(self.packets),1)


    def test_full_byte_pool(self):
        a,b=self.grant(),self.grant(2)
        for i in range(26):
            s=(a,b)[i%2]
            self.d.feed(s,Image.effect_noise((1366,900),90).convert('RGB'))
            self.time+=.5
            pool=[f for x in (a,b) for f in x.frames()]
            self.assertLessEqual(sum(f.total_retained_bytes() for f in pool),v.LIMIT)
        self.assertLess(len(pool),24)
        self.assertTrue(a.current and b.current)


class NativeAndUI(Flow):
    def test_directed_only(self):
        t=Target(391,145,255,'Notepad')
        ident={'source_hwnd':391,'source_pid':145,'source_process_create_time':255}
        with patch.object(v.u,'IsWindow',return_value=True),patch.object(v.win,'get_window_identity',return_value=ident), \
             patch.object(v.win,'try_get_window_title',return_value=(True,'Fixture')), \
             patch.object(v.win,'capture_window_printwindow',return_value=None) as grab, \
             patch.object(v.win.ImageGrab,'grab',side_effect=AssertionError('desktop')) as desktop:
            def read(ok):
                return DIRECTED(t.hwnd,expected_pid=t.pid,
                    expected_process_create_time=t.birth,authorize_grab=lambda:ok)
            self.assertEqual(read(False)[2],'authorization_revoked')
            grab.assert_not_called()
            self.assertEqual(read(True)[2],'hw_black_no_fallback')
            grab.assert_called_once_with(t.hwnd)
            desktop.assert_not_called()

    def test_permissions_dialog(self):
        import studio
        from types import SimpleNamespace
        a=Target(811001,333001,101,'UnityWndClass','a'*64)
        b=Target(811002,333002,102,'Chrome_WidgetWin_1','b'*64)
        c=Target(811003,333003,103,'Notepad','c'*64)
        targets=[a,b,c]
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        ui.watch=SimpleNamespace(handles=[1,2],serial={},close=lambda:None)
        try:
            with patch.object(studio,'choices',return_value=[(t,'Fixture') for t in targets]), \
                 patch.object(studio,'identify',side_effect=lambda h:next(t for t in targets if t.hwnd==h)), \
                 patch.object(studio.messagebox,'askokcancel',return_value=True):
                ui.manage()
                dlg=ui.permissions
                self.assertFalse(dlg.on.get() or dlg.mem.get() or dlg.checked)
                dlg.checked={'0','1'}
                dlg.on.set(True)
                dlg.mem.set(True)
                dlg.apply()
                for s in self.d.sources.values():
                    self.d.sample(s)
                self.assertEqual(set(self.grabs),{a.hwnd,b.hwnd})
                self.assertEqual(sum(s.memory for s in self.d.sources.values()),1)
                ui.pause()
                for s in self.d.sources.values():
                    self.d.sample(s)
                    self.assertFalse(s.current)
                self.assertEqual(len(self.grabs),2)
                ui.reset()
                self.assertFalse(self.d.sources)
        finally:
            ui.close()

    def test_timeout(self):
        s=self.cards()
        with patch.object(http.client.HTTPConnection,'getresponse',side_effect=TimeoutError()):
            self.send(self.plan(s))
        self.assertIn('超时',self.d.debug)
        self.assertEqual(self.d.budget.total_unreported_calls,1)
        self.assertFalse(self.d.result)

    def test_hd_charge(self):
        s=self.cards()
        self.send(self.plan(s))
        p=self.plan(s,hd=True)
        with self.assertRaises(Blocked):
            self.d.begin(p)
        self.send(p)
        self.assertEqual(self.d.budget.total_tokens,178)
        self.assertEqual(self.d.images,2)
        self.assertEqual(self.payload()[1],[s.current.jpeg_bytes])

    def test_multi_answer_explicit(self):
        a,b=self.grant(),self.grant(2)
        self.feed(a,'red')
        self.feed(b,'green')
        p=self.plan(a,b)
        self.send(p)
        text,images=self.payload()
        self.assertEqual(images,[i.data for i in p.items])
        self.assertIn(a.label,text)
        self.assertIn(b.label,text)
        self.d.remove(b.label)
        self.assertFalse(self.d.visible())

    def test_pause_while_capturing(self):
        s=self.grant()
        def grab(*args):
            self.d.pause(True)
            self.d.pause(False)
            return Image.new('RGB',(150,100),'red'),b'a',None
        self.d.provider=grab
        self.d.sample(s)
        self.assertFalse(s.frames() or s.current)

    def test_user_offline(self):
        s=self.cards()
        p=self.plan(s)
        self.d.configure()
        self.assertFalse(self.d.config)
        self.assertFalse(s.frames())
        self.assertEqual(s.policy,DENY)
        with self.assertRaises(Blocked):
            self.send(p)
        self.assertFalse(self.packets)


    def test_moving_stack(self):
        rear=self.grant()
        front=self.grant(2,DENY,False,'Chrome_WidgetWin_1')
        screen=(-300,0,0,180)
        self.d.view(screen)
        for x in (-250,-160):
            covered=(x,30,x+80,110)
            chat=(-300,0,-275,180)
            back=Layout(screen,screen,(covered,chat))
            top=Layout(covered,covered)
            self.d.feed(rear,v.clip(Image.new('RGB',(300,180),'red'),back),b'a',back)
            self.d.feed(front,Image.new('RGB',(80,80),'blue'),b'b',top)
            composite=v.screen_image([rear,front],screen,(300,180))
            self.assertGreater(composite.getpixel((x+330,55))[2],240)
            self.assertLess(composite.getpixel((10,10))[0],50)
            p=self.plan(rear,front)
            self.send(p)
            text,data=self.payload()
            self.assertNotIn(front.label,text)
            self.assertEqual(len(data),1)
            im=Image.open(io.BytesIO(data[0]))
            self.assertLess(max(im.getpixel((x+330,55))),20)
            self.assertLess(max(im.getpixel((10,10))),20)
            self.time+=.5

    def test_age_and_delete_image(self):
        s=self.cards()
        old=self.plan(s,q='刚才和现在')
        p=self.d.trim(old,lambda i:i.reason!='关键瞬态')
        self.assertLess(p.size,old.size)
        self.assertIn('部分帧未选中',p.text)
        self.send(p)
        self.assertEqual(self.payload()[1],[i.data for i in p.items])
        self.time+=6
        self.assertIn('过时',self.d.visible())
        self.assertIn('H-'+self.marker,self.d.visible())

    def test_preflight_rechecks(self):
        s=self.cards()
        p=self.plan(s)
        self.d.feed(s,scene(2))
        self.send(p)
        self.assertEqual(self.payload()[1],[p.items[0].data])
        self.assertIn('过时',self.d.visible())
        self.assertFalse(self.d.budget.total_reserved_calls)

    def test_legacy_config_seam(self):
        with patch.object(rf,'load_saved_bailian',return_value=(SERVICE.url,SERVICE.model,SERVICE.key)):
            self.d.configure(rf.settings())
            self.assertTrue(self.d.mode)
            self.assertNotIn(SERVICE.key,repr(self.d.config))
            self.assertFalse(self.packets)

    def test_window_close(self):
        s=self.grant()
        self.feed(s)
        self.d.provider=lambda *a:(_ for _ in ()).throw(Blocked('窗口实例已失效'))
        self.d.sample(s)
        self.assertFalse(self.d.sources or s.current)
        reopened=self.grant(policy=DENY,mem=False)
        self.assertNotEqual(reopened.label,s.label)
        self.assertFalse(reopened.memory)
        self.assertFalse(self.packets)
