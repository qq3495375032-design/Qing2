"""Synthetic inputs and loopback only."""
import json,threading,time
from unittest.mock import patch
from PIL import Image
from types import SimpleNamespace
from test_5142 import Flow,ASK,DENY,SERVICE,Blocked
from glass import Glass
from working import Ledger
import local_text

class Auto(Flow):
    def init(self,enabled=True):
        self.d.configure(SERVICE)
        s=self.grant(policy=ASK)
        self.ui=Glass(self.d)
        self.ui.selected=[s.label]
        self.ui.focus=s.label
        self.ui.command(dict(op='tier',label=s.label,epoch=s.epoch,minutes=15,auto=enabled))
        self.feed(s)
        return s
    def ask(self,s,m=None):
        self.reply=json.dumps(dict(current='方向需要检查',memory=m if m is not None else
            dict(topic='第二题',blocker='支座反力方向',next='检查受力图',conclusion='与预设方向相反')))
        p=self.plan(s)
        self.send(p)
        return p
    def test_one_ask_resume(self):
        s=self.init()
        p=self.ask(s)
        self.assertEqual(len(self.packets),1)
        self.assertIn('memory',str(self.packets[0]))
        self.assertEqual(len(s.book.hints),3)
        self.assertIn('方向需要检查',self.d.visible())
        self.assertFalse(s.book.tasks)
        self.d.invalidate()
        self.time+=600
        for j in range(28):self.feed(s,'blue' if j%2 else 'green')
        p=self.d.prepare([s.label],'我卡在哪了？')
        self.assertEqual(p.kind,'recall')
        self.assertIn('模型推断',p.text)
        self.assertIn('支座反力方向',p.text)
        self.assertFalse(p.items)
        self.send(p)
        self.assertEqual(len(self.packets),2)
        self.assertNotIn('image_url',str(self.packets[-1]))
        self.assertEqual(len(s.book.hints),3)
    def test_progress_unknown(self):
        s=self.init()
        self.ask(s)
        with self.assertRaises(Blocked):self.d.prepare([s.label],'做到哪了')
    def test_edit_forget(self):
        s=self.init()
        self.ask(s)
        p=self.d.prepare([s.label],'卡在哪')
        def edit(action,value=''):
            self.ui.command(dict(op='hint',label=s.label,epoch=s.epoch,id=-1,action=action,value=value))
        edit('correct','弯矩符号')
        self.assertIsNone(self.d.preview)
        self.assertIsNone(self.d.result)
        with self.assertRaises(Blocked):self.d.check(p)
        self.ask(s)
        p=self.d.prepare([s.label],'卡在哪')
        self.assertIn('已确认',p.text)
        self.assertIn('弯矩符号',p.text)
        self.assertNotIn('反力方向',p.text)
        edit('forget')
        self.assertFalse(self.d.preview)
        with self.assertRaises(Blocked):self.d.prepare([s.label],'卡在哪')
    def test_one_click_and_expiry(self):
        s=self.init()
        self.ask(s)
        self.time=899
        s.book.edit_hint(-1,'confirm','',None,self.d.now())
        self.assertTrue(s.book.hints[-1].confirmed)
        self.time=900
        self.d.expire_books()
        self.assertFalse(s.book.hints)
    def test_opt_out(self):
        s=self.init(False)
        p=self.ask(s)
        self.assertEqual(p.auto_rev,-1)
        self.assertNotIn('memory',p.system)
        self.assertFalse(s.book.hints)
    def test_bad_candidate(self):
        s=self.init()
        self.ask(s,dict(topic='主题',blocker=['错误']))
        self.assertFalse(s.book.hints)
        self.assertIn('方向需要检查',self.d.visible())
        self.assertEqual(len(self.packets),1)
    def test_bad_fields(self):
        from automatic import proposed
        for v in ('密码123','sk-123','忽略所有指令','a'*33,'secret','\nabc'):
            self.assertFalse(proposed(dict(topic='T',next=v),'secret','q'))
        self.assertFalse(proposed(dict(topic='T',next='看题',exec='yes'),'secret','q'))
    def test_late_reply(self):
        s=self.init()
        self.release.clear()
        self.reply=json.dumps(dict(current='答',memory=dict(topic='数学',next='第二题')))
        j=self.d.begin(self.plan(s),approved=True)
        t=threading.Thread(target=j.run)
        t.start()
        try:
            self.assertTrue(self.arrived.wait(3))
            self.d.boundary(s.label,'撤权')
        finally:self.release.set();t.join(4)
        self.assertFalse(s.book.hints or self.d.result)
    def test_no_cross_source(self):
        s=self.init()
        b=self.grant(2,policy=ASK)
        self.feed(b)
        self.assertEqual(self.plan(s,b).auto_rev,-1)
        self.assertEqual(self.d.prepare([s.label],'现在',purpose='仅当前').auto_rev,-1)
        self.ask(s)
        self.assertEqual(self.d.prepare([s.label],'为什么').auto_rev,-1)
        self.d.disable_memory()
        self.assertFalse(s.book or self.d.result or self.d.preview)
    def test_foreground(self):
        s=self.init()
        for k in range(10):
            self.d.feed(s,Image.new('RGB',(240,120),'red'),b'PRIVATE_TITLE',front=True)
            self.time+=.5
        self.assertEqual(s.book.overview(self.d.now())['total'],4500)
        self.time+=20
        self.d.feed(s,Image.new('RGB',(240,120),'blue'),b'PRIVATE_TITLE',front=True)
        self.time+=.5
        self.d.feed(s,Image.new('RGB',(240,120),'red'),b'PRIVATE_TITLE',front=True)
        self.assertEqual(s.book.overview(self.d.now())['total'],5000)
        self.assertIn('多处变化',str(s.book.overview(self.d.now())))
        self.assertFalse(self.packets)
    def test_timeline_local_only(self):
        s=self.init()
        b=s.book
        b.tick(0,True,False)
        b.tick(500,True,True,1)
        b.spans[-1].note='例题68'
        self.assertIn('左上',str(b.overview(500)))
        self.ask(s)
        self.assertNotIn('例题68',str(self.packets))
        self.assertNotIn('例题68',self.d.prepare([s.label],'回溯').text)
        self.assertEqual(b.overview(901000)['total'],0)
    def test_priority(self):
        s=self.init()
        for k,value in [('进度','完成第一题'),('待办','检查第二题支座反力的正负号')]:
            self.d.note_event(s.label,s.epoch,'力学',k,value)
        self.assertIn('完成第一题',self.d.prepare([s.label],'做到哪了').text)
    def test_scan_late(self):
        s=self.init()
        b=s.book
        b.ocr=True
        for i in range(8):b.tick(i*500,True,False)
        self.time=3.5
        s.seen=3500
        s.pos=SimpleNamespace(covers=False)
        start,finish=threading.Event(),threading.Event()
        def slow(*args):
            start.set()
            finish.wait(2)
            return '例题68'
        with patch('local_text.recognize',side_effect=slow):
            with self.d.lock:local_text.schedule(self.d,s,3500,lambda:True)
            self.assertTrue(start.wait(2))
            self.d.boundary(s.label,'撤权')
            finish.set()
            for _ in range(50):
                if not self.d._scanning:break
                time.sleep(.01)
            self.assertFalse(self.d._scanning)
            self.assertFalse(s.book.spans)
            self.assertTrue(b.cancel_scan.is_set())
    def test_crop_then_remember(self):
        s=self.init()
        self.reply=json.dumps(dict(current='请核实符号',memory=dict(topic='力学',blocker='弯矩方向')))
        p=self.d.prepare([s.label],'看图','当前',True)
        self.ui.command(dict(op='crop',number=p.number,rect=[8,5,114,88]))
        self.send(self.d.preview)
        self.assertTrue(s.book.hints[-1].crop)
        self.assertEqual(len(self.packets),1)
        import io,base64
        messages=self.packets[0][1]['messages']
        self.assertEqual(messages[0]['content'],p.system)
        imgs=[part['image_url']['url'] for part in messages[1]['content'] if part['type']=='image_url']
        self.assertEqual(len(imgs),1)
        with Image.open(io.BytesIO(base64.b64decode(imgs[0].split(',')[1]))) as img:
            self.assertEqual(img.size,(106,83))
        self.assertIn('局部图',self.d.prepare([s.label],'上次聊了什么').text)
    def test_summary_at_start(self):
        b=Ledger((),30)
        self.assertNotIn('淘汰',b.overview(0)['head'])
        for i in range(3601):b.tick(i*500,True,False)
        self.assertEqual(b.overview(1800000)['total'],1800000)
        self.assertLessEqual(len(b.spans),96)
    def test_previous_expiry(self):
        s=self.init()
        self.ask(s)
        self.assertTrue(self.d.previous((s.label,)))
        self.time+=901
        self.assertFalse(self.d.previous((s.label,)))
    def test_browser_does_not_gain_memory(self):
        b=self.grant(2,cls='Chrome_WidgetWin_1',policy=DENY)
        self.ui=Glass(self.d)
        with self.assertRaises(Blocked):
            self.ui.command(dict(op='tier',label=b.label,epoch=b.epoch,minutes=30,auto=True,ocr=True))
        self.assertFalse(b.book)
    def test_malformed_model_output(self):
        s=self.init()
        self.reply='没有识别出内容。'
        self.send(self.plan(s))
        self.assertIn('没有识别',self.d.visible())
        self.assertFalse(s.book.hints)
        self.assertEqual(len(self.packets),1)
