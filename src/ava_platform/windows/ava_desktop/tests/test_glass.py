"""Only synthetic frames and loopback transport. No desktop enumeration."""
import io,json,queue,threading,time
from unittest.mock import patch
from PIL import Image
from test_5142 import Flow,ASK,DENY,SERVICE,Blocked
from glass import Glass,private_loop

class GlassChecks(Flow):
    def setUp(self):
        super().setUp()
        self.ui=Glass(self.d)
    def do(self,op,**kw):
        r=self.ui.handle(dict(op=op,**kw))
        self.assertNotIn('error',r,r.get('error'))
        return r['state']

    def test_empty(self):
        state=self.do('sync')
        self.assertFalse(state['online'] or state['frame'] or state['rows'] or self.grabs or self.packets)
        self.assertIsNone(state['answer'])

    def test_watch_registration(self):
        ready=queue.Queue()
        t=threading.Thread(target=private_loop,args=(self.d,ready),daemon=True)
        t.start()
        try:
            w=ready.get(timeout=4)
            self.assertTrue(all(w.handles))
        finally:
            self.d.stop.set()
            t.join(2)
        self.assertFalse(t.is_alive())

    def test_grant_and_revoke(self):
        s=self.grant(policy=DENY)
        self.feed(s)
        self.ui.selected=[s.label]
        self.d.configure(SERVICE)
        a=dict(op='preview',q='现在',mode='当前')
        self.assertIn('仅限本地',self.ui.handle(a)['error'])
        self.do('policy',label=s.label,epoch=s.epoch,policy=ASK)
        self.assertFalse(s.current)
        self.feed(s)
        p=self.ui.handle(a)['state']['preview']
        self.assertNotIn(SERVICE.key,json.dumps(p))
        self.do('remove',label=s.label,epoch=s.epoch)
        self.assertIn('error',self.ui.handle(dict(op='send',number=p['number'],q='现在',approved=True)))
        self.assertFalse(self.packets or self.d.preview)

    def test_cropped_payload(self):
        s=self.grant()
        self.feed(s,'blue')
        self.ui.selected=[s.label]
        self.d.configure(SERVICE)
        x=self.do('preview',q='看图',hd=True,mode='当前')
        self.assertNotIn(SERVICE.key,json.dumps(x))
        n=x['preview']['number']
        new=self.do('crop',number=n,rect=[8,5,114,88])['preview']
        self.assertNotEqual(n,new['number'])
        self.assertEqual(new['items'][0]['size'],'106×83')
        for bad in [dict(number=n,q='看图',approved=True),dict(number=new['number'],q='别的问题',approved=True),
                    dict(number=new['number'],q='看图',approved=False)]:
            self.assertIn('error',self.ui.handle(dict(op='send',**bad)))
        self.assertFalse(self.packets)
        self.do('send',number=new['number'],q='看图',approved=True)
        for _ in range(150):
            if not self.d.job:
                break
            time.sleep(.02)
        self.assertEqual(len(self.packets),1)
        _,pics=self.payload()
        self.assertEqual(len(pics),1)
        self.assertEqual(Image.open(io.BytesIO(pics[0])).size,(106,83))
        state=self.do('sync')
        self.assertIn(self.marker,state['answer']['body'])
        self.assertIn('输入 70',state['answer']['usage'])
        self.assertEqual(state['answer']['sizes'],['106×83'])
        self.assertNotIn(SERVICE.key,json.dumps(state))
        self.d.boundary(s.label,'切换')
        state=self.do('sync')
        self.assertFalse(state['answer'] or state['frame'] or self.ui.meta)

    def test_pause_memory(self):
        state=self.do('demo')
        s=next(iter(self.d.sources.values()))
        self.do('tier',label=s.label,epoch=s.epoch,minutes=15)
        self.feed(s)
        self.do('note',label=s.label,epoch=s.epoch,kind='待办',value='核对符号',task='力学')
        state=self.do('sync',drawer='memory')
        self.assertIn('核对符号',str(state['events']))
        p=self.do('preview',q='继续任务',mode='自动')['preview']
        self.assertTrue(p['hits'])
        state=self.do('pause',drawer='memory')
        self.assertFalse(state['task'] or state['frame'] or state['preview'])
        self.assertNotIn('核对符号',str(state))
        self.assertFalse(self.packets)

    def test_multi(self):
        a,b=self.grant(),self.grant(2)
        self.feed(a)
        self.feed(b)
        for s in (a,b):
            self.do('toggle',label=s.label,epoch=s.epoch)
        self.d.configure(SERVICE)
        p=self.do('preview',mode='当前',q='现在')['preview']
        self.assertEqual(len(p['items']),2)
        u=self.do('trim',number=p['number'],index=1,source=True)['preview']
        self.assertEqual(len(u['items']),1)
        self.assertNotIn(b.label,u['text'])
        self.assertFalse(self.packets)

    def test_local_secret_never_returned(self):
        with patch('glass.settings',return_value=SERVICE):
            r=self.ui.handle(dict(op='load'))
            self.assertNotIn(SERVICE.key,str(r))
            state=self.do('config',saved=True)
            self.assertTrue(state['online'])
            self.assertNotIn(SERVICE.key,str(state))
            self.do('local')
            self.assertIsNone(self.d.config)
            self.assertFalse(self.packets)

    def test_picker(self):
        from types import SimpleNamespace
        from vision import Target
        a=Target(800091,300091,101,'Notepad')
        host=Target(800092,300092,102,'Chrome_WidgetWin_1')
        self.ui.host=host.pid
        self.ui.watch=SimpleNamespace(handles=[1,1],serial={})
        with patch('glass.v.choices',return_value=[(host,'AVA private'),(a,'test note')]), \
                patch('glass.v.monitors',return_value=[(0,0,1500,1000)]), \
                patch('glass.v.identify',return_value=a),patch('glass.v.title_digest',return_value=b'fixture'), \
                patch('glass.v.layout',return_value=None):
            r=self.ui.handle(dict(op='list'))
            options=r['extra']['options']
            self.assertEqual(len(options),1)
            self.assertFalse(self.d.sources or self.grabs)
            x=self.do('grant',ids=[options[0]['id']],screen=0,memory=False,policy=DENY)
            self.assertEqual(len(x['rows']),1)
            self.assertNotIn('test note',str(x))
            self.assertFalse(self.grabs or self.packets)

    def test_loop_without_preview(self):
        from PIL import Image
        s=self.grant()
        b=self.grant(2,cls='Chrome_WidgetWin_1')
        self.ui.selected=[s.label]
        self.d.configure(SERVICE)
        def simulated(target,monitor):
            self.grabs.append(target.hwnd)
            self.time+=.25
            return Image.new('RGB',(180,90),'red' if len(self.grabs)<=2 else 'blue'),b'fixture',None
        self.d.provider=simulated
        worker=threading.Thread(target=self.d.loop,daemon=True)
        worker.start()
        try:
            for _ in range(150):
                if len(self.grabs)>=4 and s.version and b.version:
                    break
                time.sleep(.02)
        finally:
            self.d.stop.set()
            worker.join(2)
        self.assertGreaterEqual(len(self.grabs),4)
        self.assertGreaterEqual(len(s.frames()),2)
        self.assertEqual(len(b.frames()),1)
        self.assertFalse(self.packets or self.d.preview)
        state=self.do('sync')
        self.assertGreaterEqual(state['frame']['buffered'],2)
        ticket=state['ticket']
        response=self.do('direct',ticket=ticket,approved=True,q='现在',mode='当前')
        self.assertFalse(response['preview'])
        for _ in range(150):
            if not self.d.job: break
            time.sleep(.02)
        self.assertIn(self.marker,self.do('sync')['answer']['body'])
        self.assertEqual(len(self.packets),1)
        _,pics=self.payload()
        self.assertEqual(len(pics),1)
        self.assertGreater(Image.open(io.BytesIO(pics[0])).getpixel((5,5))[2],220)
        self.assertIn('error',self.ui.handle(dict(op='direct',ticket=ticket,approved=True,q='现在',mode='当前')))
        self.assertEqual(len(self.packets),1)

    def test_direct_scope_and_partial(self):
        s=self.grant()
        b=self.grant(2,policy=DENY)
        self.feed(s)
        self.feed(b)
        self.ui.selected=[s.label,b.label]
        self.d.configure(SERVICE)
        cmd=dict(op='direct',ticket=self.do('sync')['ticket'],approved=True,q='现在',mode='当前')
        result=self.ui.handle(cmd)
        self.assertTrue(result['state']['preview']['denied'])
        self.assertFalse(self.packets)
        self.do('discardPlan')
        cmd['ticket']=self.do('sync')['ticket']
        self.d.boundary(s.label,'页面切换')
        self.feed(s)
        self.assertIn('error',self.ui.handle(cmd))
        self.assertFalse(self.packets)

    def test_direct_text_and_privacy(self):
        s=self.grant(policy=DENY)
        self.feed(s)
        self.ui.selected=[s.label]
        self.d.configure(SERVICE)
        cmd=dict(op='direct',ticket=self.do('sync')['ticket'],q='现在',mode='当前',approved=True)
        self.assertIn('error',self.ui.handle(cmd))
        self.assertFalse(self.packets)
        self.do('direct',ticket=self.do('sync')['ticket'],approved=True,q='你好',mode='纯文字')
        for _ in range(150):
            if not self.d.job: break
            time.sleep(.02)
        self.assertEqual(len(self.packets),1)
        self.assertNotIn('image_url',str(self.packets))
