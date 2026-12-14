from test_5142 import Flow, SERVICE, ASK, DENY, Blocked, Studio, CLOUD, tk
from PIL import Image, ImageDraw
from unittest.mock import patch
import io


class Daily(Flow):
    def test_visual_follow(self):
        s=self.cards()
        self.send(self.plan(s,q='现在该怎么做'))
        marker=self.marker
        p=self.plan(s,q='为什么')
        self.assertEqual(p.kind,'current')
        self.assertIn(marker,p.context)
        self.assertIn('现在该怎么做',p.text)
        self.assertEqual(len(p.items),1)
        self.send(p)
        text,images=self.payload()
        self.assertIn(marker,text)
        self.assertEqual(images,[p.items[0].data])
        self.assertIn('输入 70 / 输出 19',self.d.last_usage)
        self.assertFalse(self.d.prepare([s.label],'为什么',link=False).context)

    def test_text_follow(self):
        self.d.configure(SERVICE)
        self.reply='答案甲'
        self.send(self.d.prepare([],'什么是光合作用'))
        p=self.d.prepare([],'为什么')
        self.assertIn('答案甲',p.text)
        self.assertFalse(p.items)
        self.send(p)
        self.assertNotIn('image_url',str(self.packets))
        self.assertIn('答案甲',str(self.packets[-1]))

    def test_cross_source(self):
        s=self.grant()
        b=self.grant(2)
        self.feed(s)
        self.feed(b)
        self.send(self.plan(s))
        for labels,mode in (([b.label],'自动'),([s.label,b.label],'自动'),([],'纯文字')):
            p=self.d.prepare(labels,'为什么',mode)
            self.assertFalse(p.context)
            self.assertNotIn(self.marker,p.text)
        p=self.plan(s,q='为什么')
        self.assertIn(self.marker,p.text)
        self.d.remove(s.label)
        with self.assertRaises(Blocked):
            self.send(p)
        self.assertFalse(self.d.result or self.d.preview)

    def test_browser_current(self):
        s=self.grant(cls='Chrome_WidgetWin_1')
        self.feed(s)
        self.send(self.plan(s))
        old=self.marker
        self.time+=45
        self.assertIn(old,self.d.visible())
        self.feed(s,'blue')
        p=self.plan(s,q='为什么')
        self.assertFalse(p.context)
        self.assertEqual(p.kind,'current')
        self.send(p)
        text,images=self.payload()
        self.assertNotIn(old,text)
        self.assertEqual(len(images),1)
        self.assertNotIn('W1',text)
        self.assertNotIn('observation_integrity',text)

    def test_resolution(self):
        s=self.grant()
        im=Image.new('RGB',(2560,1528),'white')
        draw=ImageDraw.Draw(im)
        for y in range(80,1350,60):
            draw.text((630,y),'What does this line say? AVA 5142 sample code X9V3',fill='black',font_size=18)
        self.d.feed(s,im)
        p=self.plan(s)
        self.send(p)
        text,pics=self.payload()
        size=Image.open(io.BytesIO(pics[0])).size
        print('Daily synthetic text:',size,len(pics[0]))
        self.assertGreaterEqual(size[0],1600)
        self.assertLessEqual(len(pics[0]),163840)
        self.assertEqual(p.items[0].pixels,size)
        self.assertNotIn('授权窗口',text)
        self.assertNotIn('VISIBILITY',text)
        self.assertGreater(p.tokens,800)
        self.assertEqual(self.plan(s,hd=True).items[0].pixels,(2560,1528))

    def test_no_usage(self):
        self.usage=False
        s=self.cards()
        self.send(self.plan(s))
        self.assertIn('输入 未知 / 输出 未知',self.d.last_usage)

    def test_browser_ui_no_duplicate(self):
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        self.addCleanup(ui.close)
        s=self.grant(cls='Chrome_WidgetWin_1')
        self.feed(s)
        self.d.configure(SERVICE)
        ui.mode.set(CLOUD)
        ui.selection={s.label}
        ui.q.set('刚才GPT说了什么')
        with patch('studio.messagebox.askokcancel',side_effect=AssertionError('duplicate')):
            ui.prepare()
            self.assertFalse(self.packets)
            self.assertIn('无历史图',ui.note.get())
            ui.send()
            root.after(850,root.quit)
            root.mainloop()
        self.assertEqual(len(self.packets),1)
        self.assertIn(self.marker,ui.answer.get('1.0','end'))
        self.assertIn('输入 70 / 输出 19',ui.receipt.cget('text'))

    def test_clear_context(self):
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        self.addCleanup(ui.close)
        s=self.cards()
        self.send(self.plan(s,q='现在该怎么做'))
        p=self.plan(s,q='为什么')
        self.assertTrue(p.context)
        ui.clear_turn()
        self.assertFalse(self.d.result or self.d.preview)
        self.assertTrue(s.current)
        self.assertFalse(self.plan(s,q='为什么').context)
        with self.assertRaises(Blocked):
            self.send(p)
