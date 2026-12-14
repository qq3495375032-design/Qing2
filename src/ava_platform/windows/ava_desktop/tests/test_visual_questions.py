import tkinter as tk
from unittest.mock import patch
from test_5142 import Flow, Studio, CLOUD, Blocked, SERVICE, DENY
from request_flow import route


class VisualQuestions(Flow):
    def test_language(self):
        for q in ('该点哪个？','帮我看看','这个弹窗怎么关','界面上的字什么意思','下一步呢','这是什么'):
            self.assertEqual(route(q),'current',q)
        for q in ('上一帧写了什么','刚弹出来的是什么','刚那个呢','刚才发生了什么'):
            self.assertEqual(route(q),'history',q)
        for q in ('中国历史','现在几点','你好','现在请写一首诗'):
            self.assertEqual(route(q),'text',q)
        self.assertEqual(route('跟刚才相比有什么变化？'),'mixed')
        self.assertEqual(route('刚才发生了什么','纯文字'),'text')
        self.assertEqual(route('不用看图，介绍一下屏幕','随问看图'),'text')

    def test_attached(self):
        s=self.cards()
        self.d.configure(SERVICE)
        p=self.d.prepare([s.label],'嗯？','随问看图')
        self.assertEqual(len(p.items),1)
        self.assertFalse(self.packets)
        self.send(p)
        self.assertIn('image_url',str(self.packets))
        p=self.d.prepare([s.label],'刚才呢','随问看图')
        self.assertEqual(p.kind,'history')
        self.assertTrue(all(i.role=='历史' for i in p.items))

    def test_toggle(self):
        s=self.grant(mem=False,policy=DENY)
        self.feed(s)
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        try:
            ui.selection={s.label}
            with patch('studio.messagebox.askokcancel',return_value=True):
                ui.toggle_memory()
                self.assertTrue(s.memory)
                self.assertIsNone(s.current)
                self.assertEqual(s.policy,DENY)
                self.feed(s)
                self.feed(s,'blue')
                self.assertEqual(len(s.frames()),2)
                ui.toggle_memory()
                self.assertFalse(s.memory or s.frames())
                b=self.grant(2,cls='Chrome_WidgetWin_1')
                ui.selection={b.label}
                ui.toggle_memory()
                self.assertFalse(b.memory)
                self.assertIn('仅支持当前',ui.note.get())
        finally:
            ui.close()

    def test_plain_mixed(self):
        s=self.cards()
        self.reply='这是普通回答'
        self.send(self.plan(s,q='刚才和现在'))
        self.assertIn(self.reply,self.d.visible())
        self.time+=6
        self.assertIn(self.reply,self.d.visible())
        self.assertIn('过时',self.d.visible())

    def test_answer_field(self):
        s=self.cards()
        self.reply='{"answer":"点右边"}'
        self.send(self.plan(s))
        self.assertIn('点右边',self.d.visible())
    def test_chat_preview(self):
        s=self.grant(cls='Chrome_WidgetWin_1')
        self.feed(s)
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        self.addCleanup(ui.close)
        ui.selection={s.label}
        self.d.configure(SERVICE)
        ui.mode.set(CLOUD)
        q='GPT 刚才说了什么？'
        ui.q.set(q)
        ui.prepare()
        self.assertEqual(ui.shown.kind,'current')
        self.assertIn('无历史图',ui.note.get())
        self.assertFalse(self.packets)
        ui.current_btn.invoke()
        p=ui.shown
        self.assertEqual(p.kind,'current')
        self.assertEqual(p.question,q)
        self.assertEqual(ui.kind.get(),'自动')
        self.assertFalse(self.packets)
        self.assertEqual(len(p.items),1)
        self.assertEqual(ui.go.cget('text'),'确认发送给模型')
        with patch('studio.messagebox.askokcancel',return_value=True):
            ui.go.invoke()
        root.after(800,root.quit)
        root.mainloop()
        prompt,images=self.payload()
        self.assertIn(q,prompt)
        self.assertIn('仅提供当前图',prompt)
        self.assertEqual(images,[p.items[0].data])
        self.assertIn(self.marker,self.d.visible())

    def test_chat_language(self):
        for q in ('屏幕上GPT刚刚说了什么','这段回复有问题吗','GPT说了什么'):
            self.assertEqual(route(q),'current')
        self.assertEqual(route('GPT刚才说了什么'),'history')
        self.assertEqual(route('GPT是什么'),'text')
        self.assertEqual(route('屏幕上GPT刚刚说了什么','纯文字'),'text')

    def test_chat_denied(self):
        s=self.grant(cls='Chrome_WidgetWin_1',policy=DENY)
        self.feed(s)
        self.d.configure(SERVICE)
        with self.assertRaisesRegex(Blocked,'允许逐次询问'):
            self.d.prepare([s.label],'GPT刚才说了什么','当前')
        self.assertFalse(self.packets)
