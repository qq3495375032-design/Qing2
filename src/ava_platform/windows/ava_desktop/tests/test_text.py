from unittest.mock import patch
import tkinter as tk
import time
from test_5142 import Flow, SERVICE, DENY, Blocked, Studio, CLOUD
from request_flow import TEXT_SYSTEM


class TextOnly(Flow):
    def test_no_source_and_no_vision(self):
        self.d.configure(SERVICE)
        question='请解释什么是光合作用'
        p=self.d.prepare([],question)
        self.assertEqual(p.kind,'text')
        self.assertFalse(p.items or p.labels)
        with self.assertRaises(Blocked):
            self.d.begin(p)
        self.send(p)
        payload=self.packets[0][1]
        self.assertEqual(payload['messages'],[
            {'role':'system','content':TEXT_SYSTEM},
            {'role':'user','content':[{'type':'text','text':question}]}])
        self.assertIn(self.marker,self.d.visible())
        self.time+=60
        self.assertIn(self.marker,self.d.visible())
        self.assertFalse(self.grabs or self.d.images or self.d.packets)
        self.assertEqual(self.d.budget.total_tokens,89)

    def test_private_and_history_not_included(self):
        s=self.grant(policy=DENY)
        self.feed(s,'red',b'PRIVATE_TITLE')
        self.feed(s,'blue',b'PRIVATE_TITLE')
        self.d.configure(SERVICE)
        self.send(self.d.prepare([s.label],'现在请给我写一首诗','纯文字'))
        self.assertTrue(self.packets)
        payload=str(self.packets[0])
        for token in ('PRIVATE_TITLE','image_url',s.label,'observation_integrity'):
            self.assertNotIn(token,payload)

    def test_offline_and_cancel(self):
        with self.assertRaisesRegex(Blocked,'模型配置'):
            self.d.prepare([],'你好')
        self.d.configure(SERVICE)
        p=self.d.prepare([],'你好')
        self.d.configure()
        with self.assertRaises(Blocked):
            self.send(p)
        self.assertFalse(self.packets)

    def test_browser_does_not_fallback(self):
        s=self.grant(cls='Chrome_WidgetWin_1')
        self.feed(s)
        self.d.configure(SERVICE)
        with self.assertRaisesRegex(Blocked,'用当前图预览'):
            self.d.prepare([s.label],'刚才发生了什么')
        self.assertFalse(self.packets)
        self.assertEqual(self.d.prepare([s.label],'画面上写了什么').kind,'current')

    def test_no_receipt(self):
        self.usage=False
        self.d.configure(SERVICE)
        self.send(self.d.prepare([],'你好'))
        self.assertEqual(self.d.budget.total_estimated_tokens,250)
        self.assertEqual(self.d.budget.total_unreported_calls,1)

    def test_home_and_reply(self):
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        try:
            ui.chat_btn.invoke()
            self.d.configure(SERVICE)
            ui.mode.set(CLOUD)
            ui.q.set('请介绍一下中国历史')
            ui.prepare()
            self.assertEqual(ui.shown.kind,'text')
            self.assertIn(TEXT_SYSTEM,ui.prompt.get('1.0','end'))
            with patch('studio.messagebox.askokcancel',return_value=True):
                ui.send()
            root.after(900,root.quit)
            root.mainloop()
            self.assertTrue(self.marker)
            self.assertIn(self.marker,ui.answer.get('1.0','end'))
            self.assertFalse(self.grabs or self.d.sources)
        finally:
            ui.close()
