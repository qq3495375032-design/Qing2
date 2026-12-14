"""Exercise the user-facing controls with fake metadata and synthetic pixels only."""
from types import SimpleNamespace
from unittest.mock import patch
from test_5142 import Flow,Target,DENY,Studio,tk
import studio


class QuickStart(Flow):
    def setUp(self):
        super().setUp()
        self.root=tk.Tk()
        self.root.attributes('-alpha',0.0)
        self.ui=Studio(self.root,self.d,testing=True)
        self.ui.watch=SimpleNamespace(handles=[1,2],serial={},close=lambda:None)
        self.addCleanup(self.ui.close)
        self.t=Target(812123,41321,123,'Notepad')
        for p in (patch.object(studio,'choices',return_value=[(self.t,'Sample Game')]),
                  patch.object(studio,'identify',return_value=self.t),
                  patch.object(studio.messagebox,'askokcancel',side_effect=AssertionError('unexpected modal'))):
            p.start()
            self.addCleanup(p.stop)
        self.root.update()

    def wait_tick(self):
        self.root.after(280,self.root.quit)
        self.root.mainloop()

    def pick(self):
        self.ui.welcome_btn.invoke()
        dlg=self.ui.permissions
        dlg.win.attributes('-alpha',0.0)
        self.root.update()
        dlg.search.set('Game')
        self.root.update()
        self.assertTrue(dlg.start.instate(['disabled']))
        x,y,w,h=dlg.tree.bbox('0','name')
        dlg.tree.event_generate('<ButtonPress-1>',x=x+10,y=y+h//2)
        dlg.tree.event_generate('<ButtonRelease-1>',x=x+10,y=y+h//2)
        self.root.update()
        self.assertFalse(dlg.start.instate(['disabled']))
        self.assertFalse(self.grabs or self.d.sources)
        return dlg

    def test_click_name_start_pause_stop(self):
        self.assertTrue(self.ui.welcome_btn.winfo_ismapped())
        dlg=self.pick()
        dlg.start.invoke()
        s=next(iter(self.d.sources.values()))
        self.assertEqual(self.ui.selection,{s.label})
        self.assertFalse(s.memory)
        self.assertEqual(s.policy,DENY)
        self.d.sample(s)
        self.wait_tick()
        self.assertIn('实时观察中',self.ui.status.get())
        self.assertTrue(self.ui.canvas.image)
        self.assertTrue(self.ui.canvas.winfo_ismapped())
        self.ui.pause_btn.invoke()
        self.wait_tick()
        self.assertFalse(self.ui.canvas.image)
        self.ui.pause_btn.invoke()
        self.d.sample(s)
        self.wait_tick()
        self.assertEqual(len(self.grabs),2)
        self.ui.stop_btn.invoke()
        self.wait_tick()
        self.assertFalse(self.d.sources or self.packets)
        self.assertTrue(self.ui.welcome_btn.winfo_ismapped())

    def test_demo_no_hardware(self):
        self.ui.try_btn.invoke()
        self.wait_tick()
        self.assertIn('演示中',self.ui.status.get())
        self.assertFalse(self.grabs or self.packets)
        self.assertTrue(self.ui.canvas.image)

    def test_filter_cannot_leave_hidden_grant(self):
        dlg=self.pick()
        dlg.search.set('absent')
        self.assertFalse(dlg.checked)
        dlg.start.invoke()
        self.assertFalse(self.d.sources or self.grabs)
        dlg.close()
