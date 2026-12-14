from test_5142 import Flow, ASK, DENY, SERVICE, Blocked
from vision import Target
from glass import Glass

class LocalWindow(Flow):
    def setup_target(self,cls='Qt5152QWindowIcon',app='dummy-app'):
        self.ui=Glass(self.d)
        s=self.d.grant(Target(800001,300001,101,cls,app),True,ASK)
        self.feed(s)
        self.ui.selected=[s.label]
        self.ui.focus=s.label
        return s

    def allow(self,s,**extra):
        a=dict(op='openLocal',label=s.label,epoch=s.epoch,consent=True,minutes=5)
        a.update(extra)
        self.ui.command(a)

    def test_game_and_policy(self):
        s=self.setup_target('NewGameClass')
        self.assertFalse(s.memory)
        self.allow(s)
        self.assertTrue(s.local_only and s.book and s.history_safe)
        self.assertIsNone(s.current)
        self.assertEqual(s.policy,DENY)
        self.feed(s)
        self.assertTrue(s.book.events)
        self.assertFalse(s.book.auto or s.book.ocr)
        self.ui.command(dict(op='policy',label=s.label,epoch=s.epoch,policy=ASK))
        self.assertFalse(s.book or s.current or s.memory or s.local_only or s.history_safe)
    def test_decline_or_stale(self):
        s=self.setup_target()
        for a in [dict(consent=False),dict(consent='yes'),dict(epoch=-1),dict(minutes=60)]:
            with self.assertRaises(Blocked):self.allow(s,**a)
        self.time=5
        with self.assertRaises(Blocked):self.allow(s)
        self.assertFalse(s.memory)
    def test_local_only(self):
        s=self.setup_target()
        self.d.configure(SERVICE)
        self.allow(s)
        self.feed(s)
        for q in ['现在','回溯','刚才发生了什么']:
            with self.assertRaises(Blocked):self.d.prepare([s.label],q)
        self.assertFalse(self.packets)
        self.d.configure()
        self.feed(s,'green')
        self.assertTrue(self.d.prepare([s.label],'回溯').hits)
    def test_no_browser(self):
        for cls in ['Chrome_WidgetWin_1','MozillaWindowClass','IEFrame','Chrome_RenderWidgetHostHWND','#32770']:
            s=self.setup_target(cls)
            with self.assertRaises(Blocked):self.allow(s)
            self.d.remove(s.label)
        s=self.setup_target(app='')
        with self.assertRaises(Blocked):self.allow(s)
    def test_no_tier_upgrade(self):
        s=self.setup_target()
        with self.assertRaises(Blocked):self.d.tier(s.label,5)
        self.allow(s)
        self.feed(s)
        with self.assertRaises(Blocked):self.d.tier(s.label,30)
        self.assertFalse(s.book.auto)
    def test_title_changed_before_first_frame(self):
        s=self.setup_target()
        self.allow(s)
        self.feed(s,stamp=b'NEW')
        self.assertFalse(s.book or s.memory or s.history_safe or s.local_only)
    def test_pause_clear(self):
        s=self.setup_target()
        self.allow(s)
        self.feed(s)
        self.d.pause(True)
        self.d.pause(False)
        self.assertFalse(s.book or s.memory or s.local_only)
    def test_title_changed_after_note(self):
        s=self.setup_target()
        self.allow(s)
        self.feed(s)
        self.d.note_event(s.label,s.epoch,'力学','待办','第二题符号')
        self.assertTrue(self.d.prepare([s.label],'那第二题呢').hits)
        self.feed(s,stamp=b'NEW')
        self.assertFalse(s.book or s.local_only or self.d.preview)
