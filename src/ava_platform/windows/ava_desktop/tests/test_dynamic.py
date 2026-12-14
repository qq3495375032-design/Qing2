from test_5142 import Flow, SERVICE, ASK, DENY, Blocked, Studio, CLOUD, Layout, tk, Image, v
from unittest.mock import patch
from contextlib import redirect_stderr
import io
import studio


class Dynamic(Flow):
    def test_config_window(self):
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        self.addCleanup(ui.close)
        s=self.cards()
        p=self.plan(s)
        ui.mode.set(CLOUD)
        ui.configure()
        next(w for w in root.winfo_children() if isinstance(w,tk.Toplevel)).destroy()
        self.d.configure(SERVICE)
        self.assertIs(self.d.preview,p)
        self.assertEqual(s.policy,ASK)
        self.assertTrue(s.frames())
        self.assertEqual(ui.mode.get(),CLOUD)
        ui.offline()
        self.assertEqual(s.policy,DENY)
        self.assertFalse(s.frames())

    def test_slow_browser(self):
        s=self.grant(cls='Chrome_WidgetWin_1')
        self.feed(s)
        p=self.plan(s)
        self.feed(s,'blue')
        self.delay(p,lambda:setattr(self,'time',self.time+19))
        self.assertEqual(self.payload()[1],[p.items[0].data])
        self.assertIn(self.marker,self.d.visible())
        self.time+=14
        self.assertIn(self.marker,self.d.visible())
        self.time+=107
        self.assertNotIn(self.marker,self.d.visible())
        self.assertIsNone(self.d.result)

    def test_placement_changed(self):
        s=self.grant()
        self.feed(s)
        p=self.plan(s)
        self.feed(s,'blue',pos=Layout((0,0,20,20),(0,0,20,20)))
        with self.assertRaisesRegex(Blocked,'遮挡'):
            self.send(p)
        self.assertFalse(self.packets)

    def test_timeout(self):
        s=self.grant()
        self.feed(s)
        p=self.plan(s)
        self.time+=21
        self.feed(s,'blue')
        with self.assertRaisesRegex(Blocked,'20 秒'):
            self.send(p)
        self.assertFalse(self.packets)

    def test_serial(self):
        with patch.object(v.u,'SetWinEventHook',return_value=1):
            watch=v.BoundaryWatch(self.d)
            watch.serial[101]=0
            watch.callback(1,0x800C,101,0,0,0,0)
            self.assertEqual(watch.serial[101],0)
            watch.callback(1,0x8001,101,0,0,0,0)
            self.assertEqual(watch.serial[101],1)

    def test_dark(self):
        im=Image.new('RGB',(400,300),'black')
        im.putpixel((0,0),(255,255,255))
        self.assertTrue(v.win._is_mostly_black(im))
        im.paste('white',(22,22,82,26))
        self.assertFalse(v.win._is_mostly_black(im))

    def test_console(self):
        out=io.StringIO()
        try:
            raise ValueError('PRIVATE_MARKER')
        except ValueError as exc:
            with redirect_stderr(out):
                studio.report_ui_error(type(exc),exc.__traceback__)
        self.assertIn('test_dynamic.py:',out.getvalue())
        self.assertNotIn('PRIVATE_MARKER',out.getvalue())

    def test_quick_permission(self):
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        self.addCleanup(ui.close)
        s=self.grant(policy=DENY)
        self.feed(s)
        ui.selection={s.label}
        ui.q.set('该点哪个')
        with patch('studio.messagebox.askokcancel',return_value=False):
            ui.allow_ask()
        self.assertTrue(s.current)
        self.assertEqual(s.policy,DENY)
        with patch('studio.messagebox.askokcancel',return_value=True):
            ui.allow_ask()
        self.assertEqual(ui.q.get(),'该点哪个')
        self.assertEqual(s.policy,ASK)
        self.assertTrue(s.memory)
        self.assertFalse(s.current or self.packets)
