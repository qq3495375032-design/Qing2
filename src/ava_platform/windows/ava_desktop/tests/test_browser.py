"""No browser, screen pixels, window titles or credentials needed."""
import ctypes as ct
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from contextlib import ExitStack

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'desktop'))
import vision as v


class Browser(TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        self.t=v.Target(708175,509331,100,'Chrome_WidgetWin_1')
        self.style=0x00200000
        self.cloak=0
        self.selected=0
        self.black=False
        self.rows=120
        self.draws=0
        def rect(_,r):
            r._obj.right=220
            r._obj.bottom=120
            return 1
        def cloak(h,attr,p,sz):
            p._obj.value=self.cloak
            return 0
        def select(dc,bitmap):
            prev=self.selected
            self.selected=bitmap
            return prev or 4
        def pixels(dc,bmp,y,h,buf,info,usage):
            if self.selected==bmp:
                raise AssertionError('bitmap still selected')
            self.draws+=1
            buf.raw=(b'\0\0\0\0' if self.black else b'\x11\x44\xcc\0')*(220*120)
            return self.rows
        def mock(obj,name,fn):
            return stack.enter_context(patch.object(obj,name,side_effect=fn))
        mock(v,'identify',lambda h:self.t)
        mock(v,'monitors',lambda:[(0,0,1000,800)])
        mock(v.win,'get_window_identity',lambda h:dict(source_hwnd=h,source_pid=self.t.pid,source_process_create_time=self.t.birth))
        mock(v.win,'try_get_window_title',lambda h:(True,'Fixture'))
        self.layer=(0,0,0)
        def layered(h,key,alpha,flags):
            ok,alpha._obj.value,flags._obj.value=self.layer
            return ok
        mock(v.u,'GetLayeredWindowAttributes',layered)
        mock(v.u,'GetWindowLongW',lambda h,i:self.style)
        mock(v.u,'GetWindowRect',rect)
        mock(v.u,'GetClientRect',rect)
        mock(ct.windll.dwmapi,'DwmGetWindowAttribute',cloak)
        for name in ('ClientToScreen','IsWindowVisible','IsWindow','GetWindowDC','PrintWindow','ReleaseDC'):
            mock(v.u,name,lambda *a:1)
        mock(v.u,'IsIconic',lambda h:0)
        mock(v.win.gdi32,'CreateCompatibleDC',lambda h:2)
        mock(v.win.gdi32,'CreateCompatibleBitmap',lambda *a:3)
        mock(v.win.gdi32,'SelectObject',select)
        mock(v.win.gdi32,'GetDIBits',pixels)
        for name in ('DeleteObject','DeleteDC'):
            mock(v.win.gdi32,name,lambda h:1)
        self.desktop=mock(v.win.ImageGrab,'grab',AssertionError('screen fallback'))
        self.h=v.Hub()
        self.addCleanup(self.h.reset_all)
        self.s=self.h.grant(self.t,True,v.DENY)

    def test_render_flag_delivers_live_preview(self):
        self.h.sample(self.s)
        self.assertIsNotNone(self.s.current,self.s.status)
        first=self.s.current.frame_id
        self.h.sample(self.s)
        self.assertNotEqual(self.s.current.frame_id,first)
        self.assertGreater(self.s.current.decode_rgb().getpixel((50,40))[0],190)
        self.assertFalse(self.s.memory or self.s.ring._frames or self.s.index.events)
        self.assertEqual(self.draws,2)
        self.desktop.assert_not_called()

    def test_real_transparency_and_cloak_still_block(self):
        for bits in (0x20,0x80000):
            self.style=0x200000|bits
            self.h.sample(self.s)
            self.assertIn('透明',self.s.status)
            self.assertFalse(self.s.current)
        self.style=0x200000
        self.cloak=1
        self.h.sample(self.s)
        self.assertIn('隐藏',self.s.status)
        self.assertEqual(self.draws,0)

    def test_black_and_partial_fail_closed_then_recover(self):
        self.black=True
        self.h.sample(self.s)
        self.assertIn('黑帧',self.s.status)
        self.assertFalse(self.s.current)
        self.black=False
        self.rows=20
        self.h.sample(self.s)
        self.assertIn('未返回图像',self.s.status)
        self.assertFalse(self.s.current)
        self.rows=120
        self.h.sample(self.s)
        self.assertIsNotNone(self.s.current)
        self.desktop.assert_not_called()

    def test_layered_opacity(self):
        self.style=0x80000
        for self.layer in ((1,254,2),(1,255,3),(0,255,2)):
            self.h.sample(self.s)
            self.assertFalse(self.s.current)
        self.layer=(1,255,2)
        self.h.sample(self.s)
        self.assertTrue(self.s.current)
        self.assertEqual(self.draws,1)
