from pathlib import Path
from unittest.mock import patch
import os
from test_5142 import Flow, ASK, DENY, Blocked
from glass import Glass
import vision as v

class ProductTests(Flow):
    def test_codex_package(self):
        with patch.object(v,'package_family',return_value=v.CODEX_FAMILY),patch.object(v.k,'QueryFullProcessImageNameW',return_value=0):
            digest,product=v.app_identity(os.getpid())
        self.assertTrue(digest)
        self.assertEqual(product,'Codex')
        self.assertEqual(v.desktop_product(Path('Codex.exe'),''),'')
        self.assertEqual(v.desktop_product(Path('Codex.exe'),'OpenAI.Codex_2p2nqsd0c76g0'),'Codex')
        self.assertEqual(v.desktop_product(Path('chrome.exe'),v.CODEX_FAMILY),'')
    def test_anti_product(self):
        for product in ('Antigravity','Antigravity IDE'):
            filename=product+'.exe'
            self.assertEqual(v.desktop_product(Path.home()/'AppData'/'Local'/'Programs'/product/filename,''),product)
            self.assertFalse(v.desktop_product(Path.home()/'Downloads'/filename,''))
    def test_desktop_window_optin(self):
        ui=Glass(self.d)
        for name in ('Codex','Antigravity','Antigravity IDE'):
            t=v.Target(800001,300001,101,'Chrome_WidgetWin_1','apphash',desktop_name=name)
            s=self.d.grant(t,True,ASK)
            self.assertFalse(s.memory or s.book or t.safe)
            self.feed(s)
            row=ui.snapshot({})['rows'][0]
            self.assertEqual(row['name'],name)
            self.assertTrue(row['localOption'])
            ui.command(dict(op='openLocal',label=s.label,epoch=s.epoch,minutes=15,consent=True))
            self.feed(s)
            self.assertTrue(s.book.events and s.local_only)
            self.assertFalse(s.book.auto or s.book.ocr)
            self.assertEqual(s.policy,DENY)
            self.feed(s,stamp=b'NEW')
            self.assertFalse(s.book or s.memory or s.local_only)
            self.d.remove(s.label)
        self.assertFalse(self.packets)
    def test_unknown_chrome_remains_blocked(self):
        for product,app in [('Codex',''),('Chrome','hash'),('Edge','hash'),('','hash')]:
            t=v.Target(800001,300001,101,'Chrome_WidgetWin_1',app,desktop_name=product)
            self.assertFalse(t.local_session)
