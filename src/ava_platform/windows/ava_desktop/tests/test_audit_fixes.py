"""Offline regression tests for v5.14.2 audit fixes (0 paid API calls)."""
import http.client
import json
import threading
import time
import tkinter as tk
from unittest.mock import patch

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"desktop"))
import studio
from test_5142 import Flow, SERVICE, ASK, Blocked, Studio, CLOUD, Config, Target, v


class AuditFixes(Flow):
    def test_detect_dpi_after_win_capture(self):
        self.assertTrue(studio.detect_dpi())

    def test_structured_fenced_and_compat_payload(self):
        s = self.cards()
        self.reply = json.dumps({'current': ['第一步：先看题干', {'提示': '点右边确认'}]}, ensure_ascii=False)
        self.send(self.plan(s))
        vis = self.d.visible()
        self.assertIn('第一步：先看题干', vis)
        self.assertIn('提示：点右边确认', vis)
        body = self.packets[-1][1]
        self.assertEqual(body['max_tokens'], 1600)
        self.assertNotIn('enable_thinking', body)

        # Fenced JSON preceded by prose
        self.reply = '好的，分析如下：\n```JSON\n{"current": "请点击右下角按钮"}\n```'
        self.send(self.plan(s))
        self.assertIn('请点击右下角按钮', self.d.visible())

        # Secret inside list field must drop the entire field
        self.reply = json.dumps({'current': ['安全文字', SERVICE.key]})
        self.send(self.plan(s))
        self.assertIsNone(self.d.result)
        self.assertNotIn(SERVICE.key, self.d.visible())

        # DashScope / Qwen endpoints keep enable_thinking=False
        qwen = Config('https://test.invalid/v1', 'qwen3.5-flash', SERVICE.key)
        self.d.configure(qwen)
        self.d.grant(s.target, True, ASK)
        self.feed(s)
        self.reply = '{"current": "ok"}'
        self.send(self.d.prepare([s.label], '现在'))
        self.assertIs(self.packets[-1][1].get('enable_thinking'), False)

    def test_cancel_during_connect_unblocks_fast(self):
        s = self.cards()
        p = self.plan(s)
        started = threading.Event()
        release_connect = threading.Event()
        self.addCleanup(release_connect.set)

        def hung_connect(conn):
            started.set()
            release_connect.wait(5)
            raise TimeoutError('simulated connect timeout')

        with patch.object(http.client.HTTPConnection, 'connect', hung_connect):
            job = self.d.begin(p, approved=True)
            t0 = time.perf_counter()
            worker = threading.Thread(target=job.run, daemon=True)
            worker.start()
            self.assertTrue(started.wait(2))
            job.cancel()
            worker.join(1.5)
            elapsed = time.perf_counter() - t0
        self.assertFalse(worker.is_alive())
        self.assertLess(elapsed, 1.5)
        self.assertIsNone(self.d.job)
        self.assertEqual(self.d.budget.total_calls, 0)
        self.assertEqual(self.d.budget.total_reserved_calls, 0)
        self.assertFalse(self.packets)

    def test_browser_expiry_notice_persists_across_ticks(self):
        s = self.grant(cls='Chrome_WidgetWin_1')
        self.feed(s)
        root = tk.Tk()
        root.withdraw()
        ui = Studio(root, self.d, testing=True)
        self.addCleanup(ui.close)
        self.send(self.plan(s))
        ui.tick()
        self.assertIn(self.marker, ui.answer.get('1.0', 'end'))

        # Advance past 120s expiry and run multiple ticks
        self.time += 121
        ui.tick()
        self.assertIsNone(self.d.result)
        self.assertIn('临时回答已清除', ui.answer.get('1.0', 'end'))
        ui.tick()
        self.assertIn('临时回答已清除', ui.answer.get('1.0', 'end'))
        ui.clear()
        self.assertEqual(ui.answer.get('1.0', 'end').strip(), '')

    def test_preview_expiry_reason_preserved_in_modal(self):
        s = self.grant(cls='Chrome_WidgetWin_1')
        self.feed(s)
        root = tk.Tk()
        root.withdraw()
        ui = Studio(root, self.d, testing=True)
        self.addCleanup(ui.close)
        self.d.configure(SERVICE)
        ui.mode.set(CLOUD)
        ui.selection = {s.label}
        ui.q.set('现在')
        ui.prepare()
        self.assertIsNotNone(ui.shown)

        self.time += 16
        self.feed(s, 'blue')
        ui.tick()
        ui.send()
        self.assertIn('仅当前画面预览已过期', ui.note.get())
        self.assertNotIn('请先重新生成清单', ui.note.get())
        self.assertFalse(self.packets)

    def test_choices_filters_desktop_and_uncapturable(self):
        fake_rows = [
            {'hwnd': 1, 'pid': 10, 'process_create_time': 100, 'title': 'Program Manager', 'sensitive': False},
            {'hwnd': 2, 'pid': 20, 'process_create_time': 200, 'title': 'Cloaked App', 'sensitive': False},
            {'hwnd': 3, 'pid': 30, 'process_create_time': 300, 'title': 'Normal Chrome', 'sensitive': False},
        ]
        targets = {
            1: Target(1, 10, 100, 'Progman'),
            2: Target(2, 20, 200, 'Windows.UI.Core.CoreWindow'),
            3: Target(3, 30, 300, 'Chrome_WidgetWin_1'),
        }

        def fake_layout(t, monitor):
            if t.hwnd == 2:
                raise Blocked('系统隐藏了窗口')
            return None

        with patch.object(v.win, 'list_windows', return_value=fake_rows), \
             patch.object(v, 'identify', side_effect=lambda h: targets[h]), \
             patch.object(v, 'layout', side_effect=fake_layout):
            got = v.choices()
        self.assertEqual([t.hwnd for t, _ in got], [3])
