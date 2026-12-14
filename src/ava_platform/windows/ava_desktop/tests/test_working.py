from test_5142 import Flow, SERVICE, DENY, ASK, Blocked, Studio, CLOUD, tk, scene
import working as w
import time, tracemalloc
from unittest.mock import patch


class Memory(Flow):
    def start(self,ttl=15,policy=ASK):
        s=self.grant(policy=policy)
        self.d.tier(s.label,ttl)
        self.feed(s)
        return s

    def put(self,s,kind,value,task='力学',**kw):
        return self.d.note_event(s.label,s.epoch,task,kind,value,**kw)

    def test_ttl(self):
        for ttl in (5,15,30):
            s=self.start(ttl)
            e=self.put(s,'标记','当时值')
            self.time=(e.start+ttl*60000-1)/1000
            self.d.expire_books()
            self.assertIn(e.id,s.book.events)
            self.time+=.002
            self.d.expire_books()
            self.assertFalse(s.book.events)
            self.d.remove(s.label)

    def test_static_rapid_pressure(self):
        s=self.start(30)
        for _ in range(12):
            self.feed(s)
        self.assertEqual(len(s.book.events),1)
        self.feed(s,'blue')
        self.feed(s,'red')
        self.assertIn('瞬变',[e.kind for e in s.book.events.values()])
        self.put(s,'弹窗','短暂错误')
        for i in range(220):
            s.book.put(self.d.now(),'变化',str(i))
        self.assertIn('短暂错误',[e.value for e in s.book.events.values()])
        for i in range(250):
            self.put(s,'错误','异常'*40)
        self.assertLessEqual(s.book.size(),w.MAX_BYTES)
        self.assertLessEqual(len(s.book.events),w.MAX_ROWS)
        self.assertLessEqual(sum(e.protected for e in s.book.events.values()),16)
        self.assertLessEqual(len(s.frames()),24)

    def test_resume_after_chat_clear(self):
        s=self.start()
        b=self.grant(2,cls='Chrome_WidgetWin_1',policy=DENY)
        self.feed(b,stamp=b'BROWSER_NEVER')
        self.put(s,'目标','三道题')
        self.put(s,'进度','完成1/3')
        self.put(s,'待办','第二题符号')
        self.d.configure(SERVICE)
        self.send(self.plan(s))
        prior=self.marker
        self.d.invalidate()
        self.time+=600
        for i in range(28):
            self.feed(s,'blue' if i%2 else 'red')
        p=self.d.prepare([s.label],'那第二题呢')
        self.assertEqual(p.kind,'recall')
        self.assertLessEqual(len(p.memory_text.encode()),60)
        self.assertIn('完成1/3',p.text)
        self.assertIn('第二题符号',p.text)
        self.assertTrue(all('FRAME_EXPIRED' in h.state for h in p.hits))
        self.send(p)
        body=str(self.packets[-1])
        for value in ('第二题符号','完成1/3'):
            self.assertIn(value,body)
        for value in ('BROWSER_NEVER',prior,'image_url'):
            self.assertNotIn(value,body)
        self.assertIn(self.marker,self.d.visible())
        self.assertEqual(len(self.packets),2)
        self.assertFalse(self.d.prepare([s.label],'现在该怎么做').hits)
        self.assertFalse(self.d.prepare([s.label],'为什么又是负数',purpose='仅当前').hits)

    def test_recall_missing(self):
        s=self.start(30)
        self.put(s,'错误','E13')
        self.time+=600
        self.put(s,'错误','E14')
        p=self.d.prepare([s.label],'十分钟前的错误')
        self.assertIn('E13',p.text)
        self.assertNotIn('E14',p.text)
        self.send(p)
        self.assertIn('无法复核',self.d.visible())
        with self.assertRaisesRegex(Blocked,'缺证'):
            self.d.prepare([s.label],'十分钟前角落的小字是什么')
        self.assertFalse(self.packets)

    def test_correction(self):
        s=self.start()
        original=self.put(s,'结论','38')
        child=self.put(s,'推断','大于35',deps=(original.id,))
        with self.assertRaises(Blocked):
            self.put(s,'结论','33',correct=999)
        new=self.put(s,'结论','33',correct=original.id)
        self.assertEqual(original.superseded_by,new.id)
        self.assertEqual(child.validity,'待复核')
        self.assertTrue(s.book.tasks['力学'].review)
        p=self.d.prepare([s.label],'结论',purpose='回溯')
        self.assertNotIn('38',p.text)
        self.assertIn('33',p.text)
        self.put(s,'结论','37')
        self.assertEqual(new.validity,'有效')

    def test_private_downgrade(self):
        s=self.start(policy=DENY)
        self.put(s,'标记','DENY_PRIVATE')
        self.d.configure(SERVICE)
        with self.assertRaises(Blocked):
            self.d.prepare([s.label],'标记',purpose='回溯')
        self.d.tier(s.label,5)
        self.assertFalse(s.book.events)
        self.d.tier(s.label,0)
        self.assertTrue(s.memory and not s.book)
        self.d.disable_memory()
        self.assertFalse(s.memory or s.book or self.packets)
        self.d.pause(True)
        self.feed(s)
        self.assertFalse(s.frames())

    def test_trim(self):
        s=self.start()
        a=self.put(s,'标记','REMOVE_PRIVATE')
        self.put(s,'标记','KEEP_PUBLIC')
        self.d.configure(SERVICE)
        p=self.d.prepare([s.label],'回溯标记')
        new=self.d.omit(p,a.id)
        with self.assertRaises(Blocked):
            self.send(p)
        self.send(new)
        self.assertNotIn('REMOVE_PRIVATE',str(self.packets)+self.d.debug)
        self.assertIn('KEEP_PUBLIC',str(self.packets))

    def test_boundary_late(self):
        s=self.start()
        self.put(s,'待办','第二题')
        self.d.configure(SERVICE)
        p=self.d.prepare([s.label],'那第二题呢')
        self.delay(p,lambda:self.put(s,'待办','第三题'))
        self.assertFalse(self.d.result)
        self.assertEqual(self.d.budget.total_calls,1)
        p=self.d.prepare([s.label],'继续任务')
        self.feed(s,stamp=b'B')
        self.feed(s)
        with self.assertRaises(Blocked):
            self.send(p)
        self.assertFalse(s.book.events and any(e.kind=='待办' for e in s.book.events.values()))
        self.d.reset_all()
        self.assertFalse(self.d.sources or self.d.result or self.d.preview)

    def test_expired_preview(self):
        s=self.start(5)
        self.put(s,'待办','检查')
        self.d.configure(SERVICE)
        p=self.d.prepare([s.label],'继续任务')
        self.time+=301
        with self.assertRaises(Blocked):
            self.send(p)
        self.assertFalse(self.packets)
        self.d.remove(s.label)
        self.assertFalse(self.d.preview)

    def test_limits_search(self):
        s=self.start(30)
        tracemalloc.start()
        try:
            for i in range(230):
                self.put(s,'标记','任务进展'+str(i))
            start=time.perf_counter()
            for i in range(100):
                p=self.d.prepare([s.label],'回溯标记')
            latency=(time.perf_counter()-start)*10
            peak=tracemalloc.get_traced_memory()[1]
            print('Recall benchmark (tracemalloc enabled) mean ms:',round(latency,3),'peak bytes:',peak,'rows:',len(s.book.events),'memory bound:',len(p.memory_text.encode()))
        finally:
            tracemalloc.stop()
        self.assertLessEqual(len(p.hits),5)
        self.assertLessEqual(len(p.memory_text.encode()),400)
        self.assertFalse(self.packets or self.grabs)

    def test_work_ui(self):
        root=tk.Tk()
        root.withdraw()
        ui=Studio(root,self.d,testing=True)
        self.addCleanup(ui.close)
        ui.start_demo(DENY)
        ui.work_btn.invoke()
        panel=ui.notebook
        panel.tier.set('工作记忆 15 分钟')
        panel.apply()
        self.d.feed(panel.s,scene(5))
        panel.task.set('工程力学')
        panel.kind.set('待办')
        panel.value.set('第二题符号')
        panel.add()
        ui.q.set('为什么又是负数')
        ui.prepare()
        self.assertIn('第二题符号',ui.prompt.get('1.0','end'))
        self.assertFalse(ui.shown.items)
        ui.send()
        root.after(450,root.quit)
        root.mainloop()
        self.assertIn('第二题符号',ui.answer.get('1.0','end'))
        ui.disable_books()
        self.assertFalse(panel.s.book or self.d.preview or self.d.result)
        self.assertFalse(self.packets)
    def test_omit_then_why(self):
        s=self.start()
        a=self.put(s,'错误','NEVER_RESEND')
        self.put(s,'错误','KEEP_ITEM')
        self.d.configure(SERVICE)
        p=self.d.omit(self.d.prepare([s.label],'回溯错误'),a.id)
        self.send(p)
        q=self.d.prepare([s.label],'为什么')
        self.assertNotIn('NEVER_RESEND',q.text)
        self.assertIn('KEEP_ITEM',q.text)
        self.assertFalse(q.context)
        self.send(q)
        self.assertNotIn('NEVER_RESEND',str(self.packets))

    def test_clear_inflight(self):
        s=self.start()
        self.put(s,'标记','ONE_TIME')
        self.d.configure(SERVICE)
        p=self.d.prepare([s.label],'回溯标记')
        self.delay(p,self.d.reset_all)
        self.assertFalse(self.d.result or self.d.preview or self.d.sources)
        self.assertEqual(self.d.budget.total_calls,1)
        s=self.start()
        with self.assertRaises(Blocked):
            self.d.prepare([s.label],'回溯标记')
        self.assertEqual(len(self.packets),1)

    def test_no_ttl_extension(self):
        s=self.start(5)
        e=self.put(s,'结论','33')
        self.time+=280
        self.put(s,'待办','第二题符号')
        s.book.confirm_task('力学',self.d.now())
        self.time+=21
        self.d.expire_books()
        self.assertNotIn(e.id,s.book.events)
        self.assertNotIn('33',self.d.prepare([s.label],'继续任务').text)

    def test_review(self):
        s=self.start()
        e=self.put(s,'结论','38')
        self.put(s,'结论','33',correct=e.id)
        with self.assertRaises(Blocked):
            self.d.prepare([s.label],'继续任务')
        s.book.confirm_task('力学',self.d.now())
        self.assertIn('33',self.d.prepare([s.label],'继续任务').text)
        with self.assertRaises(Blocked):
            self.d.prepare([s.label],'那第二题呢')

    def test_mixed_isolation(self):
        s=self.start()
        b=self.grant(2)
        self.feed(b)
        self.put(s,'待办','DO_NOT_MIX')
        self.d.configure(SERVICE)
        with self.assertRaises(Blocked):
            self.d.prepare([s.label,b.label],'继续任务',purpose='继续任务')
        p=self.d.prepare([s.label,b.label],'现在')
        self.assertFalse(p.hits)
        self.send(p)
        self.assertNotIn('DO_NOT_MIX',str(self.packets))
        self.d.remove(b.label)
        self.assertFalse(self.d.visible())

    def test_privacy_during_observation(self):
        s=self.start()
        self.put(s,'标记','PRIVATE_SEED')
        self.d.prepare([s.label],'回溯标记')
        self.d.provider=lambda *args:(_ for _ in ()).throw(Blocked('隐私保护已阻止采集'))
        self.d.sample(s)
        self.assertFalse(s.frames() or s.book.events or s.book.tasks or self.d.preview or self.d.result)
        self.assertNotIn('PRIVATE_SEED',self.d.debug)
        self.assertFalse(self.packets)

    def test_prediction_safety(self):
        s=self.start()
        fact=self.put(s,'结论','33')
        self.put(s,'预测','38',deps=(fact.id,))
        p=self.d.prepare([s.label],'继续任务')
        self.assertIn('33',p.text)
        self.assertNotIn('38',p.text)
        self.assertFalse(self.packets)

    def test_30_minute_stream(self):
        s=self.start(30)
        self.put(s,'错误','FIRST_FAULT')
        for minute in range(1,31):
            self.time=minute*60+1
            self.feed(s,'blue' if minute%2 else 'red')
            if minute==29:
                self.assertIn('FIRST_FAULT',self.d.prepare([s.label],'29分钟前的错误').text)
        self.assertFalse(any(e.value=='FIRST_FAULT' for e in s.book.events.values()))
        self.assertLessEqual(len(s.frames()),24)
        self.assertFalse(self.packets)

    def test_no_pure_bypass(self):
        s=self.start()
        self.put(s,'标记','PRIVATE_TEXT')
        self.d.configure(SERVICE)
        with self.assertRaises(Blocked):
            self.d.prepare([s.label],'回溯','纯文字',purpose='回溯')
        p=self.d.prepare([s.label],'回溯','纯文字')
        self.assertFalse(p.hits or p.context or p.items)
        self.assertNotIn('PRIVATE_TEXT',p.text)

    def test_choice_and_keyword(self):
        s=self.start()
        self.put(s,'标记','摩擦系数')
        for i in range(8):
            self.put(s,'标记','无关'+str(i))
        p=self.d.prepare([s.label],'回溯摩擦系数')
        self.assertIn('摩擦系数',p.hits[0].line)
        self.assertFalse(self.d.prepare([s.label],'现在',purpose='仅当前').hits)
