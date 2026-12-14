from test_5142 import Flow

class HistoryFollowup(Flow):
    def test_one_source_multiple_frames(self):
        s=self.cards()
        history=self.plan(s,q='刚才发生了什么')
        self.assertGreater(len(history.items),1)
        self.send(history)
        self.assertIn(self.marker,self.plan(s,q='为什么').context)
        self.d.boundary(s.label,'reset')
        self.assertFalse(self.d.previous((s.label,)))
