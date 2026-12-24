"""Offline R6 tests. No webcam or personal data needed."""
from pathlib import Path
import sys,json,tempfile,hashlib,unittest
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
from monitor import Parallel,Grouped,group,new_clips,np
from review import mark,valid,load_queue,HEADER
from check import BOX,COLOR,standing,FakeDetector

def read(p):return json.loads(p.read_text(encoding='utf8'))

class R6(unittest.TestCase):
    def test_hashes(self):
        for folder in ['focus','delay','audit','challenge']:
            for path in (ROOT/folder).glob('*.json'):
                for n,h in read(path).get('sha256',{}).items():
                    p=(HERE if folder=='focus' else ROOT)/n
                    self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),h,str(p))
    def test_ambiguous(self):
        nested=np.array([[0,0,100,200,.3],[15,60,80,189,.24]],'f')
        self.assertEqual(len(group(nested)),1)
        nested[1,[0,2]]+=100
        self.assertEqual(len(group(nested)),2)
    def test_supplements_expire_without_refresh(self):
        p=standing()
        tr=Grouped('side','group')
        tr.observe(0.,BOX,COLOR,[p],lambda j:True,None,0)
        c=COLOR[0].copy()
        anchor=tr.selector.memory.copy()
        def get(name):return BOX[0],c,p,.32
        def missing(t):return tr.observe(t,BOX[:0],COLOR[:0],[],lambda j:False,get)
        for i in range(1,7):
            missing(i/7.5)
            self.assertEqual(tr.source,'weak')
            self.assertEqual(len(tr.selector.trusted),1)
            np.testing.assert_array_equal(tr.selector.memory,anchor)
        missing(7/7.5)
        self.assertIsNone(tr.box)
        self.assertEqual(tr.last_strong,0.)
        tr.reset()
        missing(1.)
        self.assertIsNone(tr.box)
    def test_no_low_score_initialization(self):
        tr=Parallel(FakeDetector(),'side')
        img=np.zeros((350,210,3),'uint8')
        weak=np.column_stack((BOX,[.32]))
        strong=np.column_stack((BOX,[.90]))
        with patch('monitor.detect',return_value=weak):
            with self.assertRaises(ValueError):tr.step(0.,img,[.32,.45])
        with patch('monitor.detect',return_value=strong):
            tr.step(.13,img,[.32,.45])
            self.assertEqual(tr.state,'locked')
        with patch('monitor.detect',return_value=weak):
            self.assertEqual(tr.step(.26,img),[])
            self.assertEqual(tr.state,'missing')
            self.assertIsNone(tr.box)
            self.assertEqual(tr.reviewer.state,'locked')
    def test_queue_and_labels(self):
        def e(s):return ('shallow_depth',{'bottom_s':s})
        self.assertEqual(new_clips([e(1)],[e(1.3),e(3),e(3.2)]),[e(3)])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'out.csv'
            tr=Parallel(None,'side',path)
            tr.review_hits=[e(2.),('forward_lean',{'bottom_s':2.15})]
            self.assertEqual(tr.finalize()['counts']['queue_rows'],1)
            rows=load_queue(path)
            self.assertEqual(len(rows),1)
            self.assertEqual(list(rows[0]),HEADER)
            self.assertFalse(valid(rows[0]))
            for key in '1234455':mark(rows[0],ord(key))
            self.assertTrue(valid(rows[0]))
            mark(rows[0],ord('1'))
            self.assertEqual(rows[0]['unclear'],'1')
            self.assertEqual(rows[0]['shallow_depth'],'')
            with self.assertRaises(FileExistsError):tr.finalize()
    def test_scores(self):
        baseline=read(ROOT/'lock/guard_scores.json')
        tables=[read(HERE/f) for f in ('results.json','group.json')]
        queue=read(HERE/'queue.json')
        for kind in ('single','mix'):
            for split in ('test','val'):
                q=queue[kind][split]
                self.assertLessEqual(q['novel_reps'],q['rows'])
                self.assertLessEqual(q['rows'],q['extra_flags'])
                for table in tables:
                    for k in ('shallow_depth','forward_lean'):
                        ref=baseline[kind][split]['verified'][k]
                        self.assertEqual(table[kind][split]['base'][k],ref)
                        for record in table[kind][split].values():
                            r=record[k]
                            self.assertEqual(r['n'],ref['n'])
                            self.assertEqual(r['positives'],r['tp']+r['fn'])
                            self.assertEqual(r['false_alerts'],r['extra']+r['fp'])
                            self.assertAlmostEqual(2*r['tp']/(r['tp']+r['positives']+r['false_alerts']),r['strict_f1'])
if __name__=='__main__':unittest.main(verbosity=2)
