"""Offline checks of R5 appearance safeguards, feedback resets and frozen score tables."""
import hashlib,sys,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from check import BOX,COLOR,OTHER,standing,FakeDetector,read
from runtime import TargetSession,np
from verified import VerifiedStation,ConsensusStation
from return_guard import ReturnGuard

class Extra(unittest.TestCase):
    def test_veto_precedes_memory(self):
        for cls in [VerifiedStation,ConsensusStation]:
            tr=cls()
            p=standing()
            tr.start(0,BOX,COLOR,0,p)
            step=lambda t,c:tr.step(t,BOX,c,lambda j:True,[p])
            self.assertEqual(step(.13,OTHER),-1)
            self.assertEqual(tr.state,'uncertain')
            self.assertEqual(tr.time,0)
            np.testing.assert_array_equal(tr.memory,COLOR[0])
            self.assertEqual(len(tr.trusted),1)
            self.assertEqual(step(.26,COLOR),-1)
            self.assertEqual(step(.39,COLOR),0)
            self.assertEqual(tr.generation,2)
            self.assertEqual(step(4.5,COLOR),-1)
            self.assertFalse(tr.trusted)
    def test_mode_selection(self):
        img=np.zeros((350,210,3),'uint8')
        for mode,cls in [('history',VerifiedStation),('consensus',ConsensusStation)]:
            s=TargetSession(FakeDetector(),'side',station=True,guard=mode)
            s.step(0.,img,[.32,.45])
            self.assertIsInstance(s.selector,cls)
            self.assertEqual(s.state,'locked')
            s.step(.13,np.full_like(img,255))
            self.assertEqual(s.state,'uncertain')
            self.assertIsNone(s.feedback.scorer)
            self.assertIsNone(s.box)
            self.assertEqual(s.finish(),[])
        with self.assertRaises(ValueError):TargetSession(None,'side',guard='history')
    def test_manual_interruption(self):
        img=np.zeros((350,210,3),'uint8')
        s=TargetSession(FakeDetector(),'side',station=True,manual_return=True)
        s.step(0.,img,[.32,.45])
        s.step(.66,img)
        self.assertEqual(s.state,'expired')
        self.assertEqual(s.reason,'gap')
        self.assertEqual(s.step(.8,img),[])
        self.assertEqual(s.finish(),[])
        self.assertIsNone(s.feedback.scorer)
        s.step(.93,img,[.32,.45])
        self.assertEqual(s.state,'locked')
        self.assertIsNone(s.reason)
        guard=ReturnGuard(True)
        guard.check(0.,'locked',COLOR[0])
        self.assertEqual(guard.check(.13,'locked',OTHER[0]),'appearance')
        self.assertEqual(guard.check(.26,'locked',COLOR[0]),'appearance')
        self.assertEqual(ReturnGuard().check(0.,'ambiguous',None),'ambiguous')
    def test_tables(self):
        scale,guards,swap=[read(x+'.json') for x in ('scale','guard_scores','swap')]
        for report in [scale,guards,swap]:
            for n,h in report['sha256'].items():
                self.assertEqual(hashlib.sha256((HERE/n).read_bytes()).hexdigest(),h,n)
        for s in ('val','test'):
            for kind in ('single','mix'):
                self.assertEqual(scale[kind][s]['aligned'],guards[kind][s]['aligned'])
                for report in (scale,guards):
                    rows=report[kind][s]
                    for val in rows.values():
                        if not isinstance(val,dict):continue
                        self.assertLessEqual(val['expired_clips'],rows['scenes'])
                        for task in ('shallow_depth','forward_lean'):
                            r=val[task]
                            self.assertEqual(r['positives'],r['tp']+r['fn'])
                            self.assertLessEqual(r['matched'],r['n'])
                            self.assertEqual(r['false_alerts'],r['fp']+r['extra'])
                            self.assertAlmostEqual(2*r['tp']/(r['tp']+r['positives']+r['false_alerts']),r['strict_f1'])
            for gap in ('empty_0','empty_5'):
                for label,block in swap[s][gap].items():
                    self.assertEqual(block['trials'],block['ready'])
                    self.assertEqual(15*block['trials'],block['frames'])
                    for k in ('auto','confirm','change','verified','vote'):
                        self.assertLessEqual(block[k+'_any'],block['trials'])
                        self.assertLessEqual(block[k],15*block[k+'_any'])
                        self.assertGreaterEqual(block[k],block[k+'_any'])
                    if gap=='empty_5':self.assertEqual(block['change'],0)
if __name__=='__main__':unittest.main(verbosity=2)
