"""No media or network access. Exercise the new policies with deterministic observations."""
from pathlib import Path
import sys,unittest,hashlib,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import Rate,Adaptive,FileTrial,select_boxes,np,GraceLean
from check import BOX,FakeDetector
from timing import pair

FRAME=np.zeros((350,210,3),'uint8')
STRONG=np.column_stack([BOX,[.85]]).astype('f')
WEAK=np.column_stack([BOX,[.32]]).astype('f')
POINT=[.32,.45]

def read(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))

class TestAdaptive(unittest.TestCase):
    def test_person_state(self):
        a=Adaptive(FakeDetector(),'side',solo=True)
        b=Adaptive(FakeDetector(),'side',solo=True)
        self.assertEqual(a.rate.period(BOX[0]),1/7.5)
        self.assertEqual(a.rate.period(BOX[0]*.75),1/12)
        self.assertEqual(b.rate.period(BOX[0]*.75),1/7.5)
        a.reset()
        self.assertEqual(a.rate.period(None),1/7.5)
        with self.assertRaises(ValueError):Adaptive(None,'side',carry=True)
    def test_overlap_and_weak(self):
        boxes=np.vstack([STRONG,STRONG+[4,0,4,0,0]])
        self.assertEqual(len(select_boxes(boxes,350,False,True)[0]),2)
        self.assertEqual(len(select_boxes(boxes,350,True,True)[0]),1)
        self.assertEqual(len(select_boxes(WEAK,350,False,True)[0]),0)
        self.assertEqual(len(select_boxes(WEAK,350,True,False)[0]),0)
        with self.assertRaises(ValueError):Adaptive(FakeDetector(),'side').step(0.,FRAME,POINT,det=boxes)
        session=Adaptive(FakeDetector(),'side',solo=True)
        session.step(0.,FRAME,POINT,det=WEAK)
        self.assertEqual(session.weak_seeds,1)
        session.step(.13,FRAME,det=WEAK)
        self.assertEqual(session.state,'missing')
        comp=FileTrial(FakeDetector(),'side')
        comp.step(0.,FRAME,POINT,det=WEAK)
        comp.step(.13,FRAME,det=WEAK)
        self.assertEqual(comp.state,'locked')
    def test_no_refresh_from_carry(self):
        session=Adaptive(FakeDetector(),'side',solo=True,carry=True)
        session.step(0.,FRAME,POINT,det=STRONG)
        for j in range(1,7):session.step(j/7.5,FRAME,det=WEAK)
        self.assertEqual(len(session.primary.selector.trusted),1)
        self.assertEqual(session.provisional,6)
        self.assertEqual(session.last_clear,0.)
        session.step(7/7.5,FRAME,det=WEAK)
        self.assertEqual(session.state,'missing')
        session.reset()
        self.assertIsNone(session.last_clear)
    def test_segments_and_resets(self):
        s=Adaptive(FakeDetector(),'side')
        s.step(0.,FRAME,POINT,det=STRONG)
        f=s.primary.fb.scorer
        self.assertIsInstance(f.lean,GraceLean)
        self.assertIsInstance(f.depth.primary.segment,GraceLean)
        f.lean.drop=.1
        f.lean.reset()
        self.assertIsNone(f.lean.drop)
        s.step(.2,FRAME,det=np.vstack((STRONG,STRONG)))
        self.assertIsNone(s.primary.fb.scorer)
    def test_matches(self):
        times=[(1.,1.5,2.),(3.,3.5,4.)]
        events=[dict(bottom_s=t,emitted_s=t+.3,results={'shallow_depth':{'hit':False}}) for t in (1.45,1.6,4.3)]
        rec=pair(times,events,'shallow_depth')
        self.assertEqual(len(rec['linked']),1)
    def test_reports(self):
        for file in ['internal.json','external.json']:
            for n,h in read(file)['sha256'].items():
                self.assertEqual(hashlib.sha256((HERE/n).read_bytes()).hexdigest(),h,n)
        for s,n in [('val',192),('test',241)]:
            for m,r in read('internal.json')[s].items():
                for task in ('shallow_depth','forward_lean'):
                    t=r[task]
                    self.assertEqual(t['n'],n)
                    self.assertEqual(t['tp']+t['fn'],t['positives'])
                    self.assertAlmostEqual(t['strict_f1'],2*t['tp']/(t['tp']+t['positives']+t['false_alerts']))
                    self.assertEqual(t['audit']['if_hide_low']['tp'],t['tp']-t['low_tp'])
        for k in ('12','15'):
            new=read('external.json')['file_'+k]['agreement']
            ref=read('v11_timing.json')['v11' if k=='15' else 'v11_hz12']
            for task in new:
                for field in ('events','matched','flags','within_200ms'):
                    self.assertEqual(new[task][field],ref[task][field],(k,task,field))
if __name__=='__main__':unittest.main(verbosity=2)
