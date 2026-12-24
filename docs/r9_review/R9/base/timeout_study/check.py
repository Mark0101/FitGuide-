"""Verify time boundaries, score arithmetic and the frozen input files. No datasets."""
import sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from extract_timeout import TimedLive,HOLD,FILL,ROOT,np
from recover import LiveTrack

class Fake:
    def __init__(self):self.box=True
    def detect_persons(self,img):
        return np.array([[40.,25.,180.,360.]]) if self.box else np.zeros((0,4))
    def estimate(self,img,box):
        p=np.ones((17,3),'f')
        p[:,0]=110
        p[:,1]=np.linspace(40,320,17)
        return np.array([p]),None

def check_clocks():
    blank=np.zeros((400,220,3),'uint8')
    for rate in [7.5,15,30]:
        net=Fake()
        a=TimedLive(net)
        b=LiveTrack(net)
        for j in range(1+round(rate*HOLD)+1):
            net.box=j==0 or j>round(rate*HOLD)
            out,identity=a.update(j/rate,blank)
            if rate==7.5:
                p,i=b.update(blank)
                assert identity==i and np.array_equal(p,out)
            if j==round(rate*HOLD):assert a.track.last is None
            else:assert a.track.last is not None
            assert bool(out[:,2].max())==(j<=round(rate*FILL) or net.box)
        assert identity==2
    net=Fake()
    a=TimedLive(net)
    a.update(0,blank)
    net.box=False
    for t in [.09,.31,.532]:
        assert a.update(t,blank)[0][:,2].any()
    assert not a.update(.535,blank)[0][:,2].any()
    assert a.track.last is not None
    a.update(.667,blank)
    assert a.track.last is None

def main():
    check_clocks()
    report=json.loads((HERE/'results.json').read_text(encoding='utf8'))
    for f,h in report['sha256'].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h,f
    for split in ('val','test'):
        data=report[split]
        assert data['timed']['tracking']['frames']==data['r4']['tracking']['frames']
        for k in ('shallow_depth','forward_lean'):
            for name in ('timed','r4'):
                m=data[name][k]
                assert m['n']==data[name]['tracking']['reps']
                assert m['positives']==m['tp']+m['fn']
                assert abs(m['strict_f1']-2*m['tp']/(m['tp']+m['positives']+m['fp']+m['extra']))<1e-12
            assert data[k+'_change']['delta_strict_f1']==data['timed'][k]['strict_f1']-data['r4'][k]['strict_f1']
    print('PASS timeout study timing, R4 parity at 7.5 Hz, frozen inputs, paired scores')
if __name__=='__main__':main()
