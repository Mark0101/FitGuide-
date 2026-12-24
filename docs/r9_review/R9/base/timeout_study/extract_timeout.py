"""R5 time-equivalent direct-track expiry and recovery, applied to 15 Hz footage."""
from pathlib import Path
import sys,json,hashlib,argparse,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import numpy as np
import cv2
from extract_rtm import Track,load

HOLD=5/7.5
FILL=4/7.5
EPS=1e-6
local=threading.local()

class TimedTrack(Track):
    def __init__(self,net):
        super().__init__(net)
        self.now=None
        self.confirmed=None
    def at(self,t,frame):
        if not np.isfinite(t) or (self.now is not None and t<=self.now):
            raise ValueError('Expected increasing finite frame timestamps')
        if self.confirmed is not None and t-self.confirmed>HOLD+EPS:
            self.last=None
        self.now=t
        p,num=super().update(frame)
        if not self.misses:self.confirmed=t
        return p,num
    def lost(self):
        self.misses+=1
        if self.confirmed is None or self.now-self.confirmed>=HOLD-EPS:self.last=None
        return np.zeros((17,3),'f'),self.id

class TimedLive:
    def __init__(self,net):
        self.net=net
        self.track=TimedTrack(net)
        self.last=None
        self.identity=None
    def update(self,t,frame):
        p,num=self.track.at(t,frame)
        if self.identity!=num:
            self.last=None
            self.identity=num
        if np.any(p[:,2]>0):
            self.last=p
            return p,num
        if self.last is None or self.track.confirmed is None or t-self.track.confirmed>FILL+EPS:
            return p,num
        # Same geometry, competition check and minimum confidence as R4 Recover.
        boxes=self.net.detect_persons(frame)
        if sum((boxes[:,3]-boxes[:,1])>.22*frame.shape[0])>1:return p,num
        pts=self.last[[5,6,11,12,13,14,15,16],:2]
        mid=pts.mean(0)
        scale=max(float(np.ptp(pts[:,1])),.31*frame.shape[0])
        box=mid+np.array([[-.50,-.70],[.50,.67]])*scale
        new=self.net.estimate(frame,[box.ravel()])[0][0]
        joints=[5,6,11,12,13,14,15,16]
        if np.median(new[joints,2])<.38:return p,num
        delta=np.linalg.norm(new[joints,:2]-pts,axis=1)
        if np.median(delta)>.27*scale or np.min(new[[11,12],2])<.20:return p,num
        self.last=new
        return new,num

def run(key):
    video=args.calib/'videos_squat'/(key+'.mp4')
    out=args.cache/(key+'.npz')
    sig=hashlib.sha256((stamp+str(video.stat().st_mtime_ns)+str(video.stat().st_size)).encode()).hexdigest()
    if out.exists():
        with np.load(out,allow_pickle=False) as a:
            if 'stamp' not in a or a['stamp'].item()!=sig:raise ValueError('Use a fresh timed cache')
            return len(a['t'])
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    tracker=TimedLive(local.net)
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    t,ps,ids,misses=[],[],[],[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        assert cap.isOpened() and abs(fps-15)<.01
        while cap.grab():
            ok,img=cap.retrieve()
            assert ok
            ti=len(t)/fps
            p,i=tracker.update(ti,img)
            t.append(ti);ps.append(p);ids.append(i);misses.append(tracker.track.misses)
        assert len(t)==int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) and len(t)>0
    finally:cap.release()
    tmp=out.with_suffix('.partial.npz')
    np.savez_compressed(tmp,t=t,pose=ps,ids=ids,stamp=sig,misses=misses)
    tmp.replace(out)
    return len(t)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('calib',type=Path)
    ap.add_argument('cache',type=Path)
    ap.add_argument('--workers',type=int,default=5,choices=range(1,6))
    args=ap.parse_args()
    cv2.setNumThreads(1)
    args.cache.mkdir(exist_ok=True,parents=True)
    stamp=''.join(hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'extract_rtm.py',ROOT/'rtmpose.py',*sorted((ROOT/'models').glob('*.onnx'))])
    keys=[c for s in ['val','test'] for c in json.loads((args.calib/'public_labels'/'splits'/f'{s}_keys.json').read_text()) if not c.endswith('_front')]
    assert len(keys)==len(set(keys))
    start=time.perf_counter()
    samples=0
    print('start',len(keys),'clips',flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for j,f in enumerate(as_completed([pool.submit(run,c) for c in keys]),1):
            samples+=f.result()
            print(j,'/',len(keys),'samples',samples,'elapsed',round(time.perf_counter()-start,1),flush=True)
