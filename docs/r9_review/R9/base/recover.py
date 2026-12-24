"""Short occlusion recovery from the previously tracked subject; no future frames."""
import sys, argparse, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parent))
from extract_rtm import load,Track

class Recover:
    def __init__(self,net):
        self.net=net
        self.last=None
        self.lost=0
        self.identity=None
    def update(self,frame,p,num):
        if self.identity!=num:
            self.last=None
            self.identity=num
        if np.any(p[:,2]>0):
            self.last=p
            self.lost=0
            return p
        self.lost+=1
        if self.last is None or self.lost>4: return p
        # Reject competing people instead of propagating into a crowded scene.
        boxes=self.net.detect_persons(frame)
        if sum((boxes[:,3]-boxes[:,1])>.22*frame.shape[0])>1: return p
        prev=self.last
        pts=prev[[5,6,11,12,13,14,15,16],:2]
        mid=pts.mean(0)
        scale=max(float(np.ptp(pts[:,1])),.31*frame.shape[0])
        box=mid+np.array([[-.50,-.70],[.50,.67]])*scale
        new=self.net.estimate(frame,[box.ravel()])[0][0]
        joints=[5,6,11,12,13,14,15,16]
        if np.median(new[joints,2])<.38: return p
        delta=np.linalg.norm(new[joints,:2]-pts,axis=1)
        if np.median(delta)>.27*scale or np.min(new[[11,12],2])<.20: return p
        self.last=new
        return new

class LiveTrack:
    def __init__(self,net):
        self.track=Track(net)
        self.recover=Recover(net)
    def update(self,frame):
        p,num=self.track.update(frame)
        return self.recover.update(frame,p,num),num

tls=threading.local()
def run(path):
    if not hasattr(tls,'net'): tls.net=load(args.models)
    rec=Recover(tls.net)
    with np.load(path) as z:
        t,x,ids=z['t'],z['pose'],z['ids']
    v=cv2.VideoCapture(str(args.calib/'videos_squat'/(path.stem+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert v.isOpened()
    filled=[]
    for i,p in enumerate(x):
        if i: assert v.grab()
        assert v.grab()
        if not p[:,2].any():
            ok,frame=v.retrieve()
            assert ok
        else: frame=None
        filled.append(rec.update(frame,p,ids[i]))
    v.release()
    out=np.stack(filled)
    np.savez_compressed(args.out/path.name,t=t,pose=out,ids=ids)
    return int(sum(out[:,:,2].max(1)>0)-sum(x[:,:,2].max(1)>0))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('calib','models','cache','out'): ap.add_argument(name,type=Path)
    args=ap.parse_args()
    assert args.cache.resolve()!=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    n=0
    with ThreadPoolExecutor(6) as pool:
        for i,added in enumerate(pool.map(run,sorted(args.cache.glob('*.npz'))),1):
            n+=added
            print(i,'clips recovered',n,'samples',flush=True)
