"""Extract a single tracked squat subject from side or diagonal videos at 7.5 Hz."""
from pathlib import Path
import csv, argparse, threading, time, sys, hashlib
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rtmpose import Rtmpose
tls=threading.local()

class Track:
    def __init__(self,model):
        self.net=model
        self.last=None
        self.misses=0
        self.id=0

    def update(self,frame):
        boxes=self.net.detect_persons(frame)
        w,h=frame.shape[1],frame.shape[0]
        boxes=boxes[(boxes[:,3]-boxes[:,1])>.22*h]
        if len(boxes):
            area=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
            center=(boxes[:,:2]+boxes[:,2:])/2
            if self.last is None:
                score=area/(1+5*np.linalg.norm(center/[w,h]-.5,axis=1))
                if len(score)>1 and np.sort(score)[-2]>.78*score.max():
                    return self.lost()
                self.id+=1
            else:
                b=self.last
                overlap=np.maximum(0,np.minimum(boxes[:,2:],b[2:])-np.maximum(boxes[:,:2],b[:2])).prod(1)
                score=overlap/(area+np.prod(b[2:]-b[:2])-overlap+1e-4)
                if score.max()<.2 or (len(score)>1 and np.sort(score)[-2]>.8*score.max()):
                    return self.lost()
            box=boxes[score.argmax()]
            key=self.net.estimate(frame,[box])[0][0]
            if np.median(key[[5,6,11,12,13,14,15,16],2])>=.25:
                self.last=box
                self.misses=0
                return key,self.id
        return self.lost()

    def lost(self):
        self.misses+=1
        if self.misses>=5: self.last=None
        return np.zeros((17,3),'f'),self.id

def load(folder):
    return Rtmpose(folder/'rtmdet_nano_end2end.onnx',folder/'rtmpose_m_end2end.onnx',preserve_aspect=True)

def extract(k):
    dst=args.out/(k+'.npz')
    if dst.exists():
        with np.load(dst) as z:
            if z['signature'].item()==sig: return len(z['t']),int((z['pose'][:,:,2].max(1)>0).sum())
    if not hasattr(tls,'net'): tls.net=load(args.models)
    tracker=Track(tls.net)
    video=cv2.VideoCapture(str(args.calib/'videos_squat'/(k+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    if not video.isOpened(): raise IOError(k)
    fps=video.get(cv2.CAP_PROP_FPS)
    assert abs(fps-15)<.01
    poses,ids,ts=[],[],[]
    i=0
    while video.grab():
        if i%2==0:
            ok,bgr=video.retrieve()
            if not ok: raise IOError(k)
            key,num=tracker.update(bgr)
            poses.append(key)
            ids.append(num)
            ts.append(i/fps)
        i+=1
    assert i==int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    video.release()
    xy=np.array(poses)
    tmp=dst.with_suffix('.part.npz')
    np.savez_compressed(tmp,t=ts,pose=xy,ids=ids,signature=sig)
    tmp.replace(dst)
    return len(ts),int((xy[:,:,2].max(1)>0).sum())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('calib',type=Path)
    ap.add_argument('models',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    paths=[Path(__file__),Path(__file__).with_name('rtmpose.py')]+[args.models/n for n in ('rtmdet_nano_end2end.onnx','rtmpose_m_end2end.onnx')]
    sig=hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()
    with open(args.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        clips=sorted({r['clip_id'] for r in csv.DictReader(f) if r['view'] in ('side','diagonal')})
    start=time.perf_counter()
    count=good=0
    with ThreadPoolExecutor(args.workers) as pool:
        for i,(n,g) in enumerate(pool.map(extract,clips),1):
            count+=n
            good+=g
            print(time.strftime('%H:%M:%S'),i,'/',len(clips),'sampled',count,'tracked',good,'elapsed',round(time.perf_counter()-start,1),flush=True)
