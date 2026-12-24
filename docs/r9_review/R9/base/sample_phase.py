"""Local evaluation only. Select alternating frames BEFORE detection. No training or video writes."""
import json,sys,time,threading,argparse,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from extract_rtm import load
from recover import LiveTrack
local=threading.local()

def extract(clip):
    video=args.calib/'videos_squat'/(clip+'.mp4')
    out=args.cache/(clip+'.npz')
    h=hashlib.sha256((stamp+str(video.stat().st_size)+str(video.stat().st_mtime_ns)).encode()).hexdigest()
    if out.exists():
        with np.load(out,allow_pickle=False) as a:
            if 'stamp' not in a or a['stamp'].item()!=h:raise ValueError('Use a fresh cache folder')
            return len(a['t'])
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    tracker=LiveTrack(local.net)
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    t,pose,ids=[],[],[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        assert cap.isOpened() and abs(fps-15)<.01
        i=0
        while cap.grab():
            if i%2==args.offset:
                ok,img=cap.retrieve()
                if not ok:raise RuntimeError('Failed to decode')
                p,ident=tracker.update(img)
                pose.append(p);ids.append(ident);t.append(i/fps)
            i+=1
        assert i==int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) and len(t)>0
    finally:cap.release()
    tmp=out.with_suffix('.partial.npz')
    np.savez_compressed(tmp,t=t,pose=pose,ids=ids,stamp=h)
    tmp.replace(out)
    return len(t)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('calib',type=Path)
    ap.add_argument('cache',type=Path)
    ap.add_argument('--workers',type=int,default=5)
    ap.add_argument('--offset',type=int,choices=[0,1],default=1)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    args.cache.mkdir(exist_ok=True,parents=True)
    stamp=str(args.offset)+''.join(hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'recover.py',ROOT/'extract_rtm.py',ROOT/'rtmpose.py',*sorted((ROOT/'models').glob('*.onnx'))])
    keys=[]
    for split in ('val','test'):
        keys.extend(c for c in json.loads((args.calib/'public_labels'/'splits'/(split+'_keys.json')).read_text()) if not c.endswith('_front'))
    assert len(set(keys))==len(keys)
    start=time.perf_counter()
    samples=0
    print('start',len(keys),flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for j,f in enumerate(as_completed([pool.submit(extract,c) for c in keys]),1):
            samples+=f.result()
            print(j,'/',len(keys),'samples',samples,'elapsed',round(time.perf_counter()-start,1),flush=True)
