"""Extract every available source frame using ONE track. Store only the resulting 15 Hz poses locally."""
import sys,hashlib,time,json,argparse,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
import cv2
from extract_rtm import load
from recover import LiveTrack
local=threading.local()

def run(key):
    video=args.calib/'videos_squat'/(key+'.mp4')
    out=args.cache/(key+'.npz')
    sig=hashlib.sha256((stamp+str(video.stat().st_mtime_ns)+str(video.stat().st_size)).encode()).hexdigest()
    if out.exists():
        with np.load(out,allow_pickle=False) as a:
            if 'stamp' not in a or a['stamp'].item()!=sig:raise ValueError('Use a fresh 15 Hz cache folder')
            return len(a['t'])
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    tracker=LiveTrack(local.net)
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    t,ps,ids=[],[],[]
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        assert cap.isOpened() and abs(fps-15)<.01
        while cap.grab():
            ok,img=cap.retrieve()
            assert ok
            p,i=tracker.update(img)
            t.append(len(t)/fps);ps.append(p);ids.append(i)
        assert len(t)==int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) and len(t)>0
    finally:cap.release()
    tmp=out.with_suffix('.partial.npz')
    np.savez_compressed(tmp,t=t,pose=ps,ids=ids,stamp=sig)
    tmp.replace(out)
    return len(t)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('calib',type=Path)
    ap.add_argument('cache',type=Path)
    ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    args.cache.mkdir(exist_ok=True,parents=True)
    stamp=''.join(hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'recover.py',ROOT/'extract_rtm.py',ROOT/'rtmpose.py',*sorted((ROOT/'models').glob('*.onnx'))])
    keys=[c for s in ['val','test'] for c in json.loads((args.calib/'public_labels'/'splits'/f'{s}_keys.json').read_text()) if not c.endswith('_front')]
    start=time.perf_counter()
    samples=0
    with ThreadPoolExecutor(args.workers) as pool:
        for j,f in enumerate(as_completed([pool.submit(run,c) for c in keys]),1):
            samples+=f.result()
            print(j,'/',len(keys),'samples',samples,'elapsed',round(time.perf_counter()-start,1),flush=True)
