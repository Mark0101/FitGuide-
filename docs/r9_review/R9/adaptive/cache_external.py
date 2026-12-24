"""Prepare public side-view detector results once. Keep image data outside the archive."""
import sys,threading,argparse,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/'base/focus'))
from detector import cv2,np,load,ROOT,detect
local=threading.local()

def source(folder,i):return folder/'data/raw/side'/f'side_person{i}.mp4'
def key(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(task):
    a,i=task
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    p=source(a.root,i)
    dest=a.cache/f'{i}.npz'
    sig=key(p)+a.dig
    if dest.exists():
        with np.load(dest,allow_pickle=False) as d:
            assert d['signature'].item()==sig
            return len(d['ptr'])-1
    v=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert v.isOpened()
    fps=v.get(cv2.CAP_PROP_FPS)
    assert fps>=15.
    offsets=[0]
    det=[]
    try:
        n=int(v.get(cv2.CAP_PROP_FRAME_COUNT))
        for ix in range(n):
            ok,frame=v.read()
            if not ok:raise IOError('Video decode failed')
            results=detect(local.net,frame)
            det.append(results)
            offsets.append(offsets[-1]+len(results))
    finally:v.release()
    temp=dest.with_suffix('.part.npz')
    np.savez_compressed(temp,dets=np.concatenate(det),ptr=offsets,rate=fps,signature=sig)
    temp.replace(dest)
    return len(det)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--workers',default=4,type=int)
    a=parser.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    a.dig=key(ROOT/'models/rtmdet_nano_end2end.onnx')+key(ROOT/'focus/detector.py')+key(ROOT/'rtmpose.py')
    cv2.setNumThreads(1)
    st=time.perf_counter()
    n=0
    with ThreadPoolExecutor(a.workers) as pool:
        for j,f in enumerate(as_completed([pool.submit(prepare,(a,i)) for i in range(1,21)]),1):
            n+=f.result()
            print(j,n,round(time.perf_counter()-st,1),flush=True)
