"""Prepare private replay logs from videos, with optional local R7 detection memoization."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,argparse,threading,json
from evidence9 import Capture,ROOT,load_cpu,detect,np
from benchmark import PoseMemo,key,cv2
from build import split
from internal import first
local=threading.local()

def cast(x):
    if hasattr(x,'tolist'):return x.tolist()
    raise TypeError(type(x))

def replay(a,k):
    if not hasattr(local,'net'):local.net=load_cpu()
    file=a.videos/(k+'.mp4')
    inv=a.inv[k]
    if key(file)!=inv['sha256']:raise ValueError('video mismatch '+k)
    dets={};net=local.net
    if a.memo is not None and (a.memo/(k+'_det.npz')).exists():
        sig=inv['sha256']+a.stamp
        net=PoseMemo(local.net,a.memo/(k+'_pose.npz'),sig)
        with np.load(a.memo/(k+'_det.npz'),allow_pickle=False) as z:
            assert str(z['sig'])==sig
            b,ptr=z['det'],z['ptr']
            dets={int(i):b[ptr[j]:ptr[j+1]] for j,i in enumerate(z['ids'])}
    v=cv2.VideoCapture(str(file),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert v.isOpened() and abs(v.get(5)-15)<.01 and int(v.get(7))==inv['frames']
    session=Capture(net,solo_review=a.solo_review);out=[];due=0.
    try:
        for i in range(inv['frames']):
            if not v.grab():raise IOError(file)
            t=i/15.
            if t+1e-6<due:continue
            ok,img=v.retrieve();assert ok
            net.index=i
            d=dets[i] if i in dets else detect(local.net,img)
            click=None
            if not out:
                click=first(net,img,d)
                if click is None:due=t+1/7.5;continue
                due=t
            ev=session.step(t,img,click,det=d)
            filtered=[{f:e[f] for f in ('bottom_s','emitted_s','r81_research','quality','results','after_gap','interrupted','provisional_history') if f in e} for e in ev if e.get('results')]
            out.append(dict(session.latest,events=filtered))
            if session.state=='expired':break
            due+=session.period()
    finally:v.release()
    payload=dict(sha=inv['sha256'],frames=out,extra=session.extra_pose,solo_review=a.solo_review)
    (a.output/(k+'.json')).write_text(json.dumps(payload,default=cast,allow_nan=False),encoding='utf8')
    return k,len(out),session.extra_pose

def main():
    p=argparse.ArgumentParser();p.add_argument('videos',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--memo',type=Path);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--solo-review',action='store_true')
    p.add_argument('--groups',nargs='+',choices=['train','val','test'],default=['val','test'])
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
    a.inv=json.loads((ROOT/'results/inventory.json').read_bytes())['safe12']
    a.stamp=''.join(key(p) for p in (ROOT/'base/focus/detector.py',ROOT/'base/rtmpose.py',*sorted((ROOT/'base/models').glob('*.onnx'))))
    files=sorted((k for k in a.inv if split(k) in a.groups),key=lambda k:(a.groups.index(split(k)),not k.endswith('diagonal'),k))
    with ThreadPoolExecutor(a.workers) as pool:
        for row in pool.map(lambda k:replay(a,k),files):print(*row,flush=True)
if __name__=='__main__':main()
