"""Cache detection and pose evidence once, before any target choices. Local working data only."""
from pathlib import Path
import sys,time,json,argparse,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from squat_mix import local,open_video,observe,cv2,np,ROOT,load

def cases(calib,split,kind):
    keys=sorted(json.loads((calib/'public_labels'/'splits'/f'{split}_keys.json').read_text()))
    for view in ('side','diagonal'):
        if kind=='single':
            for k in keys:
                if k.endswith('_'+view):yield k,None,False
            continue
        bad=[k for k in keys if k.endswith('_bad_'+view)]
        good=[k for k in keys if k.endswith('_good_'+view)]
        for i,key in enumerate(bad):
            other=next(good[(i+j)%len(good)] for j in range(1,len(good)+1) if key.split('_squat_')[0]!=good[(i+j)%len(good)].split('_squat_')[0])
            yield key,other,bool((i+(view=='side'))%2)

def cache_file(src,kind,key):return src/kind/(key+'.npz')

def build(item):
    kind,(key,other,side)=item
    inputs=[args.calib/'videos_squat'/(k+'.mp4') for k in (key,other) if k]
    sig=hashlib.sha256((stamp+str(side)+str([(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in inputs])).encode()).hexdigest()
    dst=cache_file(args.cache,kind,key)
    if dst.exists():
        with np.load(dst,allow_pickle=False) as z:
            assert z['sig'].item()==sig,'Please use a fresh cache directory'
            return len(z['t'])
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    net=local.net
    caps=[open_video(p) for p in inputs]
    clock=[];ptr=[0];bbox=[];colors=[];pose=[];hidden=[]
    try:
        n=int(min(v.get(cv2.CAP_PROP_FRAME_COUNT) for v in caps))
        duration=n/15
        for i in range(n):
            if not all(v.grab() for v in caps):raise IOError('frame missing')
            if i%2:continue
            t=i/15
            images=[]
            for v in caps:
                ok,bgr=v.retrieve()
                if not ok:raise IOError('decode failed')
                images.append(cv2.resize(bgr,(360,640),interpolation=cv2.INTER_AREA) if other else bgr)
            gap=bool(other) and duration/2-1<=t<duration/2+1
            if gap:images[0].fill(114)
            img=np.concatenate(images[::-1] if side else images,axis=1) if other else images[0]
            b,c=observe(net,img)
            clock.append(t);hidden.append(gap);ptr.append(ptr[-1]+len(b));bbox.append(b);colors.append(c)
            pose.extend(net.estimate(img,[box])[0][0] for box in b)
        tmp=dst.with_suffix('.part.npz')
        np.savez_compressed(tmp,t=clock,ptr=ptr,hidden=hidden,side=side,duration=duration,
                            dims=img.shape[:2][::-1],box=np.concatenate(bbox),c=np.concatenate(colors),
                            pose=np.asarray(pose,dtype='f').reshape(-1,17,3),sig=sig)
        tmp.replace(dst)
    finally:
        for cap in caps:cap.release()
    return len(clock)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('calib',type=Path)
    ap.add_argument('cache',type=Path)
    ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    todo=[]
    for kind in ('mix','single'):
        (args.cache/kind).mkdir(exist_ok=True,parents=True)
        for split in ('val','test'):todo.extend((kind,x) for x in cases(args.calib,split,kind))
    stamp=''.join(hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'observe.py',ROOT/'rtmpose.py',*sorted((ROOT/'models').glob('*.onnx'))])
    st=time.perf_counter()
    n=0
    with ThreadPoolExecutor(args.workers) as pool:
        for j,f in enumerate(as_completed([pool.submit(build,k) for k in todo]),1):
            n+=f.result()
            print(j,len(todo),n,round(time.perf_counter()-st,1),flush=True)
