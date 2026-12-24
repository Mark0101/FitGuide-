"""Supplement R5 evidence only where a locked station could need a second look."""
from pathlib import Path
import sys,time,argparse,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from detector import (np,cv2,center,pose_ok,VerifiedStation,load,ROOT,detect,split,
                      nearby,zone,options,crop_det,proposal)
from evidence import cases,cache_file,open_video,local

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def signature(path):
    return ''.join(fingerprint(p) for p in (path,HERE/'detector.py',Path(__file__),ROOT/'lock/evidence.py',
                                             ROOT/'rtmpose.py',*sorted((ROOT/'models').glob('*.onnx'))))

def seed(b,p,paired,side):
    eligible=[j for j in range(len(b)) if (not paired or (center(b[j])[0]>=360)==side) and pose_ok(p[j])]
    return max(eligible,key=lambda j:b[j,3]-b[j,1]) if eligible else None

def block(n):
    return dict(state=np.full(n,-2,np.int8),box=np.zeros((n,4),'f'),c=np.zeros((n,256),'f'),
                p=np.zeros((n,17,3),'f'),score=np.zeros(n,'f'))

def save(row,i,result):
    if result is None:row['state'][i]=0
    elif result is False:row['state'][i]=-1
    else:
        row['state'][i]=1
        row['box'][i],row['c'][i],row['p'][i],row['score'][i]=result

def prep(item):
    a,kind,(key,other,side)=item
    src=cache_file(a.cache,kind,key)
    dest=cache_file(a.extra,kind,key)
    sig=signature(src)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as z:
            assert z['signature'].item()==sig,'Different configuration. Choose an empty evidence directory.'
        return Counter(reused=1)
    with np.load(src,allow_pickle=False) as z:
        t,ptr,box,col,p,hidden=(z[k] for k in ('t','ptr','box','c','pose','hidden'))
        assert bool(z['side'].item())==side
    records={k:block(len(t)) for k in ('weak','crop')}
    stats=Counter(scenes=1)
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    net=local.net
    caps=[open_video(a.calib/'videos_squat'/(k+'.mp4')) for k in (key,other) if k]
    tr=VerifiedStation()
    potential=-100.
    try:
        for i,time_s in enumerate(t):
            for v in caps:
                if i and not v.grab():raise IOError('skip failed')
                if not v.grab():raise IOError('grab failed')
            sl=slice(ptr[i],ptr[i+1]);b=box[sl]
            if tr.state=='unselected':
                j=seed(b,p[sl],bool(other),side)
                if j is None:continue
                tr.start(time_s,b,col[sl],j,p[sl][j])
            # Conservative superset of possible queries. Never key this on labels or gap truth.
            if zone(tr,b).any():potential=time_s
            if time_s-potential>.800001 or nearby(tr,b):continue
            frames=[]
            for v in caps:
                ok,img=v.retrieve()
                if not ok:raise IOError('decode failed')
                frames.append(cv2.resize(img,(360,640),interpolation=cv2.INTER_AREA) if other else img)
            if hidden[i]:frames[0].fill(114)
            img=np.concatenate(frames[::-1] if side else frames,axis=1) if other else frames[0]
            strong,low=split(detect(net,img),img.shape[0])
            assert np.array_equal(strong,b),'R5 strong detections changed. Rebuild both caches.'
            stats['queried']+=1
            for k,raw in [('weak',low),('crop',crop_det(net,img,tr))]:
                q=proposal(net,img,options(tr,raw,img.shape[0]))
                save(records[k],i,q)
                if q is not None and q is not False:stats[k]+=1
    finally:
        for v in caps:v.release()
    tmp=dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp,signature=sig,**{k+'_'+f:v for k,row in records.items() for f,v in row.items()})
    tmp.replace(dest)
    return stats

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('calib','cache','extra'):ap.add_argument(arg,type=Path)
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    if a.cache.resolve()==a.extra.resolve():raise ValueError('Choose a separate folder for supplementary evidence')
    cv2.setNumThreads(1)
    todo=[]
    for k in ('mix','single'):
        (a.extra/k).mkdir(parents=True,exist_ok=True)
        for s in ('val','test'):todo.extend((a,k,r) for r in cases(a.calib,s,k))
    st=time.perf_counter()
    stats=Counter()
    with ThreadPoolExecutor(a.workers) as pool:
        for i,future in enumerate(as_completed([pool.submit(prep,x) for x in todo]),1):
            stats.update(future.result())
            print(i,len(todo),dict(stats),round(time.perf_counter()-st,2),flush=True)
