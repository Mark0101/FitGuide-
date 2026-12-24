"""Add observations only for ambiguous weak proposals. All R6 primary evidence remains intact."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from group import group
from recover_cache import (seed,block,save,local,cache_file,cv2,load,ROOT,VerifiedStation,open_video,split,detect,
                           options,np,proposal,cases,Counter,ThreadPoolExecutor,as_completed,argparse,signature,fingerprint)

def augment(item):
    a,kind,(key,other,side)=item
    dest=cache_file(a.out,kind,key)
    src=cache_file(a.cache,kind,key)
    src2=cache_file(a.extra,kind,key)
    sig=signature(src)
    assert not dest.exists(),'Use a new directory'
    with np.load(src2,allow_pickle=False) as z:report={k:z[k] for k in z.files}
    assert sig==report['signature'].item()
    with np.load(src,allow_pickle=False) as z:
        t,ptr,box,c,p,hidden=(z[k] for k in ('t','ptr','box','c','pose','hidden'))
        assert bool(z['side'].item())==side
    added=block(len(t))
    stats=Counter(scenes=1)
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    net=local.net
    tr=VerifiedStation()
    caps=[open_video(a.calib/'videos_squat'/(k+'.mp4')) for k in (key,other) if k]
    try:
        for i,state in enumerate(report['weak_state']):
            for cap in caps:
                if i and not cap.grab():raise IOError('skip failed')
                if not cap.grab():raise IOError('grab failed')
            sl=slice(ptr[i],ptr[i+1])
            if tr.state=='unselected':
                j=seed(box[sl],p[sl],bool(other),side)
                if j is None:continue
                tr.start(t[i],box[sl],c[sl],j,p[sl][j])
            if state!=-1:continue
            stats['ambiguous']+=1
            frames=[]
            for cap in caps:
                ok,img=cap.retrieve()
                if not ok:raise IOError('decode failed')
                frames.append(cv2.resize(img,(360,640),interpolation=cv2.INTER_AREA) if other else img)
            if hidden[i]:frames[0].fill(114)
            img=np.concatenate(frames[::-1] if side else frames,axis=1) if other else frames[0]
            strong,low=split(detect(net,img),img.shape[0])
            assert np.array_equal(strong,box[sl])
            candidates=options(tr,low,img.shape[0])
            assert len(candidates)>1
            selected=proposal(net,img,group(candidates))
            save(added,i,selected)
            if selected is not False:stats['grouped']+=1
    finally:
        for cap in caps:cap.release()
    np.savez_compressed(dest,**report,**{'group_'+k:v for k,v in added.items()})
    return stats

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ('calib','cache','extra','out'):ap.add_argument(arg,type=Path)
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    todo=[]
    for kind in ('mix','single'):
        (args.out/kind).mkdir(parents=True,exist_ok=True)
        for splitname in ('val','test'):todo.extend((args,kind,e) for e in cases(args.calib,splitname,kind))
    total=Counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(augment,item) for item in todo]):
            total.update(f.result())
            print(dict(total),flush=True)
