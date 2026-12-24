"""Selected-person continuity stress test on MOT15. No recognition or model fitting."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import argparse,configparser,json,sys,hashlib,threading
import numpy as np

SEQS=('KITTI-17','ETH-Pedcross2','ETH-Bahnhof','ADL-Rundle-8')
LOCAL=threading.local()

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def estimate(item):
    path,boxes,valid,model=item
    result=np.zeros((len(boxes),17,3),'f')
    if not valid.any():return result
    if not hasattr(LOCAL,'net'):LOCAL.net=load(model)
    img=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    for i in np.flatnonzero(valid):
        result[i]=LOCAL.net.estimate(img,[boxes[i]])[0][0]
    return result

def sequence(args,name,pool):
    folder=args.train/name
    source=args.cache/(name+'.npz')
    gtpath=folder/'gt/gt.txt'
    truth=np.loadtxt(gtpath,delimiter=',',ndmin=2)
    truth=truth[truth[:,6]==1]
    with np.load(source,allow_pickle=False) as z:
        frame,t,ptr,boxes,colors,ok=[z[k] for k in ('frames','t','ptr','boxes','colors','ok')]
    cfg=configparser.ConfigParser();cfg.read(folder/'seqinfo.ini')
    s=cfg['Sequence'];images=sorted((folder/s['imDir']).glob('*'+s['imExt']))
    assert len(images)==s.getint('seqLength') and np.allclose((frame-1)/s.getfloat('frameRate'),t)
    jobs=[]
    for i,f in enumerate(frame):
        sl=slice(ptr[i],ptr[i+1]);jobs.append((images[f-1],boxes[sl],ok[sl],args.base/'models'))
    poses=list(pool.map(estimate,jobs))
    meta=dict(frames=len(frame),boxes=len(boxes),pose_calls=int(ok.sum()),cache_sha=digest(source),gt_sha=digest(gtpath))
    results={}
    for threshold in (.5,.3):
        stream=[]
        for i,fid in enumerate(frame):
            sl=slice(ptr[i],ptr[i+1])
            visible,assigned,crowd=annotate(boxes[sl],truth[truth[:,0]==fid],threshold)
            stream.append((boxes[sl],colors[sl],ok[sl],poses[i],visible,assigned))
        results[str(threshold)]={mode:replay(t,stream,mode) for mode in ('first','spaced')}
    return dict(meta=meta,results=results)

def replay(t,stream,mode):
    # First eligible, unambiguous box per identity. Spaced adds restarts every 2 s.
    # Ground truth selects the seed and evaluates results. Tracker receives no labels.
    targets={}
    for i,(boxes,colors,ok,poses,visible,assigned) in enumerate(stream):
        for j in np.flatnonzero(ok&(assigned>=0)):
            if point_seed(boxes,center(boxes[j]))!=j:continue
            who=int(assigned[j]);prev=targets.setdefault(who,[])
            if not prev or mode=='spaced' and t[i]-t[prev[-1][0]]>=2.0:
                prev.append((i,j))
    counts=Counter(ids=len(targets))
    for who,trials in targets.items():
        last_seen=max(i for i,x in enumerate(stream) if who in x[4])
        for trial,(i,j) in enumerate(trials):
            boxes,colors,ok,poses,*_=stream[i]
            tr=VerifiedStation();tr.start(t[i],boxes,colors,j,poses[j]);counts['seeds']+=1
            lost=False;until=-1;bucket='stable';next_start=trials[trial+1][0] if trial+1<len(trials) else len(t)
            # In spaced mode, do not count overlapping frames twice for the same target.
            for k in range(i+1,next_start):
                if t[k]>t[last_seen]+1.000001:break
                b,c,v,p,visible,assigned=stream[k]
                previous=tr.generation
                index=tr.step(t[k],b,c,lambda n:bool(v[n]),p)
                counts['attempts']+=1
                if index<0:
                    counts['abstentions']+=1;lost=True;continue
                new=tr.generation!=previous
                returned=lost or new
                if returned:
                    bucket='generation_change' if new else 'same_generation'
                    until=t[k]+.6;lost=False
                if t[k]>until:bucket='stable'
                label=assigned[index]
                status='correct' if label==who else ('other' if label>=0 else 'unmatched')
                groups=['all',bucket]
                if bucket!='stable':groups.append('after_gap')
                if returned:groups.extend(['return_frame',bucket+'_return'])
                if who not in visible:groups.append('target_absent')
                for g in groups:
                    counts[g+'_selected']+=1;counts[g+'_'+status]+=1
                    if who not in visible:counts[g+'_absent']+=1
    assert counts['attempts']==counts['abstentions']+counts['all_selected']
    return counts

def report(c):
    result={x:c[x] for x in ['ids','seeds','attempts','abstentions']}
    for b in ('all','stable','after_gap','same_generation','generation_change','return_frame','same_generation_return','generation_change_return','target_absent'):
        z={k:c[b+'_'+k] for k in ('selected','correct','other','unmatched','absent')}
        assert z['selected']==z['correct']+z['other']+z['unmatched']
        z['other_per_selected']=z['other']/z['selected'] if z['selected'] else None
        result[b]=z
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for field in ('base','train','cache','output'):ap.add_argument(field,type=Path)
    ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    sys.path.insert(0,str(args.base.resolve()/'lock'))
    from observe import load,cv2
    from evaluate import annotate
    from verified import VerifiedStation
    from target import point_seed,center
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(args.workers) as pool:
        seqs={}
        for n in SEQS:
            seqs[n]=sequence(args,n,pool)
            print(n,seqs[n]['meta']['frames'],flush=True)
    out=dict(window_s=.6,sampling_hz=7.5,sequences={n:r['meta'] for n,r in seqs.items()})
    out['sha256']={str(p.relative_to(args.base)):digest(p) for p in [*(args.base/'lock'/s for s in ('verified.py','station.py','evaluate.py','target.py','observe.py')),args.base/'models/rtmpose_m_end2end.onnx']}
    for th in ('0.5','0.3'):
        out[th]={}
        for mode in ('first','spaced'):
            rows={n:r['results'][th][mode] for n,r in seqs.items()}
            rows['total']=sum(rows.values(),Counter())
            out[th][mode]={n:report(c) for n,c in rows.items()}
            print(th,mode,report(rows['total'])['after_gap'])
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
