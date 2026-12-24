"""Paired single-person comparison. Reuse decoded images, detections and requested poses across trials."""
import sys,argparse,json,csv,time
from pathlib import Path
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from benchmark import PoseMemo,local,cv2,np,key,ROOT,load,Adaptive,FileTrial
from engine import Parallel,detect,split,point_seed,center,pose_ok
from evidence import cases
from validate import match,summary,TASKS,switches
from detector import clothes

def baseline(player,t,img,det,point):
    # Same R6 direct tracker and Feedback. Dry-run the primary only; no second call to the detector.
    boxes,_=split(det,img.shape[0])
    col=np.array([clothes(img,b) for b in boxes],dtype='f').reshape(-1,256)
    p={}
    def valid(j):
        if j not in p:p[j]=player.net.estimate(img,[boxes[j]])[0][0]
        return pose_ok(p[j])
    init=None if point is None else point_seed(boxes,point*np.array(img.shape[1::-1]))
    return player.primary.observe(t,boxes,col,p,valid,None,init)

def first(memo,img,det):
    boxes,_=split(det,img.shape[0])
    for j in np.argsort(-(boxes[:,3]-boxes[:,1])):
        if not pose_ok(memo.estimate(img,[boxes[j]])[0][0]):continue
        point=center(boxes[j])
        if point_seed(boxes,point)==j:return np.clip(point/np.array(img.shape[1::-1]),0.,1.)
    return None

def replay(item):
    a,name,labels=item
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    path=a.calib/'videos_squat'/(name+'.mp4')
    sig=key(path)+a.stamp
    memo=PoseMemo(local.net,a.cache/(name+'_pose.npz'),sig)
    dst=a.cache/(name+'_det.npz')
    lookup={}
    if dst.is_file():
        with np.load(dst,allow_pickle=False) as z:
            assert z['sig'].item()==sig
            ptr,ids,all_det=z['ptr'],z['ids'],z['det']
            lookup={int(ix):all_det[ptr[j]:ptr[j+1]] for j,ix in enumerate(ids)}
    v=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert v.isOpened() and abs(v.get(cv2.CAP_PROP_FPS)-15)<.01
    view=labels[0]['view']
    players={'r6':Parallel(memo,view),'safe12':Adaptive(memo,view,fast=12),
             'carry12':Adaptive(memo,view,fast=12,solo=True,carry=True),
             'file12':FileTrial(memo,view,fast=12),'file15':FileTrial(memo,view,fast=15)}
    due={m:0. for m in players}
    stats={m:Counter() for m in players}
    events={m:defaultdict(list) for m in players}
    begin=False
    n=int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        for i in range(n):
            if not v.grab():raise IOError('Incomplete file')
            t=i/15.
            active=[m for m in players if due[m]<=t+1.e-6]
            if not active:continue
            ok,img=v.retrieve()
            if not ok:raise IOError('Frame missing')
            memo.index=i
            if i not in lookup:lookup[i]=detect(local.net,img)
            det=lookup[i]
            point=None
            if not begin:
                point=first(memo,img,det)
                if point is None:
                    for m in players:due[m]=t+1/7.5
                    continue
                begin=True
                for m in players:due[m]=t
            for m in active:
                s=players[m]
                if m=='r6':
                    out=baseline(s,t,img,det,point)
                    period=1/7.5
                elif m.startswith('file'):
                    period=s.period()
                    out=s.step(t,img,point,det=det)
                else:
                    out=s.step(t,img,point,det=det)
                    period=s.period()
                due[m]=float('inf') if s.state=='expired' else due[m]+period
                stats[m]['samples']+=1
                stats[m][s.state]+=1
                for e in out:
                    for k in e.get('results',{}):events[m][k].append(e)
    finally:v.release()
    memo.close()
    ids=sorted(lookup)
    if ids:
        tmp=dst.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,sig=sig,ptr=np.cumsum([0]+[len(lookup[i]) for i in ids]),
                            ids=ids,det=np.concatenate([lookup[i] for i in ids]))
        tmp.replace(dst)
    rows=[r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s'])<=n/15+.006]
    for m in players:stats[m]['initialized']=int(begin)
    sources=[r['tag_source'] for r in rows if r['descent_start_s'] and r['unclear']=='0' and all(r[k] in ('0','1') for k in TASKS)]
    return {m:{k:match(events[m][k],rows,k) for k in TASKS} for m in players},stats,sources

def stratify(rows,m,k):
    full=[r[m][k] for r,_,_ in rows]
    change=switches([r['r6'][k] for r,_,_ in rows],full)
    sources=defaultdict(Counter)
    for r,_,tags in rows:
        d=r[m][k]
        assert len(tags)==len(d['y'])
        for label,y,pred,low in zip(tags,d['y'],d['pred'],d['low']):
            sources[label].update(n=1,positives=y,tp=y*pred,fp=(1-y)*pred,
                                  low_tp=y*pred*low,low_fp=(1-y)*pred*low)
    met=summary(full)
    assert sum(d['fp'] for d in sources.values())==met['fp']
    tp=met['tp']-met['low_tp']
    fp=met['false_alerts']-met['low_alerts']+met['low_tp']
    return dict(matched_sources=dict(sources),changes_vs_r6=change,
                if_hide_low=dict(tp=tp,false_alerts=fp,strict_f1=2*tp/max(1,met['positives']+tp+fp)))

def main(a):
    st=time.perf_counter()
    cv2.setNumThreads(1)
    a.cache.mkdir(exist_ok=True,parents=True)
    a.stamp=''.join(key(p) for p in (ROOT/'focus/detector.py',ROOT/'rtmpose.py',*sorted((ROOT/'models').glob('*.onnx'))))
    by=defaultdict(list)
    with open(a.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):by[row['clip_id']].append(row)
    report={}
    with ThreadPoolExecutor(a.workers) as pool:
        for splitname in ('val','test'):
            items=[(a,k,by[k]) for k,_,_ in cases(a.calib,splitname,'single')]
            rows=[]
            for i,f in enumerate(as_completed([pool.submit(replay,item) for item in items]),1):
                rows.append(f.result())
                print(splitname,i,len(items),round(time.perf_counter()-st,1),flush=True)
            block=report[splitname]={}
            for m in rows[0][0]:
                state=Counter()
                for _,stats,_ in rows:state.update(stats[m])
                rec=block[m]={'states':dict(state)}
                for k in TASKS:
                    rec[k]=summary([r[m][k] for r,_,_ in rows])
                    assert rec[k]['n']==(192 if splitname=='val' else 241)
                    rec[k]['audit']=stratify(rows,m,k)
                print(splitname,m,[(rec[k]['tp'],rec[k]['false_alerts'],round(rec[k]['strict_f1'],3)) for k in TASKS],
                      state['initialized'],flush=True)
    report['sha256']={k:key(HERE/k) for k in ('engine.py','internal.py','benchmark.py')}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('calib','cache','output'):parser.add_argument(k,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    main(parser.parse_args())
