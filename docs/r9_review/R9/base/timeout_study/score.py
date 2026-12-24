"""Paired R4-vs-timeout diagnostics on a frozen 15 Hz single track. No fitting."""
from pathlib import Path
import sys,hashlib,csv,json,argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from pair_eval import TASKS,eval_clip,summary,switches,bootstrap,np
from dual_live import Dual
from validate import match

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(file):return json.loads(file.read_text(encoding='utf-8-sig'))

def track_counts(t,ids,pose,labels):
    blank=pose[:,:,2].max(1)==0
    seen=ids[~blank]
    changed=np.r_[False,ids[:-1]!=ids[1:]]
    runs=np.diff(np.r_[0,blank.astype(int),0])
    spans=np.flatnonzero(runs==-1)-np.flatnonzero(runs==1)
    out=dict(frames=len(ids),empty_frames=int(blank.sum()),empty_runs=len(spans),
             empty_runs_over_half_second=int((spans>=8).sum()),
             all_id_increments=int((np.diff(ids)>0).sum()),multiple_ids=int(ids.max()>1),
             positive_to_positive=int(np.sum(changed & np.r_[False,ids[:-1]>0])),
             visible_id_changes=int((np.diff(seen)>0).sum()),
             reps_with_id_change=0,reps_near_bottom_blank=0,reps=0)
    for r in labels:
        if not r['descent_start_s'] or r['unclear']!='0' or any(r[k] not in ('0','1') for k in TASKS):continue
        out['reps']+=1
        i=(t>=float(r['descent_start_s'])-.006)&(t<=float(r['ascent_end_s'])+.006)
        out['reps_with_id_change']+=int(np.any(np.diff(ids[i])!=0))
        middle=.5*(float(r['bottom_start_s'])+float(r['bottom_end_s']))
        out['reps_near_bottom_blank']+=int(np.any((np.abs(t-middle)<=.2001)&blank))
    return out

def worker(args):
    a,b,labels=args
    with np.load(a,allow_pickle=False) as baseline,np.load(b,allow_pickle=False) as timed:
        t=baseline['t']
        assert np.array_equal(t,timed['t']) and np.allclose(np.diff(t),1/15,atol=.0001)
        assert 'misses' in timed and 'misses' not in baseline
        track=[track_counts(t,z['ids'],z['pose'],labels) for z in (baseline,timed)]
        # A large gap is required before the rule changes. No prior frame may differ.
        d=timed['misses']
        start=np.flatnonzero(d>=5)
        i=int(start[0]) if start.size else len(t)
        assert np.array_equal(baseline['ids'][:i],timed['ids'][:i])
        assert np.allclose(baseline['pose'][:i],timed['pose'][:i],atol=.001,rtol=1e-5)
        diag=dict(frames_equal_before_intervention=i,clips_never_affected=int(i==len(t)),
                  recovered_after_four=int(((d>4)&(timed['pose'][:,:,2].max(1)>0)).sum()))
        # Secondary diagnostic. The raw tracker never receives the recovered pose,
        # so we can leave direct tracking unchanged and drop only recoveries 5-8.
        short=timed['pose'].copy()
        short[d>4]=0
        ident=timed['ids']
        track.append(track_counts(t,ident,short,labels))
    rows=[]
    for path in [a,b]:
        result=eval_clip((path,labels))
        rows.append({k:result['mean',k] for k in TASKS})
    model=Dual(labels[0]['view'],('mean',))
    events=[]
    for ti,p,i in zip(t,short,ident,strict=True):
        events.extend(model.step(float(ti),p,int(i))['mean'])
    events.extend(model.finish()['mean'])
    rec={}
    for k in TASKS:
        ev=[v for v in events if k in v['results']]
        values=match(ev,labels,k)
        values['agreement']={s:sum(e['support']==s for e in ev) for s in ('agree','split','single')}
        rec[k]=values
    rows.append(rec)
    return track,rows,diag

def total(rows):return {k:sum(r[k] for r in rows) for k in rows[0]}

def evaluate(items,who):
    out={'matching_inputs':total([x[2] for x in items])}
    for j,name in enumerate(['r4','timed','hold_only_diagnostic']):
        out[name]={'tracking':total([x[0][j] for x in items])}
        for task in TASKS:
            rows=[r[1][j][task] for r in items]
            out[name][task]=summary(rows)
            out[name][task]['pair_counts']=total([r['agreement'] for r in rows])
    for task in TASKS:
        # The existing exact paired subject bootstrap compares keys ('a', task)
        # and ('mean', task). Here 'a' contains the full original mean-fusion output.
        clip_data=[{('a',task):r[1][0][task],('mean',task):r[1][1][task]} for r in items]
        ci=bootstrap(clip_data,who,task,'mean')
        out[task+'_change']=dict(
            delta_strict_f1=out['timed'][task]['strict_f1']-out['r4'][task]['strict_f1'],
            matched_predictions=switches([r[1][0][task] for r in items],[r[1][1][task] for r in items]),
            paired_percentiles_025_50_975=ci['delta_f1_vs_a_percentiles'],
            positive_resamples=ci['positive_resamples'],all_resamples=ci['all_resamples'])
    return out

def main(args):
    assert args.r4.resolve()!=args.timed.resolve()
    archived=read(ROOT/'paired.json')
    labels=defaultdict(list)
    with open(args.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):labels[r['clip_id']].append(r)
    report=dict(input_hz=15,hold_s=5/7.5,fill_s=4/7.5,policy='mean')
    seen=set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ['val','test']:
            keys=sorted(k for k in read(args.calib/'public_labels'/'splits'/f'{split}_keys.json') if not k.endswith('_front'))
            who=[labels[k][0]['subject_id'] for k in keys]
            assert not set(who)&seen
            seen.update(who)
            rows=list(pool.map(worker,[(args.r4/(k+'.npz'),args.timed/(k+'.npz'),labels[k]) for k in keys]))
            data=evaluate(rows,who)
            data.update(clips=len(keys),people=len(set(who)))
            report[split]=data
            for task in TASKS:
                ref=archived[split][task]['mean']
                for key,v in data['r4'][task].items():
                    assert ref[key]==v,(split,task,key,v,ref[key])
                for name in ['r4','timed','hold_only_diagnostic']:
                    metric=data[name][task]
                    assert metric['n']==data[name]['tracking']['reps']
                    print(split,task,name,round(metric['strict_f1'],4),metric['tp'],metric['false_alerts'],metric['matched'],flush=True)
            for name in ['r4','timed']:print(split,name,data[name]['tracking'],flush=True)
    paths=[Path(__file__).resolve(),HERE/'extract_timeout.py',HERE/'protocol.md',
           *[ROOT/p for p in ('pair_eval.py','dual_live.py','validate.py','extract_rtm.py','rtmpose.py',
                              'recover.py','lean/lean_weights.json','rescue/shared_weights.json','guard/gate.json')],
           *sorted((ROOT/'models').glob('*.onnx'))]
    report['sha256']={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','r4','timed','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--workers',type=int,default=4,choices=range(1,6))
    main(ap.parse_args())
