"""Replay a single 15 Hz track through two frozen classifiers and two fusion rules."""
import argparse,sys,json,csv,hashlib
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from validate import summary,match,TASKS,switches,np
from dual_live import Dual
MODES=('a','b','mean','any')
def infer(path,view):
    with np.load(path,allow_pickle=False) as z:
        x,t,ids=z['pose'],z['t'],z['ids']
    assert len(t)>2 and np.allclose(np.diff(t),1/15,atol=.0001)
    model=Dual(view,('mean','any'))
    result={m:{k:[] for k in TASKS} for m in MODES}
    def add(data):
        for mode,events in data.items():
            for e in events:result[mode][next(iter(e['results']))].append(e)
    for ti,p,num in zip(t,x,ids,strict=True):
        add(model.step(float(ti),p,int(num)))
    add(model.finish())
    return result
def eval_clip(item):
    path,labels=item
    results=infer(path,labels[0]['view'])
    out={}
    for m in MODES:
        for k in TASKS:
            events=results[m][k]
            s=match(events,labels,k)
            if m in ('mean','any'):
                s['agreement']={a:sum(e['support']==a for e in events) for a in ['single','agree','split']}
            out[m,k]=s
    return out
def bootstrap(clips,who,k,m):
    groups=sorted(set(who))
    def agg(mode):
        allrows=[]
        for g in groups:
            data=summary([c[mode,k] for c,h in zip(clips,who) if h==g])
            allrows.append([data['positives'],data['tp'],data['false_alerts']])
        return np.array(allrows)
    ix=np.indices((len(groups),)*len(groups)).reshape(len(groups),-1).T
    a,b=agg('a')[ix].sum(1),agg(m)[ix].sum(1)
    keep=a[:,0]>0
    def f(d):return 2*d[keep,1]/d[keep].sum(1)
    return dict(positive_resamples=int(keep.sum()),all_resamples=len(keep),
                delta_f1_vs_a_percentiles=np.percentile(f(b)-f(a),[2.5,50,97.5]).tolist())
def main(args):
    labels=defaultdict(list)
    with open(args.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):labels[r['clip_id']].append(r)
    report={}
    seen=set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ('val','test'):
            keys=sorted(k for k in json.loads((args.calib/'public_labels'/'splits'/f'{split}_keys.json').read_text()) if not k.endswith('_front'))
            who=[labels[c][0]['subject_id'] for c in keys]
            assert not seen&set(who)
            seen.update(who)
            clips=list(pool.map(eval_clip,[(args.cache/(c+'.npz'),labels[c]) for c in keys]))
            block=dict(people=len(set(who)),clips=len(keys))
            for k in TASKS:
                block[k]={}
                a=[c['a',k] for c in clips]
                for m in MODES:
                    rows=[c[m,k] for c in clips]
                    r=summary(rows)
                    r['switch_from_a']=switches(a,rows)
                    if m in ('mean','any'):
                        r['pair_counts']={h:sum(c['agreement'][h] for c in rows) for h in ('single','agree','split')}
                        r['uncertainty']=bootstrap(clips,who,k,m)
                    block[k][m]=r
                    print(split,k,m,round(r['strict_f1'],4),r['tp'],r['false_alerts'],r['lag_seconds_p50_p95'],flush=True)
            report[split]=block
    report['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'phase_policy.md',ROOT/'dual_live.py',ROOT/'validate.py',Path(__file__)]}
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','cache','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--workers',type=int,default=5)
    main(ap.parse_args())
