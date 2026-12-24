"""Offline single-person control: merge two independently tracked streams of the same person.
The clip-level same-person assumption is intentional. Do not use this control in a crowd.
"""
import sys,json,csv,argparse
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from validate import replay,summary,match,np,TASKS
from dual_live import Pair
from pair_eval import MODES,bootstrap

def clip(args):
    key,labels,first,second=args
    timeline=[]
    output={m:{k:[] for k in TASKS} for m in MODES}
    diagnostics=[]
    for i,folder in enumerate((first,second)):
        with np.load(folder/(key+'.npz'),allow_pickle=False) as z:
            p,t,ids=z['pose'],z['t'],z['ids']
        a=replay(p,t,ids,labels[0]['view'],False)
        output['ab'[i]]=a
        by_t=defaultdict(list)
        for k in TASKS:
            for e in a[k]:by_t[e['emitted_s']].append(e)
        timeline.extend((float(s),i,by_t[float(s)]) for s in t)
    timeline.sort()
    for policy in ('mean','any'):
        matcher=Pair(policy)
        for ts,lane,events in timeline:
            for e in matcher.step(ts,lane,events):
                output[policy][next(iter(e['results']))].append(e)
        for e in matcher.flush(ts):output[policy][next(iter(e['results']))].append(e)
    return {(m,k):match(output[m][k],labels,k) for m in MODES for k in TASKS}

def check_track(folder,keys):
    stats=np.zeros(4,dtype=int)
    for key in keys:
        with np.load(folder/(key+'.npz'),allow_pickle=False) as z:
            ids=z['ids']
            stats+=np.array([len(ids),np.sum(z['pose'][:,:,2].max(1)==0),np.sum(np.diff(ids)>0),ids.max()>1],dtype=int)
    return dict(zip(['samples','empty','id_increments','multi_id_clips'],stats.tolist()))

def run(args):
    labels=defaultdict(list)
    with open(args.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):labels[r['clip_id']].append(r)
    baseline=json.loads((ROOT/'stability.json').read_text())
    out={}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for split in ('val','test'):
            keys=sorted(k for k in json.loads((args.calib/'public_labels'/'splits'/f'{split}_keys.json').read_text()) if not k.endswith('_front'))
            who=[labels[c][0]['subject_id'] for c in keys]
            results=list(pool.map(clip,[(key,labels[key],args.even,args.odd) for key in keys]))
            b=dict(tracking={k:check_track(getattr(args,k),keys) for k in ('even','odd','full')})
            for task in TASKS:
                b[task]={}
                for m in MODES:
                    s=summary([r[m,task] for r in results])
                    if m in ('a','b'):
                        orig=baseline[split][task]['even' if m=='a' else 'odd']['r3']
                        assert all(s[k]==orig[k] for k in ('n','tp','fp','extra','strict_f1'))
                    else:
                        s['uncertainty']=bootstrap(results,who,task,m)
                    b[task][m]=s
                    print(split,task,m,round(s['strict_f1'],4),s['tp'],s['false_alerts'],flush=True)
            out[split]=b
    args.out.write_text(json.dumps(out,indent=2),encoding='utf8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','even','odd','full','out'):ap.add_argument(k,type=Path)
    run(ap.parse_args())
