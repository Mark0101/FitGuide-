"""Frozen two-head temporal stability check. The scorer never sees the reference labels."""
from pathlib import Path
import sys,json,hashlib,csv,argparse,zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from run_squat import Session
TASKS=('shallow_depth','forward_lean')
CONDITIONS=('even','odd','single','double')

def replay(poses,t,ids,view,confirm):
    s=Session(None,view,None,True,'shared',confirm)
    out={k:[] for k in TASKS}
    for ti,pose,num in zip(t,poses,ids,strict=True):
        for e in s.score(float(ti),pose,int(num)):
            k=next(iter(e['results']))
            out[k].append(e)
    return out

def match(events,labels,task):
    pairs=[]
    for j,r in enumerate(labels):
        if not r['descent_start_s']:continue
        mid=.5*(float(r['bottom_start_s'])+float(r['bottom_end_s']))
        for i,e in enumerate(events):
            if float(r['descent_start_s'])-.006<=e['bottom_s']<=float(r['ascent_end_s'])+.006:
                pairs.append((abs(e['bottom_s']-mid),i,j))
    linked={}
    used=set()
    for _,i,j in sorted(pairs):
        if i not in used and j not in linked:
            used.add(i)
            linked[j]=events[i]
    valid=[j for j,r in enumerate(labels) if r['descent_start_s'] and r['unclear']=='0'
           and all(r[k] in ('0','1') for k in TASKS)]
    y=[int(labels[j][task]) for j in valid]
    pred=[int(j in linked and linked[j]['results'][task]['hit']) for j in valid]
    low=[int(j in linked and linked[j]['results'][task]['confidence']=='低') for j in valid]
    extra=[e for i,e in enumerate(events) if i not in used and e['results'][task]['hit']]
    return dict(y=y,pred=pred,low=low,extra=len(extra),low_extra=sum(e['results'][task]['confidence']=='低' for e in extra),
                matched=sum(j in linked for j in valid),delays=[linked[j]['emitted_s']-linked[j]['bottom_s'] for j in valid if j in linked])

def worker(args):
    key,labels,even,odd=args
    data={}
    for folder,offset in ((even,0),(odd,1)):
        with np.load(folder/(key+'.npz'),allow_pickle=False) as a:
            x,t,ids=a['pose'],a['t'],a['ids']
        assert abs(t[0]-offset/15)<.001 and np.allclose(np.diff(t),1/7.5,atol=.0001)
        for scenario in (('odd',) if offset else ('even','single','double')):
            pose=x.copy()
            if scenario in ('single','double'):
                length=1 if scenario=='single' else 2
                mask=(np.arange(len(t))+zlib.crc32(key.encode()))%(12*length)<length
                pose[mask]=0.
            for method in ('r3','confirm'):
                obs=replay(pose,t,ids,labels[0]['view'],method=='confirm')
                for task in TASKS:data[task,scenario,method]=match(obs[task],labels,task)
    return data

def join(items,key):
    return np.asarray([v for item in items for v in item[key]],int)
def summary(items):
    y=join(items,'y')
    p=join(items,'pred')
    low=join(items,'low')
    tp=int(y@p)
    fp=int(p.sum()-tp)
    extra=sum(i['extra'] for i in items)
    pos=int(y.sum())
    delay=[d for i in items for d in i['delays']]
    return dict(n=len(y),positives=pos,matched=sum(i['matched'] for i in items),tp=tp,fp=fp,extra=extra,
                false_alerts=fp+extra,fn=pos-tp,strict_f1=2*tp/max(1,pos+tp+fp+extra),
                low_alerts=int(p@low)+sum(i['low_extra'] for i in items),low_tp=int(p@(low*y)),
                lag_seconds_p50_p95=np.percentile(delay,[50,95]).tolist())
def switches(a,b):
    y=join(a,'y')
    assert np.array_equal(y,join(b,'y'))
    p,q=join(a,'pred'),join(b,'pred')
    return dict(changed=int((p!=q).sum()),lost_tp=int(((p>q)&(y==1)).sum()),
                gained_tp=int(((q>p)&(y==1)).sum()),lost_fp=int(((p>q)&(y==0)).sum()),
                gained_fp=int(((q>p)&(y==0)).sum()),union_alerts=int(np.maximum(p,q).sum()))
def evaluate(args):
    labels=defaultdict(list)
    with open(args.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):labels[row['clip_id']].append(row)
    result={}
    people=set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ('val','test'):
            clips=sorted(k for k in json.loads((args.calib/'public_labels'/'splits'/f'{split}_keys.json').read_text()) if not k.endswith('_front'))
            ids=set(labels[c][0]['subject_id'] for c in clips)
            assert not people.intersection(ids)
            people.update(ids)
            rows=list(pool.map(worker,[(c,labels[c],args.even,args.odd) for c in clips]))
            data=dict(clips=len(clips),people=len(ids))
            for task in TASKS:
                data[task]={}
                for condition in CONDITIONS:
                    v={method:[r[task,condition,method] for r in rows] for method in ('r3','confirm')}
                    block={m:summary(v[m]) for m in v}
                    block['r3_to_confirm']=switches(v['r3'],v['confirm'])
                    if condition!='even':
                        for m in v:block[m]['change_from_even']=switches([r[task,'even',m] for r in rows],v[m])
                    data[task][condition]=block
                    print(split,task,condition,*[(round(block[m]['strict_f1'],4),block[m]['tp'],block[m]['false_alerts']) for m in v],flush=True)
            result[split]=data
    files=[*ROOT.rglob('*weights.json'),ROOT/'guard/gate.json',ROOT/'gap_policy.py',ROOT/'run_squat.py',ROOT/'protocol.md',Path(__file__)]
    result['frozen_files']={p.resolve().relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','even','odd','out'):ap.add_argument(k,type=Path)
    ap.add_argument('--workers',type=int,default=5)
    evaluate(ap.parse_args())
