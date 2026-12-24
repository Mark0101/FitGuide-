"""Separate missed events from low scores. A privileged target-half control is diagnostic only."""
from pathlib import Path
import csv,json,argparse,hashlib,sys
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evidence import cases,cache_file
from squat_mix import Trial,pose_ok,center,match,summary,TASKS,np
from verified import VerifiedStation

def audit(path,labels):
    with np.load(path,allow_pickle=False) as z:
        t,ptr,hidden,box,c,p=(z[k] for k in ['t','ptr','hidden','box','c','pose'])
        side=bool(z['side'].item())
        duration=float(z['duration'])
    labels=[r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s'])<=duration+.006]
    seq=Trial('station',labels[0]['view'])
    seq.tr=VerifiedStation()
    ideal=Trial('station',labels[0]['view'])
    start=False
    ok=[]
    for i,sec in enumerate(t):
        cut=slice(ptr[i],ptr[i+1])
        b,colors,pose=box[cut],c[cut],p[cut]
        def valid(j):return pose_ok(pose[j])
        opts=[j for j in range(len(b)) if not hidden[i] and (center(b[j])[0]>=360)==side and valid(j)]
        j=max(opts,key=lambda k:b[k,3]-b[k,1]) if opts else None
        if not start and j is None:continue
        seq.step(float(sec),b,colors,valid,pose,None if start else j,side,bool(hidden[i]))
        start=True
        if seq.tr.state=='locked' and not seq.last_wrong:ok.append(sec)
        ideal.add(ideal.fb.update(float(sec),None if j is None else pose[j],1))
    data=seq.finish(labels)[1]
    ideal_data=ideal.finish(labels)[1]
    relevant=[r for r in labels if r['descent_start_s'] and r['unclear']=='0' and all(r[k] in ('0','1') for k in TASKS)]
    counts={}
    for task in TASKS:
        # Force all emitted events positive only to recover the assignment mask from the same matcher.
        mask=match([dict(e,results={task:dict(e['results'][task],hit=True)}) for e in seq.events[task]],labels,task)['pred']
        assert sum(mask)==data[task]['matched'] and len(mask)==len(relevant)
        cases=Counter()
        for i,r in enumerate(relevant):
            if r[task]!='1':continue
            mid=.5*(float(r['bottom_start_s'])+float(r['bottom_end_s']))
            live=data[task]['pred'][i]
            oracle=ideal_data[task]['pred'][i]
            label='hit' if live else 'not_flagged' if mask[i] else 'no_event'
            cases[label]+=1
            if not live:
                if not any(abs(sec-mid)<=.20 for sec in ok):cases[label+'_no_lock_near_bottom']+=1
                if any(h and abs(sec-mid)<=.20 for sec,h in zip(t,hidden)):cases[label+'_near_artificial_gap']+=1
                if oracle:cases[label+'_recovered_by_half']+=1
            elif not oracle:cases['only_live_hit']+=1
        counts[task]=cases
    return data,ideal_data,counts

def run(a):
    meta=defaultdict(list)
    with open(a.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):meta[r['clip_id']].append(r)
    report={}
    expected=json.loads((HERE/'guard_scores.json').read_text(encoding='utf8'))
    for split in ['val','test']:
        rows=[audit(cache_file(a.cache,'mix',k),meta[k]) for k,_,_ in cases(a.calib,split,'mix')]
        report[split]={}
        for task in TASKS:
            s=summary([d[task] for d,_,_ in rows])
            ref=expected['mix'][split]['verified'][task]
            assert all(s[k]==ref[k] for k in ('matched','n','tp','fp','fn','extra'))
            counts=sum((c[task] for _,_,c in rows),Counter())
            assert counts['no_event']+counts['not_flagged']==s['fn']
            half=summary([d[task] for _,d,_ in rows])
            report[split][task]=dict(verified=s,privileged_half=half,breakdown=counts)
            print(split,task,dict(counts),'half tp fp',half['tp'],half['false_alerts'])
    report['sha256']={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['error_budget.py','verified.py','runtime.py','squat_mix.py']}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','cache','output'):ap.add_argument(k,type=Path)
    run(ap.parse_args())
