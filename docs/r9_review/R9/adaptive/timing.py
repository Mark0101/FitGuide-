"""One-to-one timing agreement with independently generated movement intervals. No form ground truth."""
import argparse,csv,json
from pathlib import Path
import numpy as np
TASKS=('shallow_depth','forward_lean','whole_squat')

def truth(root,who):
    path=root/'data/processed/segments/side'/(who+'_repetitions.csv')
    with path.open(encoding='utf-8-sig') as f:
        triplets=[tuple(float(r[x+'_timestamp_ms'])/1000 for x in ('start','bottom','end')) for r in csv.DictReader(f)]
    assert len(triplets)==5 and all(a<b<c for a,b,c in triplets)
    return triplets

def pair(times,events,task):
    candidates=[e for e in events if ('invalid_score' in e if task=='whole_squat' else task in e.get('results',{}))]
    pairs=sorted((abs(e['bottom_s']-b),j,i) for i,(a,b,c) in enumerate(times) for j,e in enumerate(candidates)
                 if a-.001<=e['bottom_s']<=c+.001)
    used=set()
    linked={}
    for err,j,i in pairs:
        if j in used or i in linked:continue
        used.add(j)
        linked[i]=(err,candidates[j]['emitted_s']-times[i][1])
    flags=sum(int(e['flag'] if task=='whole_squat' else e['results'][task]['hit']) for e in candidates)
    return dict(events=len(candidates),flags=flags,linked=linked)
def summary(records,root):
    assert len(records)==20
    report={}
    for task in TASKS:
        cases=[pair(truth(root,'side_person'+str(i)),records['side_person'+str(i)].get('events') or [],task) for i in range(1,21)]
        n=sum(s['events'] for s in cases)
        x=[a for s in cases for a in s['linked'].values()]
        report[task]=dict(events=n,matched=len(x),extra=n-len(x),misses=100-len(x),
             five_of_five=sum(len(s['linked'])==5 for s in cases),flags=sum(s['flags'] for s in cases),
             within_200ms=sum(r[0]<=.20 for r in x),median_p95_bottom_error_s=np.percentile(x,[50,95],axis=0)[:,0].tolist() if x else None,
             median_p95_from_reference_s=np.percentile(x,[50,95],axis=0)[:,1].tolist() if x else None)
    return report
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('reports',type=Path)
    ap.add_argument('output',type=Path)
    a=ap.parse_args()
    reports={}
    for tag in ('','_v11_hz10','_v11_hz12','_v11'):
        data=json.loads((a.reports/('external_r6_side'+tag+'.json')).read_text(encoding='utf8'))
        r=summary(data,a.root)
        print(tag,[(k,v['events'],v['matched'],v['within_200ms'],v['flags'],v['five_of_five']) for k,v in r.items()])
        reports[tag.lstrip('_') or 'original']=r
    a.output.write_text(json.dumps(reports,indent=2,allow_nan=False),encoding='utf8')
