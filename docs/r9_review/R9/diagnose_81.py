"""Audit the view/quality gate without changing scores. No training, no human votes."""
import csv,sys
from pathlib import Path
import numpy as np
from phone_delta import TASKS,DEPTH,digest
from train import write_csv,save

def read(f):
    with f.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def diagnose(data,out):
    rows=read(out/'predictions.csv')
    causes=[];review=[];events={};omit=[]
    for row in rows:
        if row['view']!='diagonal' or row['r81_hit']!='1':continue
        name,k=row['clip'],row['task']
        if name not in events:
            with np.load(data/'safe12'/(name+'.npz'),allow_pickle=False) as z:
                import json
                events[name]={(round(e['emitted_s'],6),key):e for e in json.loads(str(z['events'])) for key in e.get('results',{})}
        e=events[name][round(float(row['emitted_s']),6),k]
        reason=('view_or_lock' if row['ready']!='True' else 'display' if row['allowed']=='True' else
                'suppressed' if e['results'][k].get('suppressed') or e.get('provisional_history') else
                'after_gap' if e.get('after_gap') else 'uncertain')
        row['reason']=reason
        if reason in ('uncertain','after_gap'):
            review.append(dict(clip=name,estimated_bottom_s=round(float(row['bottom_s']),3),
                            output_s=round(float(row['emitted_s']),3),task=k,reason=reason))
    for g in ('val','test'):
        for k in TASKS:
            block=[r for r in rows if r['view']=='diagonal' and r['split']==g and r['task']==k]
            for y in ('1','0'):
                sub=[r for r in block if r['label']==y and 'reason' in r]
                causes.append(dict(split=g,task=k,label=y,raw_hits=len(sub),
                    **{t:sum(r['reason']==t for r in sub) for t in ('view_or_lock','suppressed','after_gap','uncertain','display')}))
            for p in sorted({r['person'] for r in block}):
                sub=[r for r in block if r['person']!=p]
                count=sum(r['label']=='1' for r in sub)
                res={}
                for m in ('r7','r81'):
                    key=m+'_hit';tp=sum(r[key]=='1' and r['label']=='1' for r in sub)
                    res[m]=2*tp/(count+sum(int(r[key]) for r in sub)) if count else None
                omit.append(dict(split=g,task=k,excluded=p,positive=count,**res,
                              delta=res['r81']-res['r7'] if count else None))
    write_csv(out/'blockers.csv',causes);write_csv(out/'review_queue.csv',review)
    write_csv(out/'omit_one_person.csv',omit)
    print('Review-only rows',len(review))
if __name__=='__main__':diagnose(*map(Path,sys.argv[1:]))
