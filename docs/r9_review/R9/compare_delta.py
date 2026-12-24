"""Evaluate already-frozen weights. No fitting or threshold search here."""
import csv,json,sys
from pathlib import Path
import numpy as np
from phone_delta import ROOT,TASKS,ARMS,load_delta,digest
from delta_data import data
from fit_delta import score,measure,metrics
from train import write_csv,save

def read(f):
    with f.open('r',encoding='utf-8-sig',newline='') as file:return list(csv.DictReader(file))

def compare(folder,out,check):
    wf=out/'weights.json';lock=digest(wf)
    if check!=lock:raise ValueError('Supply the locked SHA256 printed during fit')
    w=load_delta(wf)
    old={(r['clip'],int(r['rep']),r['task']):r for r in read(ROOT/'results/singlephone_real_predictions.csv')
         if r['profile']=='safe12' and int(r['rep'])>=0}
    reports=[];details=[];diffs=[];people=[];paired=[];audit={};display=[]
    for group in ('val','test'):
        rows,log=data(folder,[group]);audit.update(log)
        ids=sorted(set(r['person'] for r in rows))
        if set(ids)&set(w['train_people']):raise ValueError('Participant leakage')
        stat=metrics(rows,w,(*ARMS,'r81'));reports.extend(stat)
        for task in TASKS:
            arm=w['choice'][task];m=w['models'][task]
            sub=[r for r in rows if r['task']==task]
            for who in ids:
                for v in ('diagonal','side','pooled'):
                    rr=[r for r in sub if r['person']==who and v in ('pooled',r['view'])]
                    for a in ('r7','r8','adapt','r81'):
                        people.append(dict(split=group,person=who,view=v,task=task,arm=a,**measure(rr,m,arm if a=='r81' else a,'all')))
            for v in ('diagonal','side','pooled'):
                rr=[r for r in sub if v in ('pooled',r['view'])]
                for a in ('r7','r81'):
                    display.append(dict(split=group,view=v,task=task,arm=a,**measure(rr,m,arm if a=='r81' else a,'all',True)))
                vals=[(r,score(r,m,'r7')[1],score(r,m,arm)[1]) for r in rr]
                def change(src,tar,label):return sum(x==src and y==tar and r['label']==label for r,x,y in vals)
                paired.append(dict(split=group,view=v,task=task,added_tp=change(False,True,1),lost_tp=change(True,False,1),
                                   added_fp=change(False,True,0),removed_fp=change(True,False,0),
                                   added_extra=change(False,True,None),removed_extra=change(True,False,None)))
            for r in sub:
                f=r['f'] or {};row={k:v for k,v in r.items() if k!='f'}
                row.update({k:f.get(k) for k in ('bottom_s','emitted_s','confidence','allowed','ready')})
                for a in ('r7','r8','adapt','r81'):
                    s,h,src=score(r,m,arm if a=='r81' else a)
                    row[a+'_score']=s;row[a+'_hit']=int(h);row[a+'_source']=src
                details.append(row)
                if r['rep']<0:continue
                known=old[r['clip'],r['rep'],task]
                assert int(known['label'])==r['label'] and known['source']==r['source']
                for a,b in [('r7','old'),('r8','new')]:
                    if row[a+'_hit']!=int(known[b]=='True') or bool(known[b+'_score'])!=(row[a+'_score'] is not None):
                        diffs.append([r['clip'],r['rep'],task,a,known[b],row[a+'_hit']])
        for r in stat:
            if r['arm'] in ('r7','r8','adapt','r81') and r['scope']=='all':
                print(group,r['view'],r['task'],r['arm'],r['tp'],r['fp'],r['extra'],r['fn'],round(r['f1'],4))
    assert sum(r['rep']>=0 for r in details)==len(old)==866
    assert digest(wf)==lock
    write_csv(out/'metrics.csv',reports);write_csv(out/'by_person.csv',people);write_csv(out/'predictions.csv',details)
    write_csv(out/'paired.csv',paired);write_csv(out/'phone_gate.csv',display)
    save(out/'audit.json',dict(weights_sha256=lock,matched_label_rows=len(old),differences_from_attachment=diffs,
        runtime_locked_frame_deltas={k:r['locked']-r['original_locked'] for k,r in audit.items() if r['locked']!=r['original_locked']},
        val_test_clips=len(audit),train_test_overlap=0))
    print('Changed baseline decisions/coverage vs archive:',len(diffs))
if __name__=='__main__':compare(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
