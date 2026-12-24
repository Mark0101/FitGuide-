"""Person-grouped training. Select on validation, then run frozen candidates on the historical cohort."""
import sys,json,csv,hashlib,argparse,collections,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from build import audited,valid,split,PROFILES,BAD
from motion import probability,TASKS,np

ARMS=('geom','focus')

def fit(x,y,people):
    # Every person gets the same total weight within a class. No clip or person ID feature.
    counts=collections.Counter(zip(people,y));weight=np.array([1./counts[p,c] for p,c in zip(people,y)])
    assert set(y)=={0,1} and np.isfinite(x).all()
    for c in (0,1):weight[y==c]*=.5/weight[y==c].sum()
    mu=weight@x;scale=np.sqrt(weight@((x-mu)**2)).clip(.0001)
    X=np.column_stack((((x-mu)/scale).clip(-4,4),np.ones(len(y))))
    w=np.zeros(X.shape[1]); penalty=np.eye(len(w))*.055;penalty[-1,-1]=0.
    for _ in range(40):
        p=1/(1+np.exp(-np.clip(X@w,-32,32)))
        h=X.T@(X*(weight*p*(1-p))[:,None])+penalty
        dw=np.linalg.solve(h,X.T@(weight*(p-y))+penalty@w);w-=dw
        if np.linalg.norm(dw)<1e-8:break
    return dict(mean=mu.tolist(),scale=scale.tolist(),coef=w[:-1].tolist(),bias=float(w[-1]))

def train(rows,task,arm):
    # A single representative per clip and rep; choose safe when both modes observed it.
    chosen={}
    for r in rows:
        if (r['split']=='train' and r['source']=='user' and not r['quarantine'] and r['task']==task
            and arm in r['fields'] and not r['suppressed']):chosen.setdefault((r['clip'],r['rep']),r)
    sample=list(chosen.values());X=np.array([r['fields'][arm] for r in sample]);y=np.array([r['label'] for r in sample]);p=np.array([r['subject'] for r in sample])
    model=fit(X,y,p);cv=np.full(len(y),np.nan)
    for pid in sorted(set(p)):
        m=p!=pid
        if len(set(y[m]))==2:cv[~m]=probability(fit(X[m],y[m],p[m]),X[~m])
    threshold=.5;valid_cv=bool(np.isfinite(cv).all())
    if valid_cv:
        # Keep a conservative false positive budget in train-only, grouped out-of-fold predictions.
        def utility(t):
            recall=float(np.mean(cv[y==1]>=t));fpr=float(np.mean(cv[y==0]>=t))
            return (fpr<=.15,recall-fpr,-fpr,-abs(.5-t))
        threshold=float(max(np.arange(35,91)/100,key=utility))
    model.update(threshold=threshold,feature_set=arm,train_n=len(y),train_positive=int(y.sum()),subjects=len(set(p)),
        positive_people=len(set(p[y==1])),negative_people=len(set(p[y==0])),cv_complete=valid_cv,
        cv_tp=int((cv[y==1]>=threshold).sum()) if valid_cv else None,cv_fp=int((cv[y==0]>=threshold).sum()) if valid_cv else None,
        accepted=False,production_enabled=False)
    refs=[dict(clip=r['clip'],rep=r['rep'],task=task,source=r['source'],label=r['label'],profile=r['profile'],arm=arm,
               out_of_person_score=round(float(z),7) if np.isfinite(z) else None) for r,z in zip(sample,cv)]
    return model,refs

def score(model,fields,suppressed):
    key=model['feature_set']
    if key not in fields or suppressed:return None,False
    prob=float(probability(model,fields[key]));return prob,prob>=model['threshold']

def prediction(r,arm,models):
    if arm=='r7':return r.get('old_score'),r['old']
    if arm=='guard':return (r.get('old_score'),r['old']) if r['fields'] else (None,False)
    return score(models[r['task']][arm],r['fields'],r.get('suppressed',False))

def summary(records,arm,models,scope):
    votes=[(r,*prediction(r,arm,models)) for r in records if scope=='all' or r['source'] in ('user','extra')]
    n=pos=matched=scored=tp=fp=extra=early=late=unverified=0;delays=[]
    for r,s,h in votes:
        if r['source']=='extra':extra+=int(h);continue
        n+=1;pos+=r['label'];matched+=int('bottom' in r);scored+=int(s is not None)
        if s is not None:delays.append(r['emitted']-r['bottom'])
        if h:
            tp+=r['label'];fp+=1-r['label'];unverified+=int(r['source']=='dataset')
    return dict(n=n,positives=pos,matched=matched,scored=scored,tp=tp,fp=fp,extra=extra,fn=pos-tp,unverified_alerts=unverified,
        precision=tp/max(1,tp+fp+extra),recall=tp/max(1,pos),strict_f1=2*tp/max(1,pos+tp+fp+extra),
        delay_p50_p95_s=np.percentile(delays,[50,95]).tolist() if delays else None)

def compare(table,models):
    return {p:{t:{a:{s:summary([r for r in table if r['profile']==p and r['task']==t],a,models,s)
        for s in ('user','all')} for a in ('r7','guard',*ARMS)} for t in TASKS} for p in PROFILES}

def choose(val,models):
    # Use one model per task across profiles. Never choose a classifier on historical scores.
    decision={}
    for t in TASKS:
        options=['r7'];why={}
        for a in ARMS:
            m=models[t][a];reason=[]
            if min(m['positive_people'],m['negative_people'])<3 or not m['cv_complete']:reason.append('insufficient_training_subjects')
            for p in PROFILES:
                for s in ('user','all'):
                    old=val[p][t]['r7'][s];new=val[p][t][a][s]
                    if new['strict_f1']<old['strict_f1'] or new['fp']+new['extra']>old['fp']+old['extra']+1:
                        reason.append(p+'_'+s+'_regression_or_excess_alerts')
            why[a]=reason
            if not reason:options.append(a)
        def objective(a):return sum(val[p][t][a][s]['strict_f1'] for p in PROFILES for s in ('user','all'))
        decision[t]={'validation_choice':max(options,key=objective),'reasons':why}
    return decision

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def save(path,j):path.write_text(json.dumps(j,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')

def main(a):
    out=a.out;out.mkdir(exist_ok=True,parents=True)
    labels=audited(a.data/'labels.csv');table=[];inventory={}
    assert hashlib.sha256((a.data/'labels.csv').read_bytes()).hexdigest()=='c41ae11c03c20a37b6dd4029a85d60093a932ca01d93c61e039952c2f379af47'
    for p in PROFILES:
        data=json.loads((a.data/(p+'_table.json')).read_bytes());inv=json.loads((a.data/(p+'_inventory.json')).read_bytes());inventory[p]=inv
        assert set(inv)==set(labels) and len(set(r['sha256'] for r in inv.values()))==len(inv)
        for g,n in [('train',715),('val',192),('test',241)]:
            for task in TASKS:assert sum(r['label'] is not None and r['split']==g and r['task']==task for r in data)==n
        table.extend(dict(r,profile=p) for r in data)
    splits={g:sorted({r['subject'] for r in table if r['split']==g}) for g in ('train','val','test')}
    assert sum(map(len,splits.values()))==len(set(sum(splits.values(),[])))==25
    save(out/'split.json',splits);save(out/'inventory.json',inventory)
    save(out/'quarantine.json',dict(clip=BAD,reason='Dumbbell pulling movement, not a squat. No label changed.',
        raw_labels=[r for r in labels[BAD]],profiles={p:inventory[p][BAD] for p in PROFILES}))
    models={};refs=[]
    for task in TASKS:
        models[task]={}
        for akey in ARMS:
            m,reference=train(table,task,akey);models[task][akey]=m;refs.extend(reference)
            print(task,akey,{k:v for k,v in m.items() if k not in ('mean','scale','coef')})
    write_csv(out/'fit_rows.csv',refs)
    val=compare([r for r in table if r['split']=='val'],models);decision=choose(val,models)
    weights=dict(accepted=False,production_enabled=False,models=models,selection=decision,scope='shadow_only')
    save(out/'weights.json',weights)
    digest=hashlib.sha256((out/'weights.json').read_bytes()).hexdigest()
    # The historical cohort does not affect fit, thresholds, or validation_choice.
    test=compare([r for r in table if r['split']=='test'],models)
    results=dict(val=val,test=test);save(out/'comparison.json',dict(metrics=results,weights_sha256=digest,accepted=False,production_enabled=False))
    details=[];by_subject=[];summary_rows=[]
    for g in ['val','test']:
        for p in PROFILES:
            for task in TASKS:
                rec=[r for r in table if r['profile']==p and r['task']==task and r['split']==g]
                print(g,p,task,[(a,round(d['user']['strict_f1'],3),round(d['all']['strict_f1'],3),d['all']['tp'],d['all']['fp'],d['all']['scored']) for a,d in results[g][p][task].items()])
                for akey,block in results[g][p][task].items():
                    for scope,stats in block.items():
                        common=dict(group=g,profile=p,task=task,arm=akey,scope=scope)
                        summary_rows.append(dict(common,**stats))
                        for who in splits[g]:by_subject.append(dict(common,subject=who,**summary([r for r in rec if r['subject']==who],akey,models,scope)))
                for r in rec:
                    row={k:r.get(k) for k in ('split','profile','task','clip','subject','view','rep','source','label','reason','bottom','emitted','start','end','provisional','suppressed')}
                    for arm in ('r7','guard',*ARMS):row[arm+'_score'],row[arm+'_hit']=prediction(r,arm,models)
                    details.append(row)
    write_csv(out/'metrics.csv',summary_rows);write_csv(out/'by_person.csv',by_subject);write_csv(out/'predictions.csv',details)
    print('Validation decision',decision)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('out',type=Path);main(parser.parse_args())
