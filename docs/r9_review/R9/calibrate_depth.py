"""R8 single-camera depth calibration. Fit on explicit original training labels only.
The public classifier and R7 scorer are frozen inputs. No validation or historical
cohort outcomes enter the fit or threshold selection. The result is shadow only.
"""
from pathlib import Path
import argparse, collections, json, hashlib, sys
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from transfer_test import rescore
from shadow_live import weights
from train import fit, probability, summary, save, write_csv, np


def logit(score):
    s=np.clip(np.asarray(score,dtype=float),.001,.999)
    return np.log(s/(1-s))


def inputs(old,public):
    return [float(logit(old)),float(logit(public))]


def score(row,m):
    if row.get('public_score') is None or row.get('old_score') is None:
        return row.get('old_score'),row['old']
    z=float(probability(m,inputs(row['old_score'],row['public_score'])))
    return z,z>=m['threshold']


def load(data,models,profile):
    table=[r for r in json.loads((data/(profile+'_table.json')).read_bytes()) if r['task']=='shallow_depth']
    by_clip=collections.defaultdict(list)
    for r in table:by_clip[r['clip']].append(r)
    for k,rows in sorted(by_clip.items()):
        events=rescore(data/profile/(k+'.npz'),models)
        for r in rows:
            if 'bottom' in r:r.update(events[(r['task'],r['bottom'],r['emitted'])])
            else:r.update(public_score=None,public_hit=False,hybrid_score=None,hybrid_hit=False,status='no_event')
            r['profile']=profile
    return table


def main(data,out):
    models=weights(out);rows=[]
    for p in ('safe12','carry12'):rows+=load(data,models,p)
    chosen={}
    for r in rows:
        if r['split']=='train' and r['source']=='user' and not r['quarantine'] and not r.get('suppressed') and r.get('public_score') is not None and r.get('old_score') is not None:
            chosen.setdefault((r['clip'],r['rep']),r)
    chosen=list(chosen.values())
    X=np.array([inputs(r['old_score'],r['public_score']) for r in chosen]);y=np.array([r['label'] for r in chosen]);p=np.array([r['subject'] for r in chosen]);old=np.array([r['old'] for r in chosen],dtype=bool)
    assert min(len(set(p[y==0])),len(set(p[y==1])))>=3
    m=fit(X,y,p);cv=np.full(len(p),np.nan)
    for person in sorted(set(p)):
        mask=p!=person;assert set(y[mask])=={0,1}
        cv[~mask]=probability(fit(X[mask],y[mask],p[mask]),X[~mask])
    assert np.isfinite(cv).all()
    fplimit=int((old&(y==0)).sum())
    def utility(t):
        hit=cv>=t;fp=int((hit&(y==0)).sum());tp=int((hit&(y==1)).sum())
        return (fp<=fplimit,tp if fp<=fplimit else -fp,-fp,float(t))
    th=float(max(np.r_[np.arange(.50,1.,.01),1.],key=utility));hits=cv>=th
    m.update(task='shallow_depth',feature_names=['R7_logit','public_depth_logit'],threshold=th,train_n=len(y),positive=int(y.sum()),subjects=sorted(set(p)),positive_subjects=sorted(set(p[y==1])),negative_subjects=sorted(set(p[y==0])),cv_tp=int((hits&(y==1)).sum()),cv_fp=int((hits&(y==0)).sum()),cv_r7_fp_limit=fplimit,cv_r7_tp=int((old&(y==1)).sum()),production_enabled=False)
    artifact=out/'calibrated_depth.json';save(artifact,dict(accepted=False,production_enabled=False,scope='shadow_only',public_weights_sha256=hashlib.sha256((out/'public_weights.json').read_bytes()).hexdigest(),model=m))
    print('FROZEN',m,flush=True)
    write_csv(out/'calibrated_depth_fit.csv',[dict(clip=r['clip'],rep=r['rep'],subject=r['subject'],profile=r['profile'],label=r['label'],r7_score=r['old_score'],public_score=r['public_score'],calibration_oof=float(z)) for r,z in zip(chosen,cv)])
    reports=[];pred=[]
    for profile in ('safe12','carry12'):
        for group in ('val','test'):
            source=[r for r in rows if r['profile']==profile and r['split']==group]
            for r in source:
                z,hit=score(r,m);r['calibrated_score']=z;r['calibrated_hit']=hit
                pred.append({k:r.get(k) for k in ('clip','rep','subject','split','profile','source','label','status','bottom','emitted','old_score','old','public_score','public_hit','calibrated_score','calibrated_hit')})
            for arm in ('r7','calibrated'):
                block=source if arm=='r7' else [dict(r,old=r['calibrated_hit'],old_score=r['calibrated_score']) for r in source]
                for scope in ('user','all'):
                    result=summary(block,'r7',{},scope);reports.append(dict(profile=profile,split=group,arm=arm,scope=scope,**result));print(profile,group,arm,scope,round(result['strict_f1'],3),result['tp'],result['fp'],result['extra'])
    write_csv(out/'calibrated_depth_metrics.csv',reports);write_csv(out/'calibrated_depth_predictions.csv',pred)
    reason=[]
    for p in ('safe12','carry12'):
        for s in ('all','user'):
            old,new=[next(r for r in reports if r['profile']==p and r['split']=='val' and r['arm']==a and r['scope']==s) for a in ('r7','calibrated')]
            if new['strict_f1']<old['strict_f1'] or new['fp']+new['extra']>old['fp']+old['extra']+1:reason.append(p+' '+s)
    save(out/'calibrated_depth_decision.json',dict(validation_pass=not reason,failed=reason,production_enabled=False,accepted=False,weights_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),notes='Exploratory; R7 input was trained previously, target validation/history were already inspected in previous experiments.'))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('out',type=Path);a=parser.parse_args();main(a.data,a.out)
