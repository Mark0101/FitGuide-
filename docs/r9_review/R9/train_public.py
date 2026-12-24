"""Fit only on train participants. No class other than correct is a negative example."""
import json,sys,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import fit,probability,save,np,write_csv
from transfer_features import NAMES,LABELS

def accepted(r,t):return (r['src']=='z3' or t=='shallow_depth') and r['label'] in ('correct',LABELS[t])
def do_fit(rows,t):
    eligible=[r for r in rows if r['split']=='train' and accepted(r,t)]
    valid=[r for r in eligible if t in r['features']]
    X=np.array([r['features'][t] for r in valid]);y=np.array([int(r['label']==LABELS[t]) for r in valid]);groups=np.array([r['group'] for r in valid]);model=fit(X,y,groups)
    cv=np.full(len(y),np.nan)
    for k in sorted(set(groups)):
        m=groups!=k;cv[~m]=probability(fit(X[m],y[m],groups[m]),X[~m])
    assert np.isfinite(cv).all()
    def objective(threshold):
        fp=float(np.mean(cv[y==0]>=threshold));rec=float(np.mean(cv[y==1]>=threshold))
        return (fp<=.15,rec-fp,-fp,-abs(.5-threshold))
    th=float(max(np.arange(20,96)/100,key=objective))
    model.update(threshold=th,task=t,features=NAMES[t],eligible=len(eligible),train_n=len(y),positive=int(y.sum()),
                 train_groups=sorted(set(groups)),positive_groups=sorted(set(groups[y==1])),
                 by_source=dict(collections.Counter(r['src'] for r in valid)),cv_tp=int((cv[y==1]>=th).sum()),cv_fp=int((cv[y==0]>=th).sum()),
                 production_enabled=False)
    return model

def metrics(items):
    pos=sum(r['actual'] for r in items);tp=sum(r['hit'] and r['actual'] for r in items);fp=sum(r['hit'] and not r['actual'] for r in items)
    return dict(n=len(items),groups=len({r['group'] for r in items}),positive=pos,scored=sum(r['score'] is not None for r in items),tp=tp,fp=fp,fn=pos-tp,
                precision=tp/max(1,tp+fp),recall=tp/max(1,pos),strict_f1=2*tp/max(1,pos+tp+fp))

def main(out):
    path=out/'public_features.json';rows=json.loads(path.read_bytes());models={t:do_fit(rows,t) for t in LABELS};w=out/'public_weights.json'
    save(w,dict(models=models,scope='shadow_only',accepted=False,production_enabled=False,features_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    scores=[];report=[]
    for t,m in models.items():
        print(t,'n=',m['train_n'],'pos=',m['positive'],'groups=',len(m['train_groups']),'positive_groups=',len(m['positive_groups']),'threshold=',m['threshold'],m['by_source'])
        for group in ('val','test'):
            for src in ('z2','z3'):
                sub=[r for r in rows if r['split']==group and r['src']==src and accepted(r,t)]
                if not sub:continue
                pred=[]
                for r in sub:
                    assert r['group'] not in m['train_groups']
                    score=float(probability(m,r['features'][t])) if t in r['features'] else None
                    pred.append(dict(task=t,split=group,src=src,group=r['group'],clip=r['clip'],rep=r['rep'],actual=int(r['label']==LABELS[t]),score=score,hit=score is not None and score>=m['threshold']))
                scores.extend(pred);stat=dict(task=t,split=group,src=src,**metrics(pred));report.append(stat);print(stat)
    write_csv(out/'public_metrics.csv',report);write_csv(out/'public_predictions.csv',scores)
    print('Unique usable training examples:',sum(any(accepted(r,t) and t in r['features'] for t in LABELS) and r['split']=='train' for r in rows))
if __name__=='__main__':main(Path(sys.argv[1]))
