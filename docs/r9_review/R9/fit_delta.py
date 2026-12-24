"""Fine-tune R8 on real training subjects. Choose on validation without reading historical event labels for evaluation."""
from pathlib import Path
import argparse,collections,json
import numpy as np
from phone_delta import (TASKS,DEPTH,LEAN,ROOT,ARMS,binding,priors,logit,standard,digest,predict)
from delta_data import data
from train import save,write_csv
from build import split,BAD

def balanced(rows):
    counts=collections.Counter((r['person'],r['label']) for r in rows)
    y=np.array([r['label'] for r in rows],float)
    w=np.array([1/counts[r['person'],r['label']] for r in rows],float)
    for c in (0,1):w[y==c]*=.5/w[y==c].sum()
    return y,w

def solve(rows,X,offset,l2):
    # L2 penalty acts on the UPDATE, preserving the frozen projection model as prior.
    y,w=balanced(rows);d=np.zeros(X.shape[1])
    def loss(b):
        z=offset+X@b
        return float(w@(np.logaddexp(0,z)-y*z)+.5*l2*(b@b))
    for _ in range(80):
        p=1/(1+np.exp(-np.clip(offset+X@d,-30,30)))
        H=X.T@((w*p*(1-p))[:,None]*X)+l2*np.eye(len(d))
        grad=X.T@(w*(p-y))+l2*d
        if np.linalg.norm(grad)<1e-8:return d
        step=np.linalg.solve(H,grad)
        while loss(d-step)>loss(d)-1.e-4*(grad@step)+1.e-15:step*=.5
        d-=step
    raise ValueError('Residual fit did not converge')

def fit_geometry(sample,prior):
    X=standard([r['x'] for r in sample],prior)
    offset=X@prior['coef']+prior['bias']-logit(prior['threshold'])
    delta=solve(sample,np.column_stack((X,np.ones(len(sample)))),offset,.18)
    model={k:prior[k] for k in ('mean','scale','features','threshold','task')}
    model.update(bias=prior['bias']+float(delta[-1]),coef=(prior['coef']+delta[:-1]).tolist())
    return model,delta.tolist()

def fit(rows,crops):
    assert all(r['split']=='train' and split(r['clip'])=='train' for r in rows)
    people=sorted(set(r['person'] for r in rows))
    raw=[r for r in rows if r['source']=='user' and not r['quarantine']]
    legal={(r['clip'],r['rep']):r for r in raw if r['task']==LEAN}
    assert len({(r['clip'],r['rep']) for r in crops})==len(crops)
    for r in crops:
        ref=legal[r['clip'],r['rep']]
        assert r['person']==ref['person'] and r['label']==ref['label'] and r['clip']!=BAD
    primary=[dict(clip=r['clip'],rep=r['rep'],person=r['person'],label=r['label'],x=r['f']['x'])
             for r in raw if r['task']==DEPTH and r['f'] and r['f']['x'] is not None]
    pri=priors();models={};report={};log=[]
    # Learn bounded repetition support on the better represented task; share it with sparse lean.
    hist=[r for r in raw if r['task']==DEPTH and r['f'] and r['f']['context'] is not None]
    z=np.array([r['f']['margin'] for r in hist])
    innovation=np.array([r['f']['context'] for r in hist])-z.clip(-2,2)
    history_weight=float(np.clip(solve(hist,innovation[:,None],z,.015)[0],0.,.5))
    for k,sample in ((DEPTH,primary),(LEAN,crops)):
        # Estimate label persistence on ALL adjacent annotated training repetitions,
        # including missed events. Laplace smoothing. Use only the slope so the
        # training class prior cannot create alerts on its own.
        gt={(r['clip'],r['rep']):r['label'] for r in raw if r['task']==k}
        pairs=np.zeros((2,2),int)
        for (clip,i),y in gt.items():
            if (clip,i-1) in gt:pairs[gt[clip,i-1],y]+=1
        rates=(pairs[:,1]+1)/(pairs.sum(1)+2)
        persistence=max(0.,float(rates[1]-rates[0]))
        counts=[len(set(r['person'] for r in sample if r['label']==y)) for y in (0,1)]
        if min(counts)<3:raise ValueError('Insufficient participants for '+k)
        m,d=fit_geometry(sample,pri[k])
        fitted=standard([r['x'] for r in sample],m)@m['coef']+m['bias']-logit(m['threshold'])
        y,_=balanced(sample)
        models[k]=dict(geometry=m,history_weight=history_weight,persistence=persistence,
            strong_pos=max(0.,float(np.quantile(fitted[y==0],.9))),
            strong_neg=min(0.,float(np.quantile(fitted[y==1],.1))))
        report[k]=dict(n=len(sample),positive=sum(r['label'] for r in sample),
                       persons=len(set(r['person'] for r in sample)),negative_people=counts[0],
                       positive_people=counts[1],delta=d,transitions=pairs.tolist())
        log.extend(dict(task=k,clip=r['clip'],rep=r['rep'],label=r['label']) for r in sample)
    report['shared_context']=dict(n=len(hist),positive=sum(r['label'] for r in hist),weight=history_weight)
    return dict(version='8.1',binding=binding(),train_people=people,models=models,
                production_enabled=False,training=report),log

def score(row,model,arm):
    f=row['f']
    return (None,False,'missing') if f is None else predict(f,model,arm)

def measure(records,model,arm,scope,display=False):
    n=pos=match=scored=tp=fp=extra=unverified=weak=used=0
    for r in records:
        if scope=='user' and r['source']=='dataset':continue
        f=r['f'];s,h,src=score(r,model,arm)
        if display and (not f or not f['allowed']):s=None;h=False
        if r['source']=='extra':
            extra+=int(h);continue
        n+=1;pos+=r['label'];match+=int(f is not None);scored+=int(s is not None)
        used+=int(s is not None and src not in ('r7','missing'))
        if h:
            tp+=r['label'];fp+=1-r['label'];weak+=int(f['confidence']=='低')
            unverified+=int(r['source']=='dataset')
    return dict(n=n,positive=pos,matched=match,scored=scored,uses_update_or_r8=used,
                tp=tp,fp=fp,unverified=unverified,extra=extra,fn=pos-tp,low_confidence_hits=weak,
                precision=tp/max(1,tp+fp+extra),recall=tp/max(1,pos),f1=2*tp/max(1,pos+tp+fp+extra))

def metrics(rows,w,arms=ARMS):
    stats=[]
    for task in TASKS:
        for v in ('diagonal','side','pooled'):
            rr=[r for r in rows if r['task']==task and v in (r['view'],'pooled')]
            for scope in ('all','user'):
                for arm in arms:
                    st=measure(rr,w['models'][task],w['choice'][task] if arm=='r81' else arm,scope)
                    stats.append(dict(split=rr[0]['split'],task=task,view=v,scope=scope,arm=arm,**st))
    return stats

def choose(stats,k):
    # Require non-regression on the intended oblique use case AND pooled video.
    # Side-only is diagnostic. Never select on historical-test examples.
    assert all(x['split']=='val' for x in stats)
    d={(r['view'],r['scope'],r['arm']):r for r in stats if r['task']==k}
    choices={}
    for arm in ('r7','temporal','supported','sequence','guarded','fused','combined'):
        reasons=[];quality=0.
        for v in ('diagonal','pooled'):
            for scope in ('all','user'):
                a=d[v,scope,arm];b=d[v,scope,'r7']
                if a['f1']+1e-9<b['f1'] or a['fp']+a['extra']>b['fp']+b['extra']+1:
                    reasons.append(v+'_'+scope)
                quality+=a['f1']*(2 if v=='diagonal' else 1)
        choices[arm]=dict(failed=reasons,objective=quality/6)
    return max((a for a,r in choices.items() if not r['failed']),key=lambda a:choices[a]['objective']),choices

def main(w,out):
    out.mkdir(parents=True,exist_ok=False)
    train,_=data(w,['train'])
    model,log=fit(train,json.loads((w/'lean_crops.json').read_bytes()))
    print('Training:',model['training'])
    val,_=data(w,['val']);stats=metrics(val,model)
    selections={k:choose(stats,k) for k in TASKS}
    model['choice']={k:s[0] for k,s in selections.items()}
    save(out/'selection.json',{k:s[1] for k,s in selections.items()})
    write_csv(out/'validation.csv',stats);write_csv(out/'fit.csv',log)
    save(out/'weights.json',model)
    print('Locked:',model['choice'],digest(out/'weights.json'))
    for r in stats:
        if r['scope']=='all' and r['view']!='side':
            print(r['task'],r['view'],r['arm'],round(r['f1'],3),r['tp'],r['fp'],r['extra'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();main(a.data,a.out)
