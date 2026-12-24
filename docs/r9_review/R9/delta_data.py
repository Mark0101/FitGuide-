"""R8 safe12 offline replay. Generate features before joining annotation times."""
from pathlib import Path
import json,collections
from phone_delta import ROOT,TASKS,TrackEvidence,DEPTH,digest,np
from motion import Window
from singlephone import load_models,evaluate_event
from view_routing import Router,load_router
from build import audited,split,valid,align,BAD

def features(z,models,view_model):
    timeline=collections.defaultdict(list)
    for e in json.loads(str(z['events'])):
        if e.get('results'):timeline[round(e['emitted_s'],6)].append(e)
    router=Router(view_model);placement=stamp=None;win=Window();context=TrackEvidence()
    output={k:[] for k in TASKS};refs=[]
    for t,ok,strong,token,p,state in zip(*(z[k] for k in ('t','ok','strong','ids','pose','state')),strict=True):
        direct=bool(ok and strong)
        win.push(t,p if ok else None,token,strong,state)
        context.update(t,token,direct,state)
        view=router.push(t,p if direct else None,token)
        if view['view']!='unknown':placement=view['view'];stamp=t-float(view.get('age_s',0.))
        if state in ('expired','unselected') or stamp is not None and t-stamp>5.:placement=stamp=None
        for e in timeline.pop(round(t,6),[]):
            if DEPTH in e['results']:
                refs.append(dict(bottom_s=e['bottom_s'],emitted_s=e['emitted_s'],tasks=evaluate_event(win,e,t,models)['tasks']))
            for task in e['results']:
                f=context.describe(e,t,win,task,direct)
                f.update(bottom_s=e['bottom_s'],emitted_s=e['emitted_s'],ready=bool(direct and placement=='diagonal'),
                         allowed=bool(direct and placement=='diagonal' and f['confidence']!='低' and
                                      not e.get('provisional_history') and not e['results'][task].get('suppressed')))
                output[task].append(f)
    if timeline:raise ValueError('Noncausal event')
    for task,events in output.items():
        if [(r['bottom_s'],r['emitted_s']) for r in events]!=[(r['bottom_s'],r['emitted_s']) for r in refs]:
            raise ValueError('Separate event matching required for this dataset')
        for r,q in zip(events,refs,strict=True):
            v=q['tasks'][task];r.update(r8score=v['score'],r8hit=bool(v['hit']))
    return output

def data(folder,groups):
    if digest(folder/'labels.csv')!='c41ae11c03c20a37b6dd4029a85d60093a932ca01d93c61e039952c2f379af47':
        raise ValueError('Expected the frozen MotionIQ labels with LF endings')
    labels=audited(folder/'labels.csv')
    inv=json.loads((ROOT/'results/inventory.json').read_bytes())['safe12']
    models=load_models(ROOT/'results');view_model=load_router(ROOT/'results')
    rows=[];audit={};seen=set()
    for name,rr in sorted(labels.items()):
        group=split(name)
        if group not in groups:continue
        info=inv[name]
        with np.load(folder/'safe12'/(name+'.npz'),allow_pickle=False) as z:
            sha=str(z['sha'])
            if sha!=info['sha256'] or sha in seen or info['split']!=group:raise ValueError('Invalid replay source')
            seen.add(sha)
            events=features(z,models,view_model)
            audit[name]=dict(sha256=sha,samples=len(z['t']),locked=int(z['ok'].sum()),
                             original_locked=info['locked'],events=len(events[DEPTH]))
        for task,ee in events.items():
            matches,used=align(ee,rr)
            def append(r,f):
                rows.append(dict(clip=name,person=name[:11],view=name.split('_')[-1],split=group,
                    rep=int(r['rep_idx']) if r else -1,task=task,source=r['tag_source'] if r else 'extra',
                    label=int(r[task]) if r else None,quarantine=name==BAD,f=f))
            for j,r in enumerate(rr):
                if valid(r):append(r,ee[matches[j]] if j in matches else None)
            for i,e in enumerate(ee):
                if i not in used:append(None,e)
    for k,n in dict(train=715,val=192,test=241).items():
        if k in groups:
            for task in TASKS:
                assert sum(r['task']==task and r['split']==k and r['rep']>=0 for r in rows)==n
    return rows,audit
