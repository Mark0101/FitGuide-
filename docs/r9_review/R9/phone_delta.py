"""Causal R8.1 shadow heads. Inputs are a selected track and past model outputs only."""
from pathlib import Path
from collections import deque
import json, hashlib
import numpy as np
from singlephone import window_features, load_models
from transfer_features import from_window
from motion import TASKS, probability
ROOT=Path(__file__).resolve().parent
ARMS=('r7','r8','adapt','fused','temporal','combined','guarded','sequence','supported')
DEPTH,LEAN=TASKS

def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()

def logit(p):
    p=np.clip(p,1e-5,1-1e-5)
    return float(np.log(p/(1-p)))

def sigmoid(x):return float(1/(1+np.exp(-np.clip(x,-35.,35.))))

def standard(x,m):
    return ((np.asarray(x)-m['mean'])/m['scale']).clip(-4,4)

def priors():
    folder=ROOT/'results'
    single=load_models(folder)
    public=json.loads((folder/'public_weights.json').read_bytes())['models']
    return {DEPTH:single[DEPTH],LEAN:public[LEAN]}

def binding():
    names=['results/'+k+'.json' for k in ('singlephone_weights','public_weights','phone_view_weights')]
    return {k:digest(ROOT/k) for k in names}

class TrackEvidence:
    """Keep three previous R7 observations. Do not reuse across ambiguity or track breaks."""
    def __init__(self):
        self.history={k:deque(maxlen=3) for k in TASKS}
        self.token=self.last=None

    def update(self,t,token,strong,state):
        if (token!=self.token or state not in ('locked','missing') or self.last is None or
                not 0<t-self.last<=.28):
            for h in self.history.values():h.clear()
        if strong and state=='locked':self.token=token;self.last=t
        for h in self.history.values():
            while h and t-h[0][0]>8.:h.popleft()

    def describe(self,e,t,win,task,direct):
        r=e['results'][task];s=r.get('score');thr=r['threshold']
        good=bool(direct and s is not None and not r.get('suppressed') and not e.get('provisional_history')
                  and not e.get('interrupted') and not e.get('after_gap'))
        x=None;h=self.history[task];margin=None if s is None else logit(s)-logit(thr)
        context=None
        if good:
            prior=[v for ts,v in h if .7<t-ts<=8.]
            if prior:context=float(np.mean(prior))
            b=e['bottom_s']
            obs,_=win.at(b,t,focus=False)
            if obs:
                x=(window_features(win,b,t)[0] if task==DEPTH else from_window(win,b,t)).get(task)
            h.append((t,float(np.clip(margin,-2,2))))
        return dict(score=s,threshold=thr,hit=bool(r['hit']),margin=margin,x=x,
                    context=context,eligible=good,confidence=r.get('confidence','低'))

def predict(f,m,arm):
    """Outputs use the R7 threshold scale except for the original R8 head."""
    if arm=='r8':return f.get('r8score'),bool(f.get('r8hit',False)),'original_singlephone'
    def base():return f['score'],f['hit'],'r7'
    if arm=='r7' or not f['eligible']:return base()
    z=f['margin'];actions=[]
    if arm in ('adapt','fused','combined','guarded','supported') and f['x'] is not None and m['geometry'] is not None:
        g=m['geometry']; v=logit(probability(g,f['x']))-logit(g['threshold'])
        if arm in ('guarded','supported'):
            v=max(0.,v-m['strong_pos'])+min(0.,v-m['strong_neg'])
        if arm=='supported' and (f['context'] is None or f['context']*v<=0):v=0.
        if arm=='adapt' or v!=0.:
            z=v if arm=='adapt' else z+.5*float(np.clip(v,-2,2))
            actions.append('geometry')
    if arm in ('temporal','combined','guarded') and f['context'] is not None:
        z+=m['history_weight']*(f['context']-float(np.clip(f['margin'],-2,2)))
        actions.append('history')
    if arm in ('sequence','supported') and f['context'] is not None:
        # Previous R7 margins only. Temper the transition update to limit correlation.
        z+=.5*logit(.5+m['persistence']*(sigmoid(f['context'])-.5))
        actions.append('sequence')
    if not actions:return base()
    return sigmoid(z+logit(f['threshold'])),bool(z>=0),'+'.join(actions)

def load_delta(file=None):
    w=json.loads(Path(file or ROOT/'continuation/weights.json').read_bytes())
    if w['binding']!=binding() or w['production_enabled'] is not False or w['version']!='8.1':
        raise ValueError('Invalid R8.1 weights or mismatched R8 source')
    for task in TASKS:
        if w['choice'][task] not in ('r7','fused','temporal','combined','guarded','sequence','supported'):raise ValueError('Unexpected arm')
    return w
