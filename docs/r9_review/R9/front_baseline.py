"""Frontal knee tracking experiment. Only JSON research records, no UI or speech feedback."""
import sys
from collections import deque
from pathlib import Path
root=Path(__file__).resolve().parent;sys.path[:0]=[str(root),str(root/'adaptive')]
from engine import Adaptive
from motion import np,probability
from transfer_features import vectors,at_bottom,NAMES

class FrontTurn:
    def __init__(self,model):
        assert model['features']==NAMES['knee_valgus'] and not model['production_enabled']
        self.model=model;self.reset()
    def reset(self):
        self.token=None;self.last=None;self.history=deque(maxlen=40);self.ready=False;self.low=None
    def push(self,t,pose,token):
        if not np.isfinite(t) or token is None or pose is None:self.reset();return []
        if token!=self.token or (self.last is not None and not 0<t-self.last<=.28):self.reset()
        v=vectors(pose[None],pose[None]);d=v['shallow_depth'][0,0]
        if not np.isfinite(d) or not np.isfinite(v['knee_valgus']).all():self.reset();return []
        self.token=token;self.last=t;self.history.append((t,d,pose.copy()))
        if d>.72:self.ready=True
        if not self.ready:return []
        if self.low is None:
            if d<.55:self.low=(t,d)
            return []
        if d<self.low[1]:self.low=(t,d);return []
        b,m=self.low
        if t-b>1.2:self.reset();return []
        if t-b<.1 or d-m<.105:return []
        rows=[x for x in self.history if abs(x[0]-b)<=.23];self.low=None;self.ready=False
        if len(rows)<3 or rows[0][0]>=b:return []
        seq=np.stack([r[2] for r in rows]);feat=at_bottom(vectors(seq,seq),np.ones(len(rows),bool)).get('knee_valgus')
        if feat is None:return []
        s=float(probability(self.model,feat));return [dict(bottom_s=b,emitted_s=t,shadow_only=True,r8_research_only={'knee_valgus':dict(public_score=s,public_hit=s>=self.model['threshold'])})]
