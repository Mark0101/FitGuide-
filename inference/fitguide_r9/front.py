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
        self.token=None;self.last=None;self.history=deque(maxlen=40);self.ready=False;self.low=None;self.reference=deque(maxlen=55)
    def push(self,t,pose,token):
        if not np.isfinite(t) or token is None or pose is None:self.reset();return []
        if token!=self.token or (self.last is not None and not 0<t-self.last<=.28):self.reset()
        # Projected knee-to-hip height over shin height is highly view dependent. Instead
        # find a drop relative to this same track's recent standing leg height.
        if not np.isfinite(pose[11:17]).all() or min(pose[11:17,2])<.28:self.reset();return []
        length=float(pose[15:17,1].mean()-pose[11:13,1].mean())
        if length<4:self.reset();return []
        self.reference.append((t,length))
        while self.reference and t-self.reference[0][0]>5.:self.reference.popleft()
        stand=float(np.percentile([v for _,v in self.reference],90));d=length/stand
        self.token=token;self.last=t;self.history.append((t,d,pose.copy()))
        if d>.92 and len(self.reference)>=2:self.ready=True
        if not self.ready:return []
        if self.low is None:
            if d<.83:self.low=(t,d)
            return []
        if d<self.low[1]:self.low=(t,d);return []
        b,m=self.low
        if t-b>1.2:self.reset();return []
        if t-b<.1 or d-m<.07:return []
        rows=[x for x in self.history if abs(x[0]-b)<=.23];self.low=None;self.ready=False
        if len(rows)<3 or rows[0][0]>=b:return []
        seq=np.stack([r[2] for r in rows]);mat=vectors(seq,seq)['knee_valgus'];mat=mat[np.isfinite(mat).all(axis=1)]
        feat=np.median(mat,axis=0) if len(mat)>=2 else None
        if feat is None:return []
        s=float(probability(self.model,feat));return [dict(bottom_s=b,emitted_s=t,shadow_only=True,r8_research_only={'knee_valgus':dict(public_score=s,public_hit=s>=self.model['threshold'])})]

class NoFeedback:
    last=None
    def update(self,*args,**kw):return []
    def finish(self):return []

class FrontShadow(Adaptive):
    def __init__(self,net,model):
        self.turn=FrontTurn(model);super().__init__(net,'front',solo=False,carry=False,fast=12)
    def reset(self):
        super().reset();self.turn.reset();self.last_input=None
        for player in (self.primary,self.reviewer):player.fb=NoFeedback()
    def step(self,t,img,point=None,*,det=None):
        if not np.isfinite(t) or (point is None and self.last_input is not None and t<=self.last_input):
            self.reset();raise ValueError('Non-increasing time. Reselect the person.')
        super().step(t,img,point,det=det);self.last_input=t
        p=self.primary;ok=self.state=='locked' and p.source=='direct' and self.last_clear==t
        return self.turn.push(t,p.last_pose if ok else None,p.selector.generation)
