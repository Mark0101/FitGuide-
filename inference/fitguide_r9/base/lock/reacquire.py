"""Optional three-observation same-person re-lock after a multi-frame interruption."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from target import Lock,center,overlap,np

class Reacquire:
    def __init__(self):
        self.local=Lock()
        self.state='unselected'
        self.generation=0
    def start(self,t,boxes,colors,j):
        self.local.start(t,boxes,colors,j)
        self.anchor=colors[j].copy()
        self.memory=self.anchor.copy()
        self.last=float(t)
        self.state='locked'
        self.wait=None
        self.generation+=1
    def expire(self):
        self.local=Lock()
        self.wait=None
        self.state='expired'
        self.anchor=self.memory=None
        return -1
    def step(self,t,boxes,colors,valid):
        if self.state in ('unselected','expired'):return -1
        dt=t-self.local.time
        if not np.isfinite(t) or t<=self.last or dt>4.:return self.expire()
        self.last=float(t)
        j=self.local.step(t,boxes,colors,valid)
        if j>=0:
            self.state='locked'
            self.memory=self.local.recent.copy()
            self.wait=None
            return j
        self.state=self.local.state if dt<=1.20 else 'searching'
        if dt<.31 or not len(boxes):
            self.wait=None
            return -1
        h=max(1,self.local.box[3]-self.local.box[1])
        pred=center(self.local.box)+self.local.v*min(dt,.7)
        spatial=np.linalg.norm(center(boxes)-pred,axis=1)/h
        size=np.abs(np.log(np.maximum(1,boxes[:,3]-boxes[:,1])/h))
        init=np.clip(1-colors@self.anchor/2.,0.,1.)
        recent=np.clip(1-colors@self.memory/2.,0.,1.)
        distance=.45*init+.55*recent
        plausible=(spatial<.4+.8*dt)&(size<.56)&(distance<.31)&(init<.47)&(recent<.42)
        cost=distance+.18*size+.12*spatial/(.4+dt)
        k=int(cost.argmin())
        margin=np.partition(cost,1)[1]-cost[k] if len(cost)>1 else np.inf
        if not plausible[k] or margin<.068 or not valid(k):
            self.wait=None
            return -1
        self.state='confirming'
        if self.wait is None or t-self.wait[1]>.25 or overlap(self.wait[2],boxes)[k]<.29:
            self.wait=(t,t,boxes[k].copy(),1)
            return -1
        begin,_,_,n=self.wait
        self.wait=(begin,t,boxes[k].copy(),n+1)
        if n+1<3 or t-begin<.18:return -1
        self.local.start(t,boxes,colors,k)
        self.local.first=self.anchor.copy()
        self.generation+=1
        self.state='locked'
        self.memory=colors[k].copy()
        self.wait=None
        return k
