"""Optional whole-repetition label. CFRep rule or a user's training manifest."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from squat_live import SquatLive,frame

def score(x,m):
    h=np.clip((np.asarray(x)-m['mean'])/m['scale'],-4.,4.)
    return 1/(1+np.exp(-np.clip(h@m['coef']+m['bias'],-40.,40.)))

class Quality:
    def __init__(self,view,path=None,*,extract=False):
        self.view=view
        self.detector=SquatLive(view,extract_only=True)
        self.model=None if extract else json.loads(Path(path or ROOT/'quality_weights.json').read_text(encoding='utf8'))
        self.previous=None
        self.history=[]
        self.pending=None
        self.id=None
    def finish(self,t):
        if not self.pending: return
        e,top=self.pending
        self.pending=None
        if not top: return
        # Most extended observed posture since the bottom, before renewed descent.
        standing=max(top,key=lambda v:v[3]+v[4])
        feat=e['features']
        d=feat['shallow_depth']
        a=feat['forward_lean']
        u=standing
        x=np.array(d+a+[180-u[3],180-u[4],u[0],u[1],u[2],
                        360-u[3]-u[4],u[0]+d[0],d[3]-u[6],d[1]-u[3],d[5]-u[4]],dtype=float)
        self.history.append(x)
        self.history=self.history[-8:]
        diff=x-np.min(self.history,axis=0)
        x=np.r_[x,diff,float(self.view=='diagonal')]
        out=dict(bottom_s=e['bottom_s'],emitted_s=t,shadow_only=True)
        if self.model is None: return dict(out,x=x)
        s=float(score(x,self.model))
        return dict(out,invalid_score=s,threshold=self.model['threshold'],flag=s>=self.model['threshold'],
                    confidence='低' if e['quality']<.43 or abs(s-self.model['threshold'])<.10 else '中')
    def push(self,t,p,num):
        if self.id!=num or (self.previous is not None and not 0<t-self.previous<=.55):
            self.pending=None
            self.history=[]
            self.detector.reset()
        self.previous=t
        self.id=num
        e=self.detector.push(t,p,num)
        x=frame(p)
        result=None
        if self.pending:
            event,top=self.pending
            if e or t-event['bottom_s']>=1.55 or (top and x is not None and x[0]>min(a[0] for a in top)+12):
                result=self.finish(t)
            elif x is not None: top.append(x)
        if e: self.pending=(e,[] if x is None else [x])
        return result
