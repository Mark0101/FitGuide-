"""Alternative causal depth head anchored to the forward-lean detector's bottom."""
import sys,json,math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from depth.depth_live import sample,describe,prob,TASK
from lean.lean_stream import LeanStream

class SharedDepth:
    def __init__(self,view,weights=None,*,config=None):
        self.view=view
        self.model=None
        if config is None:
            state=json.loads(Path(weights or HERE/'depth_weights.json').read_text(encoding='utf8'))
            assert state['detection']=={'signal':'gap'}
            self.model=state['model']
        self.segment=LeanStream(view,mode='gap')
        self.reset()
    def reset(self):
        self.segment.reset()
        self.valid=None
        self.track=None
        self.last=None
        self.history=[]
        self.standing=[]
    def push(self,t,pose,track_id):
        t=float(t)
        if not math.isfinite(t):raise ValueError("Need finite timestamps")
        if track_id is None or self.view not in ('side','diagonal'):
            self.reset()
            return
        if (self.track!=track_id or (self.last is not None and not 0<t-self.last<=.55)
            or (self.valid is not None and t-self.valid>.55)):
            self.reset()
        self.track=track_id
        self.last=t
        x=sample(pose)
        if x is not None:
            self.valid=t
            if x[0]<16 and x[3]>148 and x[1]<28 and x[10]>0:
                self.standing=(self.standing+[x])[-16:]
            self.history=[(s,v) for s,v in self.history if t-s<=6.]+[(t,x)]
        e=self.segment.push(t,pose,track_id)
        if e is None:return
        at=e['bottom_s']
        # Match the observed peak without extrapolating any missing pose.
        rows=[(s,v) for s,v in self.history if -.84<=s-at<=.29]
        if len(rows)<2:return
        index=min(range(len(rows)),key=lambda j:abs(rows[j][0]-at))
        if abs(rows[index][0]-at)>1e-6:return
        _,f,q=describe(rows,self.standing,index)
        if q<.32 or not np.isfinite(f).all():return
        event=dict(bottom_s=at,emitted_s=t,quality=float(q),interrupted=e['interrupted'])
        if self.model is None:return dict(event,features={TASK:f})
        m=self.model
        score=float(prob(f[m['indices']],m,self.view))
        suppressed=bool(f[-1]>m.get('max_gap',1.))
        weak=e['interrupted'] or q<.43 or abs(score-m['threshold'])<.08 or suppressed
        result=dict(score=score,threshold=m['threshold'],hit=bool(score>=m['threshold'] and not suppressed),
                    confidence='低' if weak else '中',suppressed=suppressed)
        return dict(event,results={TASK:result},shadow_only=True,suppressed=suppressed)
