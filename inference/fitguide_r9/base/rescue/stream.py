"""Use a second bottom proposal only when the primary one has not fired."""
from pathlib import Path
import math,sys,json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from depth.depth_live import DepthLive,TASK,sample,describe,prob
from lean.lean_stream import LeanStream
from shared.stream import SharedDepth

class RescueDepth:
    scheme='rescue'
    filename='weights.json'
    def __init__(self,view,weights=None,*,config=None):
        self.view=view
        self.model=None
        if config is None:
            state=json.loads(Path(weights or HERE/self.filename).read_text(encoding='utf8'))
            assert state.get('scheme','rescue')==self.scheme
            self.model=state['model']
            detection=state['detection']
        else:
            detection=config
        self.primary=SharedDepth(view,config={'signal':'gap'}) if self.scheme=='shared' else DepthLive(view,config=detection)
        self.backup=LeanStream(view,mode='gap') if self.scheme=='rescue' else None
        self.reset()
    def reset(self):
        self.track=self.last=None
        self.last_bottom=-1e6
        self.pending=None
        self.history=[]
        self.primary.reset()
        if self.backup:self.backup.reset()
    def push(self,t,pose,track_id):
        t=float(t)
        if not math.isfinite(t):raise ValueError('Need finite time')
        if self.view not in ('side','diagonal') or track_id is None:
            self.reset()
            return
        if self.track!=track_id or self.last is not None and not 0<t-self.last<=.55:
            self.reset()
        self.track=track_id
        self.last=t
        x=sample(pose)
        if x is not None:self.history.append((t,x))
        self.history=[r for r in self.history if t-r[0]<=3.]
        a=self.primary.push(t,pose,track_id) if self.scheme=='shared' else self.primary.consume(t,x,track_id)
        if self.backup is None:
            return self.emit(t,a,False) if a is not None else None
        b=self.backup.push(t,pose,track_id)
        if b and b['bottom_s']-self.last_bottom>=.74:
            self.pending=b
        if a and a['bottom_s']-self.last_bottom>=.74:
            self.pending=None
            return self.emit(t,a,False)
        e=self.pending
        if e is None or t-e['bottom_s']<.64:return
        self.pending=None
        if e['bottom_s']-self.last_bottom<.74:return
        # Let the primary detector finish first. Re-examine the deepest valid observation.
        nearby=[(s,p) for s,p in self.history if -.33<=s-e['bottom_s']<=.42]
        if len(nearby)<2:return
        at=max(nearby,key=lambda r:.65*r[1][0]+.35*(180-r[1][3]))[0]
        if at-self.last_bottom<.74:return
        seq=[(s,p) for s,p in self.history if -.9<=s-at<=.34]
        idx=next(i for i,(s,_) in enumerate(seq) if s==at)
        _,f,q=describe(seq,self.primary.standing,idx)
        if q<.32 or not np.isfinite(f).all():return
        return self.emit(t,dict(bottom_s=at,quality=q,interrupted=e['interrupted'],features={TASK:f}),True)
    def emit(self,t,e,backup):
        at=e['bottom_s']
        self.last_bottom=at
        f=e['features'][TASK]
        near=[p for s,p in self.history if abs(s-at)<=.28]
        after=[p for s,p in self.history if .10<=s-at<=.72]
        before=[p for s,p in self.history if -.9<=s-at<=-.1]
        best=max([p[0] for p in near],default=0)
        up=best-min([p[0] for p in after],default=best)
        down=best-min([p[0] for p in before],default=best)
        interrupted=bool(e.get('interrupted',False))
        feat=np.r_[f[:-1],-float(backup),-float(interrupted),-float(not self.primary.standing),
                   min(15,up),min(25,down),min(4,len(near)),e['quality'],-f[-1],f[-1]]
        out=dict(bottom_s=at,emitted_s=t,quality=float(e['quality']),backup=backup,interrupted=interrupted)
        if self.model is None:return dict(out,features={TASK:feat})
        m=self.model
        score=float(prob(feat[m['indices']],m,self.view))
        suppressed=bool(feat[-1]>m['max_gap'])
        weak=backup or interrupted or suppressed or e['quality']<.43 or abs(score-m['threshold'])<.08
        result=dict(score=score,threshold=m['threshold'],hit=bool(score>=m['threshold'] and not suppressed),
                    confidence='低' if weak else '中',suppressed=suppressed)
        return dict(out,shadow_only=True,results={TASK:result},suppressed=suppressed)

class PrimaryOnly(RescueDepth):
    scheme='primary'
    filename='primary_weights.json'

class SharedOnly(RescueDepth):
    scheme='shared'
    filename='shared_weights.json'

FACTORIES={'rescue':RescueDepth,'shared':SharedOnly,'primary':PrimaryOnly}
