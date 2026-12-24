"""Causal squat-depth research head. All inputs describe one selected target."""
from pathlib import Path
import json, math, sys
import numpy as np
ROOT=Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path: sys.path.insert(0,str(ROOT.parent))
from squat_live import frame, vector, prob

TASK='shallow_depth'

def sample(pose):
    v=frame(pose)
    if v is None: return None
    # Left/right observations independently describe the projected leg chains.
    s,h,k,a=np.asarray(pose,dtype=float)[[5,6,11,12,13,14,15,16],:2].reshape(4,2,2)
    thigh=k-h
    shin=a-k
    torso=h-s
    lengths=lambda x: np.maximum(np.linalg.norm(x,axis=-1),4)
    ratio=thigh[:,1]/lengths(shin)
    theta=np.degrees(np.arctan2(abs(thigh[:,0]),thigh[:,1]))
    tibia=np.degrees(np.arctan2(abs(shin[:,0]),shin[:,1]))
    height=(a-h)[:,1]
    return np.r_[v,ratio,theta,tibia,height,thigh[:,1],lengths(shin),lengths(torso),
                 (a-s)[:,1],lengths(thigh)]

def describe(rows,standing,peak):
    at=rows[peak][0]
    samples=[x for t,x in rows if abs(t-at)<=.27]
    v=.72*rows[peak][1]+.28*np.mean(samples,axis=0)
    _,f,q=vector([(t,x[:16]) for t,x in rows],[x[:16] for x in standing])
    base=f[TASK]
    if standing:
        zero=np.median(standing,axis=0)
        leg=np.maximum(zero[22:24],6)
        thigh=np.maximum(zero[24:26],.25*leg)
        body=np.maximum(zero[30:32],leg)
    else:
        leg=np.maximum(v[26:28]*2,8)
        thigh=.5*leg
        body=leg+v[28:30]
    cos=v[24:26]/thigh
    hip=v[22:24]/leg
    shoulder=v[30:32]/body
    # Ratios and angles are oriented so larger numbers imply less flexion.
    out=[v[6],v[7],-v[0],v[3],v[4],v[5],v[10]/v[13],
         np.min(v[16:18]),np.mean(v[16:18]),-np.max(v[18:20]),
         -np.mean(v[18:20]+v[20:22]),np.min(cos),np.mean(cos),np.max(cos),
         np.min(hip),np.mean(hip),np.max(hip),np.min(shoulder),np.mean(shoulder),
         np.mean(v[24:26]/np.maximum(v[28:30],4)),
         np.mean((v[22:24]-v[26:28])/thigh),
         np.mean(v[24:26]/np.maximum(v[32:34],4))]
    # Depth relative to the start of this same repetition; past history only.
    cycle=np.asarray([x for t,x in rows if t<=at])
    top=cycle[np.argmin(cycle[:,0])]
    decline=top[10]-v[10]
    drop=top[12]-v[12]
    # The event can straddle a gap near the bottom. Flag both flanks.
    spans=[b-a for (a,_),(b,_) in zip(rows,rows[1:]) if a<=at+.22 and b>=at-.22]
    nearest_gap=max(spans,default=1/7.5)
    out.extend([v[3]-top[3],v[4]-top[4],top[0]-v[0],-decline/v[13],
                -drop/v[13],-decline/np.mean(leg),-drop/np.mean(body),
                (v[11]-top[11])/np.mean(thigh),
                float(np.mean(cycle[:,0])*-1),
                float(np.mean(cycle[:,6])),
                -abs(v[0]-top[0])/(1+abs(v[1]-top[1])),
                v[6]-top[6],nearest_gap])
    return at,np.asarray(base+out,dtype=float),min(q,float(v[15]))

def score(x,model,view):
    raw=np.asarray(x)
    p=prob(raw[...,model['indices']],model,view)
    return np.where(raw[...,-1]>model.get('max_gap',1.),0.,p)

class DepthLive:
    """One instance per active target, single camera, ~7.5 Hz, COCO17 pixels."""
    def __init__(self,view,weights=None,*,config=None):
        self.view=view
        if config is None:
            weights=Path(weights) if weights else ROOT/'depth_weights.json'
            state=json.loads(weights.read_text(encoding='utf8'))
            self.config=state['detection']
            self.model=state['model']
        else:
            self.config=config
            self.model=None
        self.reset()

    def reset(self):
        self.identity=None
        self.prev=self.seen=None
        self.standing=[]
        self.rows=[]
        self.last_bottom=-1e6
        self.low=1e3
        self.active=False
        self.phase='waiting'

    def push(self,t,pose,track_id):
        return self.consume(float(t),sample(pose),track_id)

    def consume(self,t,x,track_id):
        if not math.isfinite(t): raise ValueError('Need a finite timestamp')
        if self.view not in ('side','diagonal') or track_id is None:
            self.reset()
            self.phase='unsupported'
            return None
        if self.identity!=track_id or (self.prev is not None and (t<=self.prev or t-self.prev>.55)):
            self.reset()
            self.identity=track_id
        self.prev=t
        if x is None:
            self.phase='uncertain'
            return None
        if self.seen is not None and t-self.seen>.55:
            self.reset()
            self.identity=track_id
            self.prev=t
        self.seen=t
        if x[0]<16 and x[3]>148 and x[1]<28 and x[10]>0:
            self.standing=(self.standing+[x])[-16:]
        c=self.config
        # Combine inclination, knee flexion and relative vertical leg extension.
        a=.53*x[0]+.27*.75*(180-x[3])+.20*122*(1-x[5])
        if not self.active:
            # A running trough supports incomplete returns between repetitions.
            if a<self.low or not self.rows:
                self.rows=[(t,x)]
                self.low=a
            else:
                self.rows=(self.rows+[(t,x)])[-5:]
            self.phase='standing' if a<14 else 'return'
            if a<c['onset'] or (a-self.low<c['rise'] and not (self.last_bottom<-1e5 and a>=26)):
                return None
            self.active=True
            self.peak=len(self.rows)-1
            self.high=a
        else:
            self.rows.append((t,x))
            if a>self.high:
                self.high=a
                self.peak=len(self.rows)-1
        if t-self.rows[0][0]>7:
            self.reset()
            return None
        delta=self.high-a
        self.phase='bottom' if delta>2 else 'descent'
        if delta<max(c['fall'],min(.31*self.high,18)): return None
        rows,self.rows=self.rows,[(t,x)]
        self.low=a
        self.active=False
        self.phase='ascent'
        at=rows[self.peak][0]
        if self.high<c['peak'] or at-self.last_bottom<.74 or len(rows)<3: return None
        if sum(z[0]>=10 or z[3]<158 for _,z in rows)<2: return None
        at,features,quality=describe(rows,self.standing,self.peak)
        if quality<.32 or not np.isfinite(features).all(): return None
        self.last_bottom=at
        event=dict(bottom_s=float(at),emitted_s=float(t),quality=float(quality))
        if self.model is None:
            return dict(event,features={TASK:features})
        p=float(prob(features[self.model['indices']],self.model,self.view))
        threshold=self.model['threshold']
        suppressed=bool(features[-1]>self.model.get('max_gap',1.))
        confidence='低' if quality<.43 or abs(p-threshold)<.08 or suppressed else '中'
        result=dict(score=p,threshold=threshold,hit=bool(p>=threshold and not suppressed),confidence=confidence,
                    suppressed=suppressed)
        return dict(event,results={TASK:result},shadow_only=True,suppressed=suppressed)

class DepthR1Control(DepthLive):
    """Ablation only: keep the R2 detector and use R1 features + frozen R1 head."""
    def __init__(self,view):
        super().__init__(view)
        old=json.loads((ROOT.parent/'squat_weights.json').read_text(encoding='utf8'))
        self.model=dict(old['models'][TASK],indices=list(range(15)))
