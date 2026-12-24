"""Additional single-camera direction evidence; clip labels are training targets only."""
from pathlib import Path
import json
from collections import deque
from view_routing import VIEWS,NAMES,frame_features,classify,load_router,Router,np
ROOT=Path(__file__).resolve().parent
KEYS=list(NAMES)+['shoulder_square','hip_square','ankle_height','knee_height','hip_skew',
                 'shoulder_skew','ankle_width','knee_width','ankle_hip_shift','head_axis']

def feature(p):
    b=frame_features(p)
    if b is None:return None
    q=np.asarray(p,float)
    a=q[[5,6,11,12,13,14,15,16],:2].reshape(4,2,2)
    s,h,k,f=a.mean(1);leg=max(1,np.linalg.norm(f-h));tr=max(1,np.linalg.norm(s-h))
    sw,hw,kw,fw=np.abs(a[:,0]-a[:,1])/leg
    head=abs(q[0,0]-s[0])/tr if np.isfinite(q[0]).all() and q[0,2]>.27 else 0.
    vals=[*b,b[1]**2,b[0]**2,fw[1],kw[1],hw[1],sw[1],fw[0],kw[0],abs(f[0]-h[0])/leg,head]
    return vals if np.isfinite(vals).all() else None

def load9(path=None):
    w=json.loads(Path(path or ROOT/'study9/view_weights.json').read_bytes())
    if w['features']!=KEYS or w['production_enabled'] is not False:raise ValueError('Wrong view model')
    return w

class View9:
    def __init__(self,w):
        self.w=w;self.reset()
    def reset(self):
        self.token=self.last=self.stamp=None;self.place='unknown';self.buf=deque(maxlen=15)
    def push(self,t,pose,token,state):
        if state in ('expired','unselected') or token is None:self.reset();return 'unknown'
        if token != self.token or (self.last is not None and t <= self.last):
            self.reset()
        if pose is None or self.token!=token or self.last is None or not 0<t-self.last<=.28:
            self.buf.clear()
        self.last=t;self.token=token
        if pose is not None:
            f=feature(pose)
            if f is not None:
                self.buf.append((t,f))
                while self.buf and t-self.buf[0][0]>1.1:self.buf.popleft()
                if len(self.buf)>=4 and t-self.buf[0][0]>=.30:
                    r=classify(np.median([v for _,v in self.buf],0),self.w)
                    if r['view']!='unknown':self.stamp=t;self.place=r['view']
        if self.stamp is None or not 0<=t-self.stamp<=5.:self.place='unknown'
        return self.place
