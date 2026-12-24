"""Nominal single-phone camera view classifier and positioning guidance.
View names are from the recorded camera labels, not physical yaw measurements.
"""
import json,sys
from pathlib import Path
from collections import deque
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from motion import probability
VIEWS=('side','diagonal','front')
NAMES=('hip_width_shin','shoulder_width_torso','hip_width_leg','shoulder_width_leg')
MESSAGES={'side':'侧面可见：请向身体斜前方移动手机，避免双膝重叠。',
          'front':'正面可见：请向身体斜前方移动手机，以观察躯干前倾。',
          'diagonal':'斜侧面可见：保持全身入镜、手机固定。',
          'unknown':'视角证据不足，请保持全身入镜并稍停。'}

def frame_features(p):
    p=np.asarray(p,dtype=float)
    if p.shape!=(17,3) or not np.isfinite(p[[5,6,11,12,13,14,15,16]]).all():return None
    a=p[[5,6,11,12,13,14,15,16]].reshape(4,2,3)
    if a[...,2].min()<.28:return None
    s,h,k,ank=a[...,:2].mean(1);sh=np.linalg.norm(ank-k);leg=np.linalg.norm(ank-h);tr=np.linalg.norm(h-s)
    if min(sh,leg,tr)<4:return None
    # Restrict calibration to near standing; do not confuse squat depth with view.
    if (k[1]-h[1])/(ank[1]-k[1]+1e-9)<.60 or (ank[1]-k[1])<.50*sh or (h[1]-s[1])<.65*tr:return None
    hip=abs(a[1,0,0]-a[1,1,0]);shoulder=abs(a[0,0,0]-a[0,1,0]);x=[hip/sh,shoulder/tr,hip/leg,shoulder/leg]
    return x if np.isfinite(x).all() and max(x)<2 else None

def classify(x,w):
    scores={k:float(probability(w['models'][k],x)) for k in VIEWS};rank=sorted(scores,key=scores.get,reverse=True)
    view=rank[0] if scores[rank[0]]>=w['min_score'] and scores[rank[0]]-scores[rank[1]]>=w['min_margin'] else 'unknown'
    return dict(view=view,scores=scores,guidance=MESSAGES[view])

class Router:
    def __init__(self,w):self.w=w;self.reset()
    def reset(self):self.buf=deque(maxlen=15);self.token=None;self.last=None;self.last_result=None;self.last_view_time=None
    def push(self,t,pose,token):
        if pose is None or token is None or not np.isfinite(t):self.reset();return dict(view='unknown',guidance=MESSAGES['unknown'])
        if token!=self.token or self.last is not None and not 0<t-self.last<=.28:self.reset()
        self.token=token;self.last=t;f=frame_features(pose)
        if f is not None:self.buf.append((t,f))
        while self.buf and t-self.buf[0][0]>1.1:self.buf.popleft()
        if f is not None and len(self.buf)>=4 and self.buf[-1][0]-self.buf[0][0]>=.30:
            self.last_result=classify(np.median([x[1] for x in self.buf],axis=0),self.w);self.last_view_time=t
        if self.last_result is not None and t-self.last_view_time<=4.:return dict(self.last_result,age_s=float(t-self.last_view_time))
        return dict(view='unknown',guidance=MESSAGES['unknown'])

def load_router(folder):
    w=json.loads((folder/'phone_view_weights.json').read_bytes());assert w['features']==list(NAMES);return w
