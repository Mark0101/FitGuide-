"""Optional causal veto for non-squat movements; uses no future samples or annotations."""
from pathlib import Path
import numpy as np
import json
HERE=Path(__file__).resolve().parent

def observation(pose):
    p=np.asarray(pose,dtype=float)
    if p.shape!=(17,3) or not np.isfinite(p).all():return
    if p[[5,6,11,12,13,14,15,16],2].mean()<.30: return
    parts=p[5:17,:2].reshape(6,2,2)
    s,e,w,h,k,a=parts.mean(1)
    norm=lambda v:np.maximum(np.linalg.norm(v,axis=-1),1e-4)
    body=norm(s-h)+norm(h-k)+norm(k-a)
    if body<20 or a[1]<=h[1]:return
    def cos(u,v):return np.dot(u,v)/(norm(u)*norm(v))
    def down(v):return v[1]/norm(v)
    legs=norm(k-a)+norm(h-k)
    f=[down(k-h),down(h-s),down(a-k),cos(h-k,a-k),cos(s-h,k-h),
       (a[1]-h[1])/legs,(k[1]-h[1])/legs,(a[1]-s[1])/body,
       norm(h-k)/body,norm(k-a)/body,norm(h-s)/body]
    for x in (s,e,w,h,k):
        f.extend([(x[1]-h[1])/body,norm(x-a)/body,abs(x[0]-a[0])/body])
    f.extend(np.abs(parts[:,0,1]-parts[:,1,1])/body)
    f.extend(norm(parts[:,0]-parts[:,1])/body)
    for j,l in [(0,3),(3,4),(4,5)]:
        d=parts[l]-parts[j]
        f.extend([np.min(d[:,1]/norm(d)),np.max(d[:,1]/norm(d))])
    return np.asarray(f)

def probability(x,m):
    z=((x-m['center'])/m['scale']).clip(-4,4)
    return 1/(1+np.exp(-np.clip(z@m['w']+m['b'],-40,40)))

class Gate:
    def __init__(self,weights=None,*,extract=False):
        self.m=None if extract else json.loads(Path(weights or HERE/'gate.json').read_text(encoding='utf8'))
        self.buf=[]
        self.target=None
        self.last=None
    def update(self,t,pose,identity):
        if identity is None or not np.isfinite(t):
            self.target=None
            self.last=None
            self.buf=[]
            return
        if self.target!=identity or self.last is not None and not 0<t-self.last<=.55:
            self.buf=[]
        self.target=identity
        self.last=t
        v=observation(pose)
        self.buf=[(s,x) for s,x in self.buf if t-s<=3.]
        if v is not None:self.buf.append((t,v))
    def features(self,bottom):
        if self.last is None or bottom>self.last+1e-6:return
        src=[(t,x) for t,x in self.buf if -.8<=t-bottom<=.29]
        if len(src)<2:return
        key=min(src,key=lambda p:abs(p[0]-bottom))
        if abs(key[0]-bottom)>.29:return
        a=np.array([x for _,x in src])
        return np.r_[key[1],a.mean(0),a.min(0),a.max(0),a.std(0)]
    def tag(self,event):
        x=None if self.last is None or self.last>event['emitted_s']+1e-6 else self.features(event['bottom_s'])
        p=float(probability(x,self.m)) if x is not None else None
        return dict(event,squat_support=p,accept_squat=bool(p is not None and p>=self.m['threshold']))
