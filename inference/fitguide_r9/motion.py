"""Causal, per-track features. Never touches reference times or filenames."""
from pathlib import Path
from functools import lru_cache
from collections import deque
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'base'))
from squat_live import frame
TASKS=('shallow_depth','forward_lean')

@lru_cache(maxsize=1)
def lifter():
    from focus63 import target,student,biomech
    with np.load(ROOT/'focus63/focus.npz',allow_pickle=False) as f:
        return target,student,biomech,{k:f[k] for k in ('w1','b1','w2','b2','w3','b3','mean')}

def lifted(ts,poses,bottom):
    # Studio works at 20 Hz. Interpolate only within already observed data;
    # no sample after the real alert timestamp is visible to the network.
    target,student,bio,model=lifter()
    grid=ts[-1]-np.arange(int((ts[-1]-ts[0])*20+1e-6)+1)[::-1]/20
    xy=np.column_stack([np.interp(grid,ts,y) for y in poses.reshape(len(ts),-1).T]).reshape(-1,17,3)
    tr=dict(meas=xy,idx=np.arange(len(grid)),q=np.ones(len(grid)))
    try: pre=target.prepare(tr)
    except ValueError:return None
    p=student.lift(pre,model)
    x,w=bio.signals(p,pre['conf']);near=abs(grid-bottom)<=.16
    def avg(cols):
        a,b=x[near,cols],w[near,cols]
        if b.sum()<1e-4:raise ValueError('missing 3D chain')
        return float(np.degrees((a*b).sum()/b.sum()))
    try:knee,hip=avg(slice(2,4)),avg(slice(6,8))
    except ValueError:return None
    shoulder=p[:,5:7].mean(1);pelvis=p[:,11:13].mean(1);k=p[:,13:15].mean(1);a=p[:,15:17].mean(1)
    def tilt(v):return np.degrees(np.arctan2(np.linalg.norm(v[:,[0,2]],axis=1),v[:,1]))
    trunk=tilt(pelvis-shoulder);thigh=tilt(k-pelvis);shin=tilt(a-k)
    base=trunk[grid<bottom-.35];rel=np.median(trunk[near])-(np.percentile(base,20) if len(base) else trunk[0])
    v=np.array([-knee,-hip,-np.median(thigh[near]),np.median((k-pelvis)[near,1]),np.median((a-pelvis)[near,1]),np.median(trunk[near]),rel,np.median((trunk-shin)[near]),np.median((trunk-.3*thigh)[near])],float)
    return v if np.isfinite(v).all() else None

class Window:
    def __init__(self):self.reset()
    def reset(self):
        self.buf=deque(maxlen=96);self.token=None;self.last=None
    def push(self,t,pose,token,strong,state):
        if not np.isfinite(t):self.reset();raise ValueError('invalid time')
        if self.token!=token or self.last is not None and not 0<t-self.last<=.28 or state not in ('missing','locked'):
            self.reset()
        if state!='locked' or pose is None or token is None:return
        x=frame(pose)
        if x is None:return
        self.last=t;self.token=token
        self.buf.append((t,pose.copy(),bool(strong),x))
        while self.buf and t-self.buf[0][0]>3.:self.buf.popleft()
    def at(self,bottom,now,*,focus=True):
        rows=[row for row in self.buf if bottom-1.7<=row[0]<=now+1.e-7]
        if not rows or not np.isfinite([bottom,now]).all() or bottom>=now:return None,'invalid_time'
        ts,poses,strong,x=map(np.stack,zip(*rows));dt=ts-bottom
        near=(abs(dt)<=.4+1.e-6); direct=near&strong
        if not direct.any() or min(abs(dt[direct]))>.205:return None,'no_direct_anchor'
        if near.sum()<3 or not (dt<-.045).any() or not (dt>.045).any():return None,'partial_turn'
        if not np.any(direct & (dt<=.055)) or not np.any(direct & (dt>=-.055)):return None,'one_sided_support'
        # One strong observation at the bottom and supporting motion on both sides;
        # an isolated ascent after reacquisition cannot count as a fresh squat.
        axis=.50*x[:,0]+.30*(180-x[:,3])+.20*x[:,1]
        center=abs(dt)<=.19;pre=(dt<-.045)&(dt>=-.85);post=(dt>.045)&(dt<=.6)
        if not center.any() or not pre.any() or not post.any():return None,'incomplete'
        peak=axis[center].max()
        if peak-axis[pre].min()<3 or peak-axis[post].min()<3:return None,'turn_unconfirmed'
        idx=np.flatnonzero(center);idx=idx[np.argsort(axis[idx])[-3:]]
        v=np.average(x[idx],axis=0,weights=x[idx,15].clip(.1,1))
        stand=x[(dt<-.22)&(x[:,3]>145)&(x[:,0]<20)]
        base=np.median(stand,axis=0) if len(stand) else None
        leg=base[10] if base is not None else 2*v[13]
        neutral=base[1] if base is not None else 5.
        depth=[-v[0],v[3],v[5],v[6],v[10]/max(leg,1),v[11]/max(leg,1)]
        tilt=[v[1],v[1]-neutral,v[1]-v[2],v[1]-.3*v[0],np.max(x[center,1]),np.mean(x[post,1]-.5*x[post,0])-np.mean(x[pre,1]-.5*x[pre,0])]
        g=lifted(ts,poses,bottom) if focus else None
        fields={'geom':dict(zip(TASKS,(depth,tilt)))}
        if g is not None:fields['focus']={TASKS[0]:depth+g[:5].tolist(),TASKS[1]:tilt+g[5:].tolist()}
        return fields,'supported'

def probability(model,x):
    a=np.asarray(x,float);v=(a-model['mean'])/model['scale']
    return 1./(1.+np.exp(-np.clip(v.clip(-4,4)@model['coef']+model['bias'],-32,32)))
