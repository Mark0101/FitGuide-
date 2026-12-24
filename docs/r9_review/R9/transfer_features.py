"""Geometry shared by training and shadow inference. x,y in pixels, y down. No subject IDs."""
import numpy as np
LABELS={'shallow_depth':'insufficient_depth','forward_lean':'forward_lean','knee_valgus':'knee_valgus'}
NAMES={'shallow_depth':['knee_hip_over_shin_y'],
       'forward_lean':['trunk','trunk_minus_shin','trunk_minus_0.3_thigh','trunk_minus_0.5_shin'],
       'knee_valgus':['knee_over_ankle','knee_minus_ankle_over_hip','knee_over_hip','max_medial_offset']}

def joints(p):
    a=np.asarray(p,dtype=float)[:,[5,6,11,12,13,14,15,16]].reshape(-1,4,2,3)
    q=a[...,2].clip(0.,1.)
    weights=np.square(q.mean(1).clip(.02,1))
    mid=(a[...,:2]*weights[:,None,:,None]).sum(2)/weights.sum(1)[:,None,None]
    mask=np.isfinite(a).all(axis=(1,2,3))&(q.max(2).min(1)>=.25)&(q.mean((1,2))>=.30)
    return mid,a,mask

def vectors(side,front=None):
    mid,body,good=joints(side);s,h,k,a=mid.transpose(1,0,2)
    leg_ok=np.isfinite(body[:,1:]).all((1,2,3))&(body[:,1:,:,2].max(2).min(1)>=.28)
    trunk,thigh,shin=h-s,k-h,a-k
    ty,fy,sy=trunk[:,1],thigh[:,1],shin[:,1]
    valid=good&(sy>1)&(ty>1)&(ty>.13*sy)&(ty<4*sy)&(fy> -1.25*sy)&(fy<2.1*sy)
    def tilt(v):return np.degrees(np.arctan2(abs(v[:,0]),v[:,1]))
    t,f,b=map(tilt,(trunk,thigh,shin))
    def use(x,ok):return np.where(ok[:,None],np.stack(x,1),np.nan)
    with np.errstate(invalid='ignore',divide='ignore'):
        out={'shallow_depth':use([fy/sy],leg_ok&(sy>1)&(fy> -1.25*sy)&(fy<2.1*sy)),
             'forward_lean':use([t,t-b,t-.3*f,t-.5*b],valid)}
        if front is not None:
            _,xy,ok=joints(front);w=xy[:,:,0,0]-xy[:,:,1,0];sign=np.sign(w[:,1]);_,hip,knee,ank=(w*sign[:,None]).T
            off=(xy[:,3,:,0]-xy[:,2,:,0])*sign[:,None]*[1,-1]
            ok = np.isfinite(xy[:,1:]).all((1,2,3))&(hip>1)&(ank>.35*hip)&(ank<4*hip)&(xy[:,1:,:,2].min((1,2))>.35)
            out['knee_valgus']=use([knee/ank,(knee-ank)/hip,knee/hip,off.max(1)/hip],ok)
    return out

def at_bottom(v,near):
    # Vertical thigh-to-shin ratio identifies the low point, even if x and y have different scales.
    d=v['shallow_depth'][:,0];pool=np.flatnonzero(near&np.isfinite(d))
    if len(pool)<2:return {}
    idx=pool[np.argsort(d[pool],kind='stable')[:3]];out={}
    for task,features in v.items():
        rows=features[idx];rows=rows[np.isfinite(rows).all(1)]
        if len(rows)>=2:out[task]=np.median(rows,axis=0).tolist()
    return out

def clip_features(side,front=None):
    # Author-provided segments: localise the bottom offline; this is NOT an end-to-end video test.
    v=vectors(side,front);d=v['shallow_depth'][:,0];q=np.flatnonzero(np.isfinite(d))
    if len(q)<5:return {},'missing'
    mid=np.arange(1,len(d)-1);curves=np.stack([d[:-2],d[1:-1],d[2:]],1)
    ok=np.isfinite(curves).all(1)
    if not ok.any():return {},'fragmented'
    peak=mid[ok][np.argmin(np.median(curves[ok],axis=1))]
    if peak<2 or peak>=len(d)-2:return {},'edge'
    fields=at_bottom(v,abs(np.arange(len(d))-peak)<=2)
    return fields,'ok' if fields else 'missing'

def from_window(win,bottom,now):
    rows=[(t,p) for t,p,_,_ in win.buf if t<=now+1e-7 and abs(t-bottom)<=.19]
    if len(rows)<2:return {}
    return at_bottom(vectors(np.stack([p for _,p in rows])),np.ones(len(rows),bool))
