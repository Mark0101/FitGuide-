"""Single-phone oblique geometry, shared by projected training and real-time inference.
Angle convention: 0 = side, 90 = frontal. Width ratios are visibility proxies,
not calibrated yaw degrees. No prediction is allowed to change R7 results.
"""
from pathlib import Path
import sys, json
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from transfer_features import vectors, joints
from motion import probability

TASKS=('shallow_depth','forward_lean','knee_valgus')
FEATURES={'shallow_depth':['hip_knee_y_over_shin_y','rel_hip_drop','hip_width_shin','knee_flexion_proxy'],
          'forward_lean':['trunk','trunk_minus_shin','trunk_minus_point3_thigh','trunk_minus_point5_shin','hip_width_shin','shoulder_width_torso','trunk_change'],
          'knee_valgus':['knee_over_ankle','knee_minus_ankle_over_hip','knee_over_hip','max_medial_offset','hip_width_shin','knee_width_delta']}
# The visible width gates are intentionally broad. At extreme viewing angles,
# return no result rather than infer a hidden component of movement.

def features(pose,near,ref):
    p=np.asarray(pose,float);near=np.asarray(near,bool);ref=np.asarray(ref,bool)
    v=vectors(p,p);mid,a,good=joints(p);s,h,k,ank=mid.transpose(1,0,2)
    q=a[...,2];leg=q[:,1:].min((1,2))>=.28
    sy=ank[:,1]-k[:,1];height=ank[:,1]-h[:,1];torso=np.linalg.norm(h-s,axis=1)
    hwidth=abs(a[:,1,0,0]-a[:,1,1,0]);swidth=abs(a[:,0,0,0]-a[:,0,1,0]);kwidth=abs(a[:,2,0,0]-a[:,2,1,0]);awidth=abs(a[:,3,0,0]-a[:,3,1,0])
    with np.errstate(invalid='ignore',divide='ignore'):
        hip=hwidth/sy;shoulder=swidth/torso;ratio=kwidth/awidth
        u=h-k;w=ank-k;cos=(u*w).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(w,axis=1));flex=180-np.degrees(np.arccos(np.clip(cos,-1,1)))
    d=v['shallow_depth'][:,0];ok=leg&(sy>1)&np.isfinite(d+hip+height)
    pool=np.flatnonzero(near&ok)
    if len(pool)<2:return {},{'reason':'legs_not_observed'}
    idx=pool[np.argsort(d[pool],kind='stable')[:3]]
    # Relative-height reference must come from observed frames before the bottom.
    stand=np.flatnonzero(ref&ok&(d>.60)&(height>2));out={}
    base=float(np.percentile(height[stand],80)) if len(stand)>=2 else None
    width=float(np.median(hip[idx]));sw=float(np.median(shoulder[idx])) if np.isfinite(shoulder[idx]).all() else None
    state={'hip_width_shin':width,'shoulder_width_torso':sw,'reference_frames':len(stand),'reason':'ok'}
    if base is not None:
        feat=[float(np.median(d[idx])),float(1.-np.median(height[idx])/base),width,float(np.median(flex[idx]))]
        if np.isfinite(feat).all():out['shallow_depth']=feat
    upper=(q[:,0,:].min(1)>=.25)&np.isfinite(v['forward_lean']).all(1)&np.isfinite(shoulder)
    tilt_idx=idx[upper[idx]];stand_t=stand[upper[stand]]
    # A frontal shoulder span and wide projected hips make sagittal lean ambiguous.
    if len(tilt_idx)>=2 and len(stand_t)>=2 and width<.78 and sw is not None and sw<.80:
        tilt=np.median(v['forward_lean'][tilt_idx],axis=0);baseline=np.median(v['forward_lean'][stand_t,0]);feat=[*tilt.tolist(),width,sw,float(tilt[0]-baseline)]
        if np.isfinite(feat).all():out['forward_lean']=feat
    knees=v['knee_valgus'];kidx=idx[np.isfinite(knees[idx]).all(1)];stand_k=stand[np.isfinite(ratio[stand])&(awidth[stand]>1)]
    if len(kidx)>=2 and len(stand_k)>=2 and width>=.30:
        feat=[*np.median(knees[kidx],axis=0).tolist(),width,float(np.median(ratio[kidx])-np.median(ratio[stand_k]))]
        if np.isfinite(feat).all():out['knee_valgus']=feat
    return out,state


def offline_clip(pose):
    v=vectors(pose);d=v['shallow_depth'][:,0];p=np.arange(len(d));valid=np.isfinite(d)
    if valid.sum()<5:return {},{'reason':'insufficient_poses'}
    idx=np.flatnonzero(valid);b=idx[np.argmin(np.array([np.median(d[max(0,i-1):min(len(d),i+2)][valid[max(0,i-1):min(len(d),i+2)]]) for i in idx]))]
    if b<3 or b>=len(d)-2:return {},{'reason':'no_reference_or_turn'}
    return features(pose,abs(p-b)<=2,p<b-2)


def window_features(win,bottom,now):
    # Window only contains samples at or before the emitted timestamp.
    rows=[(t,p) for t,p,_,_ in win.buf if t<=now+1e-7 and bottom-2.5<=t<=bottom+.19]
    if not rows:return {},{'reason':'empty_window'}
    t,p=zip(*rows);t=np.asarray(t);return features(np.stack(p),abs(t-bottom)<=.19,t<bottom-.22)


def predict(models,fields,state):
    out={}
    for task,m in models.items():
        if task not in fields:out[task]={'score':None,'hit':False,'status':'insufficient_view_or_motion'};continue
        z=float(probability(m,fields[task]));out[task]={'score':z,'hit':z>=m['threshold'],'status':'scored'}
    return {'shadow_only':True,'view_evidence':state,'tasks':out}


def load_models(folder):
    w=json.loads((folder/'singlephone_weights.json').read_bytes());assert w['scope']=='shadow_only' and w['production_enabled'] is False
    for task,m in w['models'].items():assert m['features']==FEATURES[task]
    return w['models']


def evaluate_event(win,event,t,models):
    bottom=event['bottom_s'];old=event['results']['shallow_depth']
    if old.get('suppressed') or event.get('provisional_history') or old.get('score') is None:
        return predict(models,{},dict(reason='R7_suppressed_or_provisional'))
    obs,reason=win.at(bottom,t,focus=False)
    if not obs:return predict(models,{},dict(reason=reason))
    fields,state=window_features(win,bottom,t);return predict(models,fields,state)
