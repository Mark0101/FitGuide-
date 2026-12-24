"""Causal forward lean scoring, only for shadow evaluation on a locked COCO17 target."""
import sys, math, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from squat_live import frame

def describe(pose):
    x=frame(pose)
    if x is None: return
    p=np.asarray(pose,dtype=float)[[5,6,11,12,13,14,15,16]].reshape(4,2,3)
    s,h,k,a=p[:,:,:2].mean(1)
    def length(x): return math.hypot(*x)
    nose=pose[0]
    head=nose[:2] if nose[2]>.27 and np.isfinite(nose).all() else s+(s-h)*.32
    return np.r_[x,h[1]-s[1],s[0]-h[0],s[0]-k[0],s[0]-a[0],k[0]-h[0],
                 length(p[0,0,:2]-p[0,1,:2]),length(p[1,0,:2]-p[1,1,:2]),
                 head[0]-h[0],head[0]-k[0],head[0]-a[0],h[1]-head[1],a[1]-head[1]]

def encode(rows,standing,mode):
    signal=np.array([r[2] for r in rows])
    i=int(signal.argmax())
    tp=rows[i][0]
    near=np.array([r[1] for r in rows if abs(r[0]-tp)<=.28])
    x=np.array([r[1] for r in rows])
    best=near[np.argsort(near[:,1])[-min(2,len(near)):]]
    v=.5*best.mean(0)+.5*near.mean(0)
    if len(standing):
        ref=np.median(np.array(standing),axis=0)
        neutral=ref[1]
        torso=max(ref[16],.7*ref[14],1.)
        shin=max(ref[13],1.)
        offset=ref[17]
        body=max(ref[12],1.)
        width=ref[21]/torso
    else:
        neutral=5.
        torso=max(v[14],1.42*v[13])
        shin=v[13]
        offset=0.
        body=torso+2*shin
        width=v[21]/torso
    direction=np.sign(v[17]-offset) or 1.
    lean=v[1]
    leanmax=near[:,1].max()
    leanrel=lean-neutral
    cos=np.clip(v[16]/torso,.05,1.)
    compression=math.degrees(math.acos(cos))
    # Relative drops use a different scale reference from the camera-plane tilt.
    adj=math.degrees(math.acos(np.clip(v[16]/torso*shin/max(v[13],1.),.05,1.)))
    hip_drop=1.-v[10]/max(body-torso,1.)
    roll=math.degrees(math.atan2(abs(v[17]-offset),max(v[16],1.)))
    yaw=math.degrees(math.atan2(abs(v[17]-offset),max(v[16],1.)*max(.48,math.sqrt(max(0.,1.-(width/.78)**2)))))
    proj=direction*v[18]/torso
    ankle=direction*v[19]/torso
    z=[lean,leanmax,leanrel,roll,yaw,compression,adj,
       lean-.35*v[0],lean-.5*v[0],lean-.7*v[2],lean-.5*neutral-.3*v[0],
       compression-.35*v[0],adj-.35*v[0],compression-30*hip_drop,adj-30*hip_drop,
       roll-.35*v[0],yaw-.35*v[0],roll-.5*v[2],proj,ankle,
       (lean+compression)*.5-.4*v[0],(lean+compression)*.5-.5*v[2],
       lean-30*hip_drop,lean-25*(1.-v[12]/body),lean-20*(1.-v[10]/max(2*v[13],1.)),
       float(np.quantile(x[:,1],.70))-neutral,leanmax-.35*v[0],v[3]-v[4],
       v[1]+.25*v[4],v[1]-.3*(180-v[3]),compression+lean-neutral,
       leanmax-lean,lean-.5*neutral,lean-.2*v[0]-.25*v[2]]
    neck_lean=math.degrees(math.atan2(abs(v[23]),max(1.,v[26])))
    early=x[:max(1,i),:]
    late=x[i:,:]
    early_lean=np.mean(early[:,1]-.5*early[:,0])
    late_lean=np.mean(late[:,1]-.5*late[:,0])
    prefix=np.mean(x[:,1]-.5*x[:,0])
    scale=np.clip((v[10]-v[11])/shin,.5,1.25)
    trunk_drop=(1.-v[16]/torso)-.4*hip_drop
    z.extend([neck_lean,neck_lean-.5*v[0],neck_lean-.5*v[2],direction*v[24]/torso,
          direction*v[25]/torso,direction*v[23]/torso,early_lean,late_lean,prefix,
          late_lean-early_lean,lean-v[0],lean-1.4*v[0],roll-.75*v[0],
          yaw-.75*v[0],lean/(v[0]+10),lean/(180.-v[3]+5),
          compression-v[0],compression-.75*v[0],lean+compression-1.3*v[0],
          lean-.6*v[0]-.3*v[2],lean+40*trunk_drop,lean+50*scale,lean+20*scale-.5*v[0],
          -.3*v[0]+leanmax-neutral,prefix-.5*neutral,neck_lean-.5*neutral-.3*v[0],
          math.degrees(math.atan2(abs(v[18]),max(1.,v[16])))*np.sign(proj),
          lean-60*hip_drop,lean+.3*v[4]-.2*v[0],leanmax-.7*v[0]])
    delta=late_lean-early_lean
    neck=neck_lean-lean
    neckbase=neck_lean-.5*v[0]
    head=np.degrees(np.arctan2(abs(x[:,23]),np.maximum(1.,x[:,26])))
    head_bias=np.mean(head-x[:,1])
    forward=head-.5*x[:,0]
    orient=math.degrees(math.atan2(abs(v[23]-v[17]),max(1.,v[26]-v[16])))
    z.extend([neck,head_bias,neckbase+delta,neckbase+.5*delta,neckbase+.5*neck,
              neckbase+neck,neckbase+neck+delta,neckbase+.5*neck+.5*delta,
              neckbase+.5*head_bias+delta,neckbase-.5*neutral+delta,
              float(forward.mean()),float(forward.max()),float(np.median(forward)),
              float(forward[i:].mean()-forward[:max(i,1)].mean()),orient,orient-lean,
              orient-.5*v[0],orient-.5*v[0]+delta,neck_lean-.35*v[0]+delta,
              neck_lean-.25*v[0]-.25*v[2]+delta,neck_lean+.5*neck-.35*v[0]+delta])
    return tp,np.asarray(z),float(near[:,15].mean())

def predict(x,m):
    raw=np.asarray(x)[...,m["columns"]]
    h=np.clip((raw-m["center"])/m["scale"],-4,4)
    return 1./(1.+np.exp(-np.clip(h@m["coef"]+m["bias"],-40,40)))

class LeanStream:
    def __init__(self,view,weights=None,*,mode=None):
        self.view=view
        self.model=None
        if mode is None:
            self.model=json.loads(Path(weights or ROOT/"lean_weights.json").read_text(encoding="utf8"))
            self.mode=self.model["mode"]
        else:
            self.mode=mode
        self.reset()

    def reset(self):
        self.rows=[]
        self.ref=[]
        self.prev=None
        self.track=None
        self.last=-1e6
        self.lock=False

    def push(self,t,pose,track_id):
        t=float(t)
        if not math.isfinite(t): raise ValueError("timestamp must be finite")
        if self.view not in ("side","diagonal") or track_id is None:
            self.reset()
            return
        if self.track!=track_id or self.prev is not None and (t<=self.prev or t-self.prev>.55):
            self.reset()
            self.track=track_id
        x=describe(pose)
        if x is None:
            if self.mode=="gap" and len(self.rows)>=3 and max(r[2] for r in self.rows)>37:
                rows=self.rows
                self.rows=[]
                self.lock=True
                if t-self.last>=.72:
                    return self.finish(t,rows,True)
            return
        self.prev=t
        if x[0]<18 and x[3]>145 and x[1]<26 and x[10]>0:
            self.ref=(self.ref+[x])[-10:]
        signal=x[0] if self.mode=="thigh" else .50*x[0]+.30*(180.-x[3])+.20*x[1]
        if self.lock:
            if signal<24: self.lock=False
            return
        if not self.rows and signal<19: return
        self.rows.append((t,x,signal))
        if t-self.rows[0][0]>6:
            self.reset()
            return
        top=max(r[2] for r in self.rows)
        if signal>max(12,top-14): return
        rows=self.rows
        self.rows=[]
        self.lock=signal>24
        if top<27 or len(rows)<3 or t-self.last<.72: return
        return self.finish(t,rows,False)

    def finish(self,t,rows,gap):
        bottom,features,q=encode(rows,self.ref,self.mode)
        if bottom>=t or q<.32: return
        self.last=t
        out=dict(bottom_s=bottom,emitted_s=t,quality=q,interrupted=gap)
        if self.model is None: return dict(out,features=features)
        p=float(predict(features,self.model))
        threshold=self.model["threshold"]
        confidence="低" if gap or q<.46 or abs(p-threshold)<.10 else "中"
        return dict(out,shadow_only=True,results={"forward_lean":dict(score=p,threshold=threshold,
                    hit=p>=threshold,confidence=confidence)})
