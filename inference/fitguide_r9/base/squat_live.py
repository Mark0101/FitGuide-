"""7.5 Hz, causal squat scoring from a single selected COCO17 person in pixels."""
from pathlib import Path
import json, math
import numpy as np
TASKS=('shallow_depth','forward_lean')

def frame(pose):
    p=np.asarray(pose,dtype=float)
    if p.shape!=(17,3): raise ValueError('COCO-17 [17,3] = pixel x, pixel y, score')
    p=p[[5,6,11,12,13,14,15,16]].reshape(4,2,3)
    if not np.isfinite(p).all(): return
    q=p[:,:,2].clip(0.,1.)
    if min(q.max(1)[:3])<.28 or q.max(1)[3]<.16 or q.mean()<.30: return
    # Same bilateral weights across all joints prevent side-switches within a limb.
    weights=np.maximum(q.mean(0),.02)**2
    s,h,k,a=((p[:,:,:2]*weights[None,:,None]).sum(1)/weights.sum())
    def norm(x): return math.hypot(*x)
    f,t,b=norm(h-k),norm(k-a),norm(s-h)
    if min(f,t,b)<4 or s[1]>=h[1] or k[1]>=a[1] or not .16<f/b<2.6 or not .2<t/b<2.6: return
    def vertical(x): return math.degrees(math.atan2(abs(x[0]),x[1]))
    def angle(x,y): return math.degrees(math.acos(max(-1.,min(1.,float(x@y)/(norm(x)*norm(y))))))
    thigh=vertical(k-h)
    lean=vertical(h-s)
    shin=vertical(a-k)
    knee=angle(h-k,a-k)
    hip=angle(s-h,k-h)
    # Evidence oriented such that larger values indicate shallower depth or greater tilt.
    return np.array([thigh,lean,shin,knee,hip,(a[1]-h[1])/(t+f),
                     (k[1]-h[1])/t,(k[1]-h[1])/b,lean-shin,knee-hip,
                     a[1]-h[1],k[1]-h[1],a[1]-s[1],t,b,q.mean()])

def vector(rows,standing):
    peak=int(np.argmax([r[1][0] for r in rows]))
    tp=rows[peak][0]
    near=np.array([x for t,x in rows if abs(t-tp)<=.275])
    best=near[near[:,0].argsort()[-min(3,len(near)):]]
    v=.65*rows[peak][1]+.35*best.mean(0)
    depth=[-v[0],v[3],v[5],v[6],v[7],v[4],-v[0]-v[2]]
    tilt=[v[1],v[8],v[9],float(near[:,1].max()),v[1]-.3*v[0]]
    # Projected leg and body heights relative to recent standing poses of this track.
    if standing:
        ref=np.median(np.array(standing),axis=0)
        leg=max(ref[10],1)
        body=max(ref[12],1)
        neutral=ref[1]
    else:
        leg=2*v[13]
        body=leg+v[14]
        neutral=5
    depth.extend([v[10]/leg,v[11]/leg,v[12]/body,v[10]/v[13],v[10]/body,
                  v[11]/body,v[12]/v[13],(v[10]-v[13])/leg])
    tilt.extend([v[1]-neutral,float(near[:,1].max())-neutral,v[1]-.5*v[0]])
    return tp,dict(zip(TASKS,[depth,tilt])),float(best[:,-1].mean())

def prob(X,model,view):
    shift=model.get('view_shift')
    raw=np.asarray(X)
    if shift is not None:
        raw=raw-np.asarray(shift)*np.expand_dims(np.asarray(view)=='diagonal',-1)
    h=np.clip((raw-model['center'])/model['scale'],-4,4)
    return 1/(1+np.exp(-np.clip(h@model['coef']+model['bias'],-40,40)))

class SquatLive:
    """Create one instance per tracked person. Never uses future samples."""
    def __init__(self,view,weights=None,*,extract_only=False,task=None):
        self.view=view
        self.models=None if extract_only else json.loads(Path(weights or Path(__file__).with_name('squat_weights.json')).read_text(encoding='utf8'))['models']
        if self.models is not None:
            if task not in TASKS:
                raise ValueError('Select shallow_depth (recovered) or forward_lean (direct)')
            self.models={task:self.models[task]}
        self.reset()

    def reset(self):
        self.rows=[]
        self.standing=[]
        self.top=None
        self.prev=None
        self.last_event=-1e6
        self.identity=None
        self.phase='waiting'
        self.armed=True

    def push(self,t,pose,track_id):
        t=float(t)
        if not math.isfinite(t): raise ValueError('timestamp must be finite')
        if self.view not in ('side','diagonal') or track_id is None:
            self.reset()
            self.phase='unsupported'
            return
        if track_id!=self.identity or (self.prev is not None and (t-self.prev>.55 or t<=self.prev)):
            self.reset()
            self.identity=track_id
        x=frame(pose)
        if x is None:
            self.phase='uncertain'
            return
        self.prev=t
        angle=x[0]
        if angle<16 and x[3]>148 and x[1]<28 and x[10]>0:
            self.standing=(self.standing+[x])[-12:]
        if not self.armed:
            self.phase='ascent'
            if angle<=22:
                self.armed=True
                self.phase='return'
            return
        if not self.rows:
            if angle<23:
                self.phase='standing'
                return
            self.top=angle
        self.rows.append((t,x))
        self.top=max(self.top,angle)
        if t-self.rows[0][0]>7:
            self.reset()
            return
        self.phase='bottom' if self.top-angle>3 else 'descent'
        if angle>max(14,self.top-19): return
        rows=self.rows
        self.rows=[]
        self.armed=angle<=22
        self.phase='ascent'
        if self.top<30 or len(rows)<3 or t-self.last_event<.7: return
        at,vec,quality=vector(rows,self.standing)
        if at==t or quality<.32: return
        self.last_event=t
        event=dict(bottom_s=at,emitted_s=t,quality=quality)
        if self.models is None:
            return dict(event,features=vec)
        scores={}
        for task,model in self.models.items():
            score=float(prob(vec[task],model,self.view))
            margin=score-model['threshold']
            # This is a quality/decision margin flag, not calibrated probability.
            conf='低' if quality<.43 or abs(margin)<.08 else '中'
            scores[task]=dict(score=score,threshold=model['threshold'],hit=margin>=0,confidence=conf)
        return dict(event,results=scores,shadow_only=True)
