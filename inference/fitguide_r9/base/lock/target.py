"""Short-lived single-camera target lock. All motion times are in seconds."""
import numpy as np

def overlap(box,boxes):
    inter=np.maximum(0,np.minimum(box[2:],boxes[:,2:])-np.maximum(box[:2],boxes[:,:2])).prod(1)
    return inter/np.maximum(1,np.prod(box[2:]-box[:2])+np.prod(boxes[:,2:]-boxes[:,:2],1)-inter)

def center(b):
    return .5*(b[...,:2]+b[...,2:])

def point_seed(boxes,point):
    """Require one unambiguous hit. Aim at the center of the torso."""
    p=np.asarray(point,dtype=float)
    if p.shape!=(2,) or not np.isfinite(p).all():raise ValueError('invalid point')
    keep=np.flatnonzero(((boxes[:,:2]<=p)&(p<=boxes[:,2:])).all(1))
    return int(keep[0]) if len(keep)==1 else None

class Baseline:
    """Reproduce R3's candidate selector after the same initialization."""
    def __init__(self,dims,auto=True):
        self.dims=np.asarray(dims)
        self.auto=auto
        self.misses=0
        self.dead=False
    def start(self,t,boxes,colors,j):
        self.box=boxes[j].copy()
    def step(self,t,boxes,colors,valid):
        if self.dead:return -1
        if len(boxes):
            if self.misses>=5:
                score=np.prod(boxes[:,2:]-boxes[:,:2],1)/(1+5*np.linalg.norm(center(boxes)/self.dims-.5,axis=1))
                ratio=.78;bound=0.
            else:
                score=overlap(self.box,boxes)
                ratio=.80;bound=.2
            j=int(score.argmax())
            if score[j]>=bound and (len(boxes)==1 or np.sort(score)[-2]<=ratio*score[j]) and valid(j):
                self.misses=0
                self.box=boxes[j].copy()
                return j
        self.misses+=1
        if not self.auto and self.misses>=5:self.dead=True
        return -1

class Lock:
    def __init__(self,appearance=True):
        self.appearance=appearance
        self.state='unselected'
    def start(self,t,boxes,colors,j):
        self.box=np.asarray(boxes[j],float).copy()
        self.first=colors[j].copy()
        self.recent=self.first.copy()
        self.rivals=np.delete(boxes,j,0)
        self.v=np.zeros(2)
        self.time=self.last=float(t)
        self.proposal=None
        self.state='locked'
    def withhold(self,state):
        self.state=state
        if state!='confirming':self.proposal=None
        if state=='expired':
            self.first=self.recent=self.rivals=None
        return -1
    def step(self,t,boxes,colors,valid):
        if self.state in ('unselected','expired'):return -1
        dt=t-self.time
        if not np.isfinite(t) or t<=self.last or dt>1.20:
            return self.withhold('expired')
        self.last=t
        if not len(boxes):return self.withhold('missing')
        size=np.maximum(1,self.box[2:]-self.box[:2])
        h=size[1]
        delta=self.v*min(dt,.55)
        predicted=self.box+np.tile(delta,2)
        move=center(boxes)-center(self.box)
        err=np.linalg.norm(move-delta,axis=1)/h
        change=np.abs(np.log(np.maximum(1,boxes[:,3]-boxes[:,1])/h))
        iou=overlap(predicted,boxes)
        radius=.12+.72*min(dt,.60)
        cost=.50*(1-iou)+.28*err/radius+.28*change
        ok=(err<radius*1.6)&(change<.52+.20*dt)
        if self.appearance:
            # Reject strong appearance changes, update the short-term anchor only in isolation.
            d0=np.clip(1-colors@self.first/2,0.,1.)
            ds=np.clip(1-colors@self.recent/2,0.,1.)
            look=.4*d0+.6*ds
            cost+=.85*look
            ok &= (look<(.48 if dt<.30 else .34))&(d0<.66)
            if len(self.rivals) and dt<=.32:
                competing=np.max([overlap(b,boxes) for b in self.rivals],axis=0)
                cost+=.34*np.maximum(0,competing-iou)
                ok &= ~((competing>iou+.28)&(look>.20))
        cost=np.where(ok,cost,np.inf)
        j=int(cost.argmin())
        if not ok[j] or cost[j]>(.85 if self.appearance else .71):return self.withhold('uncertain')
        gap=np.partition(cost,1)[1]-cost[j] if len(cost)>1 else np.inf
        if gap<.10:return self.withhold('ambiguous')
        if not valid(j):return self.withhold('low_pose')
        if dt>.31 or self.state in ('ambiguous','uncertain','confirming'):
            if self.proposal is None or t-self.proposal[0]>.25 or overlap(self.proposal[1],boxes)[j]<.30:
                self.proposal=(t,boxes[j].copy())
                return self.withhold('confirming')
        other=np.delete(boxes,j,0)
        isolated=not len(other) or overlap(boxes[j],other).max()<.18
        if self.appearance and isolated and gap>.22 and ds[j]<.25 and dt<.30:
            new=(.85*self.recent+.15*colors[j]).reshape(2,-1)
            self.recent=(new/np.maximum(np.linalg.norm(new,axis=1,keepdims=True),1e-6)).ravel()
        velocity=move[j]/dt
        speed=np.linalg.norm(velocity)
        velocity*=min(1.,2.*h/max(1.,speed))
        self.v=.44*self.v+.56*velocity if dt<.35 else np.zeros(2)
        self.box=boxes[j].astype(float)
        self.rivals=other
        self.time=t
        self.proposal=None
        self.state='locked'
        return j
