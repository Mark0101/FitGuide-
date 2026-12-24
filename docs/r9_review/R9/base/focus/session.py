"""Causal station replay and local ONNX inference share this exact identity and feedback path."""
from pathlib import Path
from collections import Counter
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from detector import (detect,split,nearby,options,proposal,crop_det,np,pose_ok,clothes,
                      BODY,VerifiedStation,center)
from runtime import Feedback
from target import point_seed
from station import feet

METHODS=('base','weak','crop','cascade')

class StationSession:
    def __init__(self,view,method='crop'):
        if method not in METHODS:raise ValueError('Invalid method')
        self.view=view
        self.method=method
        self.reset()
    def reset(self):
        self.selector=VerifiedStation()
        self.fb=Feedback(self.view)
        self.last_strong=None
        self.box=None
        self.source=None
        self.stats=Counter()
        self.last_pose=None
        self.low_until=-1.
    @property
    def state(self):return self.selector.state
    @property
    def reason(self):return None
    def safe(self,candidate):
        box,color,p,score=candidate
        tr=self.selector
        foot=feet(p)
        if not pose_ok(p) or np.median(p[BODY,2])<.38 or min(p[11:13,2])<.20:return False
        if foot is None or np.linalg.norm(foot-tr.position)>.19*tr.height:return False
        if not np.isfinite(color).all() or tr.similarity(color)<.66:return False
        delta=np.median(np.linalg.norm(self.last_pose[BODY,:2]-p[BODY,:2],axis=1))
        return delta<.27*tr.height and abs(center(box)[0]-tr.position[0])<.30*tr.height
    def fallback(self,t,b,get):
        tr=self.selector
        if (self.method=='base' or self.last_strong is None or tr.state not in ('locked','missing')
            or tr.quarantine or self.last_pose is None or not 0<t-self.last_strong<=.800001
            or not 0<t-tr.time<=.28 or nearby(tr,b)):return None,None
        for name in (('weak','crop') if self.method=='cascade' else (self.method,)):
            self.stats[name+'_queries']+=1
            q=get(name)
            if q is None:continue
            if q is False:
                self.stats['conflicts']+=1
                return None,None
            self.stats[name+'_poses']+=1
            if self.safe(q):return name,q
            self.stats[name+'_rejected']+=1
            return None,None
        return None,None
    def observe(self,t,b,c,poses,valid,get,seed=None):
        if not np.isfinite(t):raise ValueError('Bad time')
        tr=self.selector
        self.box=None
        self.source=None
        if seed is not None:
            if tr.state!='unselected' or not valid(seed):raise ValueError('Need a new, clear subject')
            tr.start(t,b,c,seed,poses[seed])
            j=seed
        elif tr.state in ('expired','unselected'):return []
        else:
            src,q=self.fallback(t,b,get)
            if q is None:
                j=tr.step(t,b,c,valid,poses)
            else:
                box,color,p,score=q
                # The alternate view can support continuity, never refresh identity templates.
                memo=tr.memory
                history=tr.trusted.copy()
                j=tr.step(t,box[None],color[None],lambda k:True,[p])
                if tr.state!='expired':
                    tr.memory=memo
                    tr.trusted=history
                if j>=0:
                    self.source=src
                    b,poses=box[None],[p]
                    self.low_until=t+.60
        if j>=0:
            if self.source is None:
                self.source='direct'
                self.last_strong=t
            self.last_pose=poses[j].copy()
            self.box=b[j].copy()
            self.stats[self.source]+=1
        else:
            self.stats[tr.state]+=1
            if tr.state!='missing':self.last_pose=None
        events=self.fb.update(t,poses[j] if j>=0 else None,tr.generation,tr.state not in ('locked','missing'))
        return self.tag(t,events)
    def tag(self,t,events):
        for event in events:
            if t<=self.low_until:
                event['supplemented']=True
                if 'confidence' in event:event['confidence']='低'
                for part in event.get('results',{}).values():part['confidence']='低'
            event['source']=self.source
        return events
    def finish(self):
        return self.tag(self.fb.last,self.fb.finish()) if self.state=='locked' and self.fb.last is not None else []

class CameraSession(StationSession):
    def __init__(self,net,view,method='crop'):
        self.net=net
        super().__init__(view,method)
    def step(self,t,bgr,point=None):
        if point is not None:self.reset()
        if point is None and self.state in ('expired','unselected'):return []
        strong,weak=split(detect(self.net,bgr),bgr.shape[0])
        colors=np.array([clothes(bgr,b) for b in strong],dtype='f').reshape(-1,256)
        p={}
        def valid(j):
            if j not in p:p[j]=self.net.estimate(bgr,[strong[j]])[0][0]
            return pose_ok(p[j])
        def get(name):
            d=weak if name=='weak' else crop_det(self.net,bgr,self.selector)
            return proposal(self.net,bgr,options(self.selector,d,bgr.shape[0]))
        seed=None
        if point is not None:
            q=np.asarray(point,dtype=float)
            if q.shape!=(2,) or not np.isfinite(q).all() or np.any((q<0)|(q>1)):raise ValueError('Invalid point')
            seed=point_seed(strong,q*np.array(bgr.shape[1::-1]))
            if seed is None or not valid(seed):raise ValueError('Click a single clearly visible person')
        return self.observe(t,strong,colors,p,valid,get,seed)
