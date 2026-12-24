"""One transient assigned track. Uncertain observations never reach any scoring head."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from observe import observe,pose_ok,load,cv2,np,ROOT
from reacquire import Reacquire
from station import SameBottom
from verified import VerifiedStation,ConsensusStation
from return_guard import ReturnGuard
from stance import Stance
from target import point_seed,Lock
from run_squat import Session

class Feedback:
    def __init__(self,view):
        self.view=view
        self.clear()
    def clear(self):
        self.scorer=None
        self.last=None
        self.token=None
        self.lost=False
        self.downgrade_until=-1.
    def update(self,t,pose,token,unsafe=False):
        if pose is None:
            if unsafe or self.last is None or t-self.last>.28:self.clear()
            self.lost=True
            return []
        gap=self.lost or self.token is not None and self.token!=token
        if self.last is None or token!=self.token or not 0<t-self.last<=.28:
            self.scorer=Session(None,self.view,ROOT/'quality_weights.json',True,'shared')
        if gap:self.downgrade_until=t+.6
        self.last=t
        self.token=token
        self.lost=False
        events=self.scorer.score(t,pose,token)
        return [self.tag(e,t) for e in events]
    def tag(self,e,t):
        if t<=self.downgrade_until:
            e['after_gap']=True
            if 'confidence' in e:e['confidence']='低'
            for v in e.get('results',{}).values():v['confidence']='低'
        return e
    def finish(self):
        if self.lost or self.scorer is None:return []
        e=self.scorer.finish(self.last)
        return [self.tag(e,self.last)] if e else []

class TargetSession:
    """Specify a normalized torso point on the current frame. No ID is stored across sessions."""
    def __init__(self,net,view,relock=True,station=False,*,scaled=False,guard='off',manual_return=False):
        self.net=net
        self.view=view
        self.relock=relock
        self.station=station or scaled
        self.scaled=scaled
        if guard not in ('off','history','consensus') or (guard!='off' and (not station or scaled)):
            raise ValueError('Choose --station when using an appearance guard')
        self.guard=guard
        self.manual_return=manual_return
        self.reset()
    def reset(self):
        if self.scaled:self.selector=Stance()
        elif self.station:
            self.selector={'off':SameBottom,'history':VerifiedStation,'consensus':ConsensusStation}[self.guard]()
        else:self.selector=Reacquire() if self.relock else Lock()
        self.interrupt=ReturnGuard(change=True) if self.manual_return else None
        self.reason=None
        self.feedback=Feedback(self.view)
        self.box=None
    @property
    def state(self):return self.selector.state
    def step(self,t,bgr,point=None):
        if not np.isfinite(t):raise ValueError('Nonfinite timestamp')
        if point is not None:self.reset()
        if point is None and self.state in ('unselected','expired'):return []
        b,c=observe(self.net,bgr)
        poses={}
        def valid(j):
            if j not in poses:poses[j]=self.net.estimate(bgr,[b[j]])[0][0]
            return pose_ok(poses[j])
        if point is not None:
            q=np.asarray(point,dtype=float)
            if q.shape!=(2,) or not np.isfinite(q).all() or np.any((q<0)|(q>1)):
                raise ValueError('Need normalized x and y in [0,1]')
            j=point_seed(b,q*np.array([bgr.shape[1],bgr.shape[0]]))
            if j is None or not valid(j):raise ValueError('Select a point inside exactly one reliably detected person.')
            if self.station:self.selector.start(t,b,c,j,poses[j])
            else:self.selector.start(t,b,c,j)
        elif self.station:j=self.selector.step(t,b,c,valid,poses)
        else:j=self.selector.step(t,b,c,valid)
        if self.interrupt is not None:
            reason=self.interrupt.check(t,self.state,c[j] if j>=0 else None)
            if reason:
                self.reset()
                self.selector.state='expired'
                self.reason=reason
                return []
        self.box=None if j<0 else b[j].copy()
        token=getattr(self.selector,'generation',1)
        return self.feedback.update(t,poses[j] if j>=0 else None,token,self.state not in ('missing','locked'))
    def finish(self):return self.feedback.finish() if self.state=='locked' else []
