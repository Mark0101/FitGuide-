"""Fixed tripod, stationary foot placement only. Never select by global centrality."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from target import np,center,overlap

def feet(pose):
    p=pose[15:17]
    keep=p[:,2]>=.22
    if not keep.any():return None
    return p[keep,:2].mean(0)

class Station:
    align_bottom=False
    def __init__(self):
        self.generation=0
        self.state='unselected'
    def start(self,t,boxes,colors,j,pose):
        self.box=boxes[j].copy()
        self.initial_bottom=float(self.box[3])
        self.anchor=colors[j].copy()
        self.memory=self.anchor.copy()
        self.position=feet(pose)
        if self.position is None:
            self.position=np.array([center(self.box)[0],self.box[3]])
        self.height=max(self.box[3]-self.box[1],40.)
        self.time=self.last=float(t)
        self.generation+=1
        self.wait=None
        self.state='locked'
    def pause(self,reason):
        self.state=reason
        if reason!='confirming':self.wait=None
        if reason=='expired':
            self.anchor=None
            self.memory=None
        return -1
    def step(self,t,b,c,valid,poses):
        if self.state in ('expired','unselected'):return -1
        dt=t-self.time
        if not np.isfinite(t) or t<=self.last or dt>4.:return self.pause('expired')
        self.last=float(t)
        if not len(b):return self.pause('missing')
        h=self.height
        # The feet are almost stationary during a squat. A moving camera invalidates this prior.
        dx=np.abs(center(b)[:,0]-self.position[0])/h
        ref=self.initial_bottom if self.align_bottom else self.position[1]
        dy=np.abs(b[:,3]-ref)/h
        zone=np.flatnonzero((dx<.30)&(dy<.23))
        if not len(zone):return self.pause('missing')
        if len(zone)>1:return self.pause('ambiguous')
        j=int(zone[0])
        if not valid(j):return self.pause('low_pose')
        foot=feet(poses[j])
        if foot is None or np.linalg.norm(foot-self.position)/h>.19:return self.pause('uncertain')
        look=1-float(c[j]@self.anchor)/2
        short=1-float(c[j]@self.memory)/2
        continuity=overlap(self.box,b)[j]
        lost=dt>.31 or continuity<.18 or self.state in ('uncertain','ambiguous','confirming')
        if min(look,short)>(.43 if lost else .62) or look>.74:return self.pause('uncertain')
        if lost:
            if self.wait is None or t-self.wait[0]>.25 or overlap(self.wait[1],b)[j]<.24:
                self.wait=(t,b[j].copy())
                return self.pause('confirming')
            self.generation+=1
        elif short<.27 and look<.48:
            remaining=np.delete(b,j,axis=0)
            if not len(remaining) or overlap(b[j],remaining).max()<.12:
                q=(.85*self.memory+.15*c[j]).reshape(2,-1)
                self.memory=(q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1.e-6)).ravel()
        self.wait=None
        self.time=t
        self.state='locked'
        self.box=b[j].copy()
        return j

class SameBottom(Station):
    align_bottom=True
