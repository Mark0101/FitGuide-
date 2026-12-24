"""Short pose-only bridge. Never updates the tracker, trusted colors, target or deadline."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from observe import np,clothes,BODY
from target import center,overlap
from station import feet

class LocalBridge:
    def __init__(self,net):
        self.net=net
        self.reset()
    def reset(self):
        self.last=None
        self.until=-1.
    def accept(self,t,pose):
        self.last=pose.copy()
    def recover(self,t,selector,boxes,get_frame):
        if self.last is None:return
        if selector.state!='missing' or not 0<t-selector.time<=4/7.5+1e-6:
            self.reset()
            return
        # A nearby person makes local pose estimation unsafe. Distant people do not.
        if len(boxes) and (overlap(selector.box,boxes).max()>.1 or
                           np.min(abs(center(boxes)[:,0]-selector.position[0]))<.38*selector.height):
            self.reset()
            return
        frame=get_frame()
        color=clothes(frame,selector.box)
        if selector.similarity(color)<.66:return
        pts=self.last[BODY,:2]
        scale=max(float(np.ptp(pts[:,1])),.31*frame.shape[0])
        area=pts.mean(0)+np.array([[-.50,-.70],[.50,.67]])*scale
        p=self.net.estimate(frame,[area.ravel()])[0][0]
        if not np.isfinite(p).all() or np.median(p[BODY,2])<.38 or p[[11,12],2].min()<.20:return
        if np.median(np.linalg.norm(p[BODY,:2]-pts,axis=1))>.27*scale:return
        foot=feet(p)
        if foot is None or np.linalg.norm(foot-selector.position)>.19*selector.height:return
        self.last=p.copy()
        self.until=t+.60
        return p
