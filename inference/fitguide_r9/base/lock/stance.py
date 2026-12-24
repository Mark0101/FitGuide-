"""Scale the fixed station using observed leg and torso lengths even if the first frame is bent."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from station import Station,np

def chain_length(p):
    lengths=[]
    for side in (0,1):
        joints=p[np.array([5,11,13,15])+side]
        if not np.isfinite(joints).all() or joints[:,2].min()<.22:continue
        lengths.append(float(np.linalg.norm(np.diff(joints[:,:2],axis=0),axis=1).sum()))
    return float(np.median(lengths)) if lengths else 0.

class ScaleOnly(Station):
    def start(self,t,boxes,colors,j,pose):
        super().start(t,boxes,colors,j,pose)
        # Shoulder to ankle excludes the head and feet. Bound the scale to limit contamination.
        self.initial_height=self.height
        self.height=max(self.height,min(1.8*self.initial_height,1.2*chain_length(pose)))
    def step(self,t,b,c,valid,poses):
        j=super().step(t,b,c,valid,poses)
        if j>=0:
            height=max(1.2*chain_length(poses[j]),b[j,3]-b[j,1])
            self.height=max(self.height,min(1.8*self.initial_height,height))
        return j

class Stance(ScaleOnly):
    align_bottom=True
