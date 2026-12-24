"""Fixed station, reject unexpected clothes before updating any appearance or pose memory."""
from pathlib import Path
from collections import deque
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from station import SameBottom,np

class VerifiedStation(SameBottom):
    capacity=30
    def similarity(self,c):
        return float(np.max(np.asarray(self.trusted)@c))/2.
    def start(self,t,boxes,colors,j,pose):
        super().start(t,boxes,colors,j,pose)
        self.trusted=deque([colors[j].copy()],maxlen=self.capacity)
        self.quarantine=False
    def step(self,t,b,c,valid,poses):
        if self.quarantine and self.state not in ('expired','unselected','confirming'):
            self.state='uncertain'
        mismatch=False
        def allowed(j):
            nonlocal mismatch
            if not valid(j):return False
            dist=1.-self.similarity(c[j])
            mismatch=not np.isfinite(dist) or dist>.34
            return not mismatch
        j=super().step(t,b,c,allowed,poses)
        if self.state=='expired':
            self.trusted.clear()
        elif j>=0:
            self.trusted.append(c[j].copy())
            self.quarantine=False
        elif mismatch or self.state in ('ambiguous','uncertain'):
            self.quarantine=True
            self.pause('uncertain' if mismatch else self.state)
        return j

class ConsensusStation(VerifiedStation):
    """Use the median match across roughly one second rather than one best match."""
    capacity=8
    def similarity(self,c):
        return float(np.median(np.asarray(self.trusted)@c))/2.
