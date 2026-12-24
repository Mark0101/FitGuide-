"""Exploratory ablation. One top pose candidate when strong alternative fragments nest within it."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from session import StationSession,np
from detector import proposal

def group(low):
    """Refuse comparable detections with little intersection relative to the smaller area."""
    if len(low)<2:return low
    a=low[low[:,4].argmax()]
    others=low[low[:,4]>=.60*a[4]]
    inter=np.maximum(0,np.minimum(a[2:4],others[:,2:4])-np.maximum(a[:2],others[:,:2])).prod(1)
    small=np.minimum(np.prod(a[2:4]-a[:2]),np.prod(others[:,2:4]-others[:,:2],axis=1))
    if (inter<.5*np.maximum(1.,small)).any():return low
    return a[None]

class Grouped(StationSession):
    def __init__(self,view,method):
        super().__init__(view,'base' if method=='base' else 'weak')
        self.variant=method
    def fallback(self,t,b,get):
        def choose(key):
            q=get('weak')
            if q is not False:return q
            if self.variant=='group':return get('group')
            if self.variant=='local':
                self.stats['local_queries']+=1
                return get('crop')
            return q
        return super().fallback(t,b,choose)
