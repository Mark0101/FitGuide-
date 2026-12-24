"""Experimental, opt-in single-person short-gap crop. No general multi-person fallback."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'adaptive'))
from engine import Adaptive,detect,np,split
from detector import BODY,clothes
from station import feet

class GapAssist(Adaptive):
    def __init__(self,net,view):
        super().__init__(net,view,solo=True,fast=12,carry=True)
    def reset(self):
        super().reset();self.crop_attempts=self.crop_hits=0;self.ref_height=0.;self.last_crop=False
    def offer(self,t,img,det):
        p=self.primary;tr=p.selector
        if (self.state not in ('locked','missing') or self.last_clear is None or not 0<t-self.last_clear<=.800001
            or not 0<t-tr.time<=.28 or tr.quarantine or p.last_pose is None):return None
        strong,weak=split(det,img.shape[0]);h=img.shape[0]
        if len(strong) or np.any((weak[:,4]>=.28)&((weak[:,3]-weak[:,1])>.22*h)):return None
        # A second spatially distinct plausible target disallows recovery even when both boxes are weak.
        nearby=weak[(weak[:,3]-weak[:,1]>.22*h)&(weak[:,4]>.17)]
        if len(nearby)>1:return None
        if len(nearby) and abs((nearby[0,0]+nearby[0,2])*.5-tr.position[0])>.32*tr.height:return None
        self.crop_attempts+=1
        # Bound the ROI by the last accepted location. Never learn this box or its colors as a new anchor.
        x=(tr.box[0]+tr.box[2])*.5;bottom=tr.initial_bottom
        span=max(float(tr.box[3]-tr.box[1]),.72*self.ref_height)
        rect=np.array([x-.36*span,bottom-span,x+.36*span,bottom],dtype='f')
        if span<.22*h:return None
        if tr.similarity(clothes(img,rect))<.66:return None
        return np.r_[rect,np.float32(.29)]
    def step(self,t,frame,point=None,*,det=None):
        if point is None and self.state in ('unselected','expired'):return []
        if det is None:det=detect(self.net,frame)
        extra=self.offer(t,frame,det) if point is None else None
        if extra is not None:det=np.vstack((det,extra))
        events=super().step(t,frame,point,det=det)
        self.last_crop=extra is not None and self.state=='locked'
        if self.last_crop:self.crop_hits+=1
        if self.state=='locked' and self.last_clear==t:self.ref_height=max(self.ref_height,float(self.box[3]-self.box[1]))
        return events
    def finalize(self):return dict(super().finalize(),crop_attempts=self.crop_attempts,crop_hits=self.crop_hits)
