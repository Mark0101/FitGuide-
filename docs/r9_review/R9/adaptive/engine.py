"""Session-local adaptive sampling. Conservative identity handling by default, explicit solo mode."""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent/'base/focus'))
from monitor import Parallel,Grouped,positives,group
from detector import split,detect,options,proposal,clothes,pose_ok,np,ROOT,BODY
from target import overlap,center,point_seed
from station import feet
from verified import VerifiedStation
from runtime import Feedback,Session
from lean.lean_stream import LeanStream,describe

class Rate:
    """Use only the last accepted box. Never share scale or cadence across selections."""
    def __init__(self,fast):
        if fast not in (7.5,10,12,15):raise ValueError('Unsupported peak Hz')
        self.fast=fast
        self.high=0.
        self.last=0.
    def period(self,box):
        if box is not None:
            h=float(box[3]-box[1])
            if np.isfinite(h) and h>0:
                self.last=h
                self.high=max(h,self.high)
        return 1./(self.fast if 0<self.last<.90*self.high else 7.5)

def same_box(a,b):
    inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    x,y=(max(1.e-6,float(np.prod(k[2:]-k[:2]))) for k in (a,b))
    return inter>.50*(x+y-inter) or inter>.60*min(x,y)

def dedup(boxes):
    keep=[]
    for box in boxes:
        if not any(same_box(box,b) for b in keep):keep.append(box)
    return np.asarray(keep,dtype='f').reshape(-1,4)

def select_boxes(det,height,solo,click):
    if not solo:
        strong,weak=split(det,height)
        return strong,weak,False
    ranked=det[np.argsort(-det[:,4],kind='stable')]
    strong,weak=split(ranked,height)
    strong=dedup(strong)
    if click and not len(strong):
        eligible=weak[(weak[:,4]>=.28)&((weak[:,3]-weak[:,1])>.22*height)]
        candidates=dedup(eligible[:,:4])
        # Even in solo mode, a weak seed is only allowed on an explicit, unambiguous click.
        if len(candidates)==1:return candidates,weak,True
    return strong,weak,False

class SoloStation(VerifiedStation):
    """The .66 gate dominates the weaker .57 check in v11. Do not change shared R6 classes."""
    def step(self,t,b,c,valid,poses):
        if self.state in ('expired','unselected'):return -1
        dt=t-self.time
        if not np.isfinite(t) or t<=self.last or dt>4.:
            self.trusted.clear()
            return self.pause('expired')
        self.last=float(t)
        zone=np.flatnonzero((abs(center(b)[:,0]-self.position[0])<.30*self.height)&
                            (abs(b[:,3]-self.initial_bottom)<.23*self.height))
        if not len(zone):return self.pause('missing')
        if len(zone)>1:
            self.quarantine=True
            return self.pause('ambiguous')
        j=int(zone[0])
        if not valid(j):return self.pause('low_pose')
        foot=feet(poses[j])
        sim=self.similarity(c[j])
        if (foot is None or np.linalg.norm(foot-self.position)>.19*self.height or
            not np.isfinite(sim) or sim<.66 or 1.-float(c[j]@self.anchor)/2.>.85):
            self.quarantine=True
            return self.pause('uncertain')
        lost=(dt>.31 or overlap(self.box,b)[j]<.18 or self.quarantine or self.state=='confirming')
        if lost:
            if self.wait is None or t-self.wait[0]>.25 or overlap(self.wait[1],b)[j]<.24:
                self.wait=(t,b[j].copy())
                return self.pause('confirming')
            self.generation+=1
        self.quarantine=False
        self.wait=None
        self.time=t
        self.state='locked'
        self.box=b[j].copy()
        self.trusted.append(c[j].copy())
        return j

class GraceLean(LeanStream):
    def reset(self):
        super().reset()
        self.drop=None
    def push(self,t,pose,track_id):
        # Only delay a pending lean event on a poor pose, never cross a track break.
        if (track_id is not None and self.track==track_id and self.prev is not None
            and 0<t-self.prev<=.55 and self.mode=='gap' and len(self.rows)>=3
            and max(r[2] for r in self.rows)>37 and describe(pose) is None):
            if self.drop is None:self.drop=t
            if t-self.drop<.35:return
        self.drop=None
        return super().push(t,pose,track_id)

class GraceFeedback(Feedback):
    def update(self,t,pose,token,unsafe=False):
        if pose is None:return super().update(t,pose,token,unsafe)
        gap=self.lost or self.token is not None and self.token!=token
        if self.last is None or token!=self.token or not 0<t-self.last<=.28:
            self.scorer=Session(None,self.view,ROOT/'quality_weights.json',True,'shared')
            self.scorer.lean=GraceLean(self.view)
            # The depth head owns a separate segmenter. Use identical gap timing in both.
            self.scorer.depth.primary.segment=GraceLean(self.view,mode='gap')
        if gap:self.downgrade_until=t+.6
        self.last=t
        self.token=token
        self.lost=False
        return [self.tag(e,t) for e in self.scorer.score(t,pose,token)]

class Adaptive(Parallel):
    def __init__(self,net,view,path=None,*,solo=False,fast=12,carry=False):
        self.solo=solo
        if carry and not solo:raise ValueError('Carry requires a single exerciser')
        self.carry=carry
        self.provisional=0
        self.fast=fast
        self.weak_seeds=0
        super().__init__(net,view,path)
    def reset(self):
        super().reset()
        self.rate=Rate(self.fast)
        self.last_clear=None
        self.preview_only_until=-1.
        for player in (self.primary,self.reviewer):
            if self.solo:player.selector=SoloStation()
            player.fb=GraceFeedback(self.view)
    def period(self):
        return self.rate.period(self.box)
    def boxes(self,det,height,click):
        return select_boxes(det,height,self.solo,click)
    def step(self,t,frame,point=None,*,det=None):
        if point is not None:self.reset()
        if point is None and self.state in ('expired','unselected'):return []
        if det is None:det=detect(self.net,frame)
        strong,weak,rescue=self.boxes(det,frame.shape[0],point is not None)
        carry=False
        if (self.carry and point is None and not len(strong) and self.last_clear is not None
            and 0<t-self.last_clear<=.800001 and self.state in ('locked','missing')
            and not self.primary.selector.quarantine and 0<t-self.primary.selector.time<=.28):
            candidates=dedup(weak[(weak[:,4]>=.28)&((weak[:,3]-weak[:,1])>.22*frame.shape[0]),:4])
            if len(candidates)==1:
                p=self.net.estimate(frame,[candidates[0]])[0][0]
                if (self.primary.last_pose is not None and
                    self.primary.safe((candidates[0],clothes(frame,candidates[0]),p,0.))):
                    strong=candidates
                    carry=True
        colors=np.array([clothes(frame,b) for b in strong],dtype='f').reshape(-1,256)
        poses={0:p} if carry else {}
        def valid(j):
            if j not in poses:poses[j]=self.net.estimate(frame,[strong[j]])[0][0]
            return pose_ok(poses[j])
        def get(name):
            candidates=options(self.reviewer.selector,weak,frame.shape[0])
            if name=='group':candidates=group(candidates)
            elif name!='weak':raise ValueError('Unknown secondary proposal')
            return proposal(self.net,frame,candidates)
        idx=None
        if point is not None:
            q=np.asarray(point,dtype=float)
            if q.shape!=(2,) or not np.isfinite(q).all() or np.any((q<0)|(q>1)):raise ValueError('Invalid point')
            idx=point_seed(strong,q*np.array(frame.shape[1::-1]))
            if idx is None or not valid(idx):raise ValueError('Click a single visible person')
            if rescue and (feet(poses[idx]) is None or np.median(poses[idx][BODY,2])<.38):
                raise ValueError('Weak initial pose. Choose a clearer frame.')
            self.selections+=1
            self.weak_seeds+=int(rescue)
        if carry:
            snapshots=[x.selector.trusted.copy() for x in (self.primary,self.reviewer)]
        a=self.primary.observe(t,strong,colors,poses,valid,get,idx)
        b=self.reviewer.observe(t,strong,colors,poses,valid,get,idx)
        if carry:
            for x,history in zip((self.primary,self.reviewer),snapshots):
                if x.state!='expired':x.selector.trusted=history
                x.last_strong=self.last_clear
            if self.state=='locked':
                self.provisional+=1
                self.preview_only_until=t+1.6
        elif self.state=='locked':
            self.last_clear=t
        if rescue:
            for player in (self.primary,self.reviewer):
                player.last_strong=None
                player.low_until=t+.6
        if t<=self.preview_only_until:
            for e in a:
                e['provisional_history']=True
                e['source']='carry' if carry else 'direct'
                if 'confidence' in e:e['confidence']='低'
                for part in e.get('results',{}).values():part['confidence']='低'
        self.direct_hits.extend(positives(a))
        self.review_hits.extend(positives(b))
        return a
    def finalize(self):
        return dict(super().finalize(),weak_seeds=self.weak_seeds,solo=self.solo,fast_hz=self.fast,
                    carry=self.carry,provisional=self.provisional)

class FileTrial(Adaptive):
    """Explicit v11 detector policy for single-person file comparison only.
    The fallback can influence identity every frame. Never use in crowded scenes.
    """
    def __init__(self,net,view,path=None,*,fast=12):
        self.low_inputs=0
        super().__init__(net,view,path,solo=True,fast=fast)
    def boxes(self,det,height,click):
        high,low,_=select_boxes(det,height,True,False)
        self.used_low=False
        if not len(high):
            eligible=low[(low[:,4]>=.28)&((low[:,3]-low[:,1])>.22*height)]
            if len(eligible):
                high=eligible[:1,:4]
                self.used_low=True
                self.low_inputs+=1
        return high,low,False
    def step(self,*args,**kwargs):
        events=super().step(*args,**kwargs)
        for event in events:
            event['file_trial_only']=True
            if self.used_low:event['source']='fallback_v11'
        return events
    def finalize(self):
        return dict(super().finalize(),file_trial_only=True,frames_offered_low=self.low_inputs)
