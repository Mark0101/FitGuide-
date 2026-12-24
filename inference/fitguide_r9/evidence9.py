"""Read-only observations for a second lean check. Nothing here updates the identity tracker."""
from phone_live_81 import Phone81,load_cpu
from phone_delta import np,ROOT,LEAN
from engine import detect,GraceLean
from detector import clothes,BODY
from station import feet

def contained(boxes,h):
    # Exploratory single-person recording only. Never merge two strong boxes.
    if len(boxes)<=1 or int((boxes[:,4]>.40).sum())>1:return boxes
    top=boxes[int(np.argmax(boxes[:,4]))]
    inter=np.maximum(0,np.minimum(top[2:4],boxes[:,2:4])-np.maximum(top[:2],boxes[:,:2])).prod(1)
    area=np.prod(boxes[:,2:4]-boxes[:,:2],1)
    smaller=np.minimum(area,np.prod(top[2:4]-top[:2]))
    if np.any(inter<.75*np.maximum(1.,smaller)) or np.any(abs(boxes[:,3]-top[3])>.10*h):return boxes
    return top[None]

def same_pose(primary, alternate, height):
    """Check a possible duplicate in image coordinates, without fitting a transform."""
    if not np.isfinite(height) or height <= 0:
        return False
    a, b = primary[BODY], alternate[BODY]
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return False
    visible = np.minimum(a[:, 2], b[:, 2]) >= .25
    if visible.sum() < 6 or not visible.reshape(4, 2).any(1).all():
        return False
    distance = np.linalg.norm(a[visible, :2] - b[visible, :2], axis=1) / height
    return bool(np.median(distance) <= .035 and distance.max() <= .09)

def observe(s,t,img,det):
    p=s.primary;tr=p.selector
    info=dict(t=float(t),state=s.state,token=int(tr.generation),view=s.guide['view'],
              kind='reject',pose=None,foot=None,span=None,reason='state',quality=None)
    if s.state not in ('locked','missing'):return info
    # Veto even weak competing people in an expanded floor zone. Also keep the
    # stricter whole-image veto as a separate comparison.
    boxes=det[(det[:,4]>=.20)&((det[:,3]-det[:,1])>.22*img.shape[0])]
    info['global_single']=len(boxes)==1
    near=(np.abs((boxes[:,0]+boxes[:,2])*.5-tr.position[0])<.45*tr.height)
    floor=np.abs(boxes[:,3]-tr.initial_bottom)<.32*tr.height
    boxes=boxes[near&floor]
    alternate = None
    if s.solo_review:
        boxes=contained(boxes,tr.height)
    elif (len(boxes)==2 and not tr.quarantine and
          info['view'] in ('diagonal', 'front')):
        # Two overlapping crops may describe one squat. Never fuse two
        # strong detections. The second pose is used only as a veto.
        top=contained(boxes,tr.height)
        if len(top)==1:
            alternate=boxes[1-int(np.argmax(boxes[:,4])),:4]
            boxes=top
    if len(boxes)!=1:return dict(info,reason='multiple' if len(boxes)>1 else 'absent')
    b=boxes[0,:4]
    if p.source=='direct' and s.state=='locked' and s.last_clear==t:
        if not np.array_equal(p.box,b):return dict(info,reason='assignment')
        pose=p.last_pose;kind='direct'
    elif (s.state=='missing' and not tr.quarantine and p.last_pose is not None
          and s.last_clear is not None and 0<t-s.last_clear<=.28 and
          (.20 if s.solo_review else .25)<=boxes[0,4]<=.4):
        # Reuse a weak pose computed by the R8 reviewer if it is the exact same box.
        r=s.reviewer
        if r.source is not None and r.box is not None and np.array_equal(r.box,b):
            pose=r.last_pose
        else:
            pose=s.net.estimate(img,[b])[0][0]
            s.extra_pose+=1
        if not p.safe((b,clothes(img,b),pose,boxes[0,4])):return dict(info,reason='weak_identity')
        kind='weak'
    else:return dict(info,reason='no_support')
    xy=feet(pose); q=float(np.median(pose[BODY,2]))
    if xy is None or not np.isfinite(pose).all() or q<.38:return dict(info,reason='joints')
    if alternate is not None:
        other=s.net.estimate(img,[alternate])[0][0]
        s.extra_pose+=1
        if not same_pose(pose,other,tr.height):
            return dict(info,reason='pose_conflict')
        info['agreement']='nested_boxes'
    return dict(info,kind=kind,pose=pose.copy(),foot=xy.copy(),span=float(tr.height),reason='ok',quality=q)

class Capture(Phone81):
    def __init__(self,net,*,solo_review=False):
        self.solo_review=bool(solo_review)
        super().__init__(net)
    def reset(self):
        super().reset()
        self.extra_pose=0;self.latest=None
    def step(self,t,img,point=None,*,det=None):
        if det is None:det=detect(self.net,img)
        events=super().step(t,img,point,det=det)
        self.latest=observe(self,t,img,det)
        return events
