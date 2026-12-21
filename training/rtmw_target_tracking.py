"""Conservative bidirectional target association from an explicit user anchor.

shortcut: color histograms are not learned identity embeddings; ambiguous or long
gaps stop association, and real occlusion cases still need visual review.
"""
import numpy as np
import cv2
try:
    from . import rtmw_pose_pilot as pose
except ImportError:
    import rtmw_pose_pilot as pose

POLICY=dict(version=1,preview_fps=8,max_gap_seconds=.5,max_appearance_distance=.55,
            max_center_distance=.55,minimum_match_margin=.10,max_overlap=.50,max_anchor_width_ratio=2.)


def appearance(image,box):
    x0,y0,x1,y1=np.asarray(box,float);w=x1-x0;h=y1-y0
    left=max(0,int(x0+.15*w));right=min(image.shape[1],int(x1-.15*w))
    top=max(0,int(y0+.12*h));bottom=min(image.shape[0],int(y0+.50*h))
    if right<=left or bottom<=top:raise ValueError('Empty appearance crop')
    hsv=cv2.cvtColor(image[top:bottom,left:right],cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1,2],None,[12,4,4],[0,180,0,256,0,256]).flatten()
    hist/=max(float(hist.sum()),1.)
    return hist.tolist()


def overlap_fraction(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    return float(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()/max(1.,np.prod(a[2:]-a[:2])))


def choose(frame,previous,reference,anchor_box=None):
    candidates=[];a=np.asarray(previous,float);scale=max(1.,a[3]-a[1]);expanded=False
    for k,b in enumerate(frame['bboxes']):
        b=np.asarray(b,float);ratio=np.prod(b[2:]-b[:2])/max(1.,np.prod(a[2:]-a[:2]))
        if anchor_box is not None and b[2]-b[0]>POLICY['max_anchor_width_ratio']*(anchor_box[2]-anchor_box[0]):
            expanded=True;continue
        distance=float(np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)/scale)
        color=float(cv2.compareHist(np.asarray(reference,np.float32),np.asarray(frame['appearance'][k],np.float32),cv2.HISTCMP_BHATTACHARYYA))
        if .3<=ratio<=3 and distance<=POLICY['max_center_distance'] and color<=POLICY['max_appearance_distance']:
            cost=.6*color+.25*(1-pose.iou(a,b))+.15*distance
            candidates.append((cost,k))
    candidates.sort()
    if not candidates:return None,'expanded_target_box' if expanded else 'no_identity_match'
    if len(candidates)>1 and candidates[1][0]-candidates[0][0]<POLICY['minimum_match_margin']:return None,'ambiguous_identity'
    k=candidates[0][1];b=frame['bboxes'][k]
    if any(overlap_fraction(b,other)>POLICY['max_overlap'] for j,other in enumerate(frame['bboxes']) if j!=k):
        return None,'heavy_person_overlap'
    return k,'matched'


def follow(frames,anchor_index,anchor_box,fps):
    if not frames or not np.isfinite(fps) or fps<=0:raise ValueError('Invalid video frames')
    indices=[f['frame_index'] for f in frames]
    if indices!=sorted(set(indices)) or anchor_index not in indices:raise ValueError('Require ordered unique frames and exact anchor')
    slot=indices.index(anchor_index);anchor=frames[slot]
    matches=[pose.iou(anchor_box,b) for b in anchor['bboxes']]
    if not matches or max(matches)<.9:raise ValueError('Selected anchor detection changed')
    chosen=int(np.argmax(matches));reference=anchor['appearance'][chosen]
    out=[None]*len(frames)
    out[slot]=dict(frame_index=anchor_index,status='tracked',detection_index=chosen,reason='user_anchor')
    for direction in (-1,1):
        previous=anchor['bboxes'][chosen];last_index=anchor_index;stopped=False
        for i in range(slot+direction,len(frames) if direction==1 else -1,direction):
            f=frames[i];k=None;reason='identity_lost_reselect'
            if abs(f['frame_index']-last_index)/fps>max(POLICY['max_gap_seconds'],1.5/fps):stopped=True
            if not stopped:k,reason=choose(f,previous,reference,anchor['bboxes'][chosen])
            if k is None:
                stopped=stopped or abs(f['frame_index']-last_index)/fps>POLICY['max_gap_seconds']
                status='lost' if stopped else 'uncertain'
            else:
                previous=f['bboxes'][k];last_index=f['frame_index'];status='tracked'
            out[i]=dict(frame_index=f['frame_index'],status=status,detection_index=k,reason=reason)
    return out


def screened_pose(frame,k,width,height):
    p=np.asarray(frame['keypoints'][k],np.float32)[:23];s=np.asarray(frame['scores'][k],np.float32)[:23]
    mask=pose.valid_points(p,s,width,height);border=max(2.,.015*min(width,height))
    mask&=(p[:,0]>=border)&(p[:,0]<width-border)&(p[:,1]>=border)&(p[:,1]<height-border)
    b=np.asarray(frame['bboxes'][k]);margin=.1*(b[2:]-b[:2]);mask&=(p>=b[:2]-margin).all(1)&(p<=b[2:]+margin).all(1)
    warnings=[]
    for j,other in enumerate(frame['bboxes']):
        if j==k:continue
        other=np.asarray(other);inside=((p>=other[:2])&(p<=other[2:])).all(1)
        if (mask&inside).any():warnings.append('overlapping_person_joints_masked');mask&=~inside
    points=np.where(mask[:,None],p,0);scores=np.where(mask,s,0)
    return points,scores,mask,sorted(set(warnings))
