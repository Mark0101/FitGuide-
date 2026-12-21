"""Label-independent squat subject selection with explicit ambiguity rejection."""
from __future__ import annotations
import copy
import numpy as np
from scipy.optimize import linear_sum_assignment
try:
    from . import rtmw_pose_pilot as pose
except ImportError:
    import rtmw_pose_pilot as pose

POLICY=dict(version=2,duplicate_containment=.85,duplicate_anchor_distance=.08,
    max_gap_slots=3,minimum_coverage=.8,minimum_leg_coverage=.7,
    minimum_motion=.10,minimum_hands_fraction=.6,relative_area_min=.2,
    ambiguity_relative_margin=.25,max_ankle_range=.2,max_ankle_step=.2,association_ankle_step=.18)


def anchors(frame,k):
    return np.asarray(frame['keypoints'][k],np.float32)[:23]


def remove_duplicates(frame):
    boxes=np.asarray(frame['bboxes'],np.float32).reshape(-1,4)
    area=np.maximum(0,boxes[:,2:]-boxes[:,:2]).prod(1);keep=[]
    for k in np.argsort(-area,kind='stable'):
        duplicate=False
        for j in keep:
            lo=np.maximum(boxes[k,:2],boxes[j,:2]);hi=np.minimum(boxes[k,2:],boxes[j,2:])
            containment=np.maximum(0,hi-lo).prod()/max(1.,min(area[k],area[j]))
            distance=np.median(np.linalg.norm(anchors(frame,k)[[0,5,6]]-anchors(frame,j)[[0,5,6]],axis=1))/max(1.,boxes[j,3]-boxes[j,1])
            if containment>=POLICY['duplicate_containment'] and distance<POLICY['duplicate_anchor_distance']:
                duplicate=True;break
        if not duplicate:keep.append(int(k))
    keep.sort()
    return dict(frame_index=frame['frame_index'],bboxes=[frame['bboxes'][k] for k in keep],
        keypoints=[frame['keypoints'][k] for k in keep],scores=[frame['scores'][k] for k in keep],raw_detection_indices=keep)


def track(frames,width,height):
    tracks={};next_id=0;clean=[remove_duplicates(f) for f in frames]
    for slot,frame in enumerate(clean):
        active=[t for t in tracks if slot-tracks[t][-1][0]<=POLICY['max_gap_slots']];used={}
        costs=np.full((len(active),len(frame['bboxes'])),1e6)
        for i,t in enumerate(active):
            _,previous,k=tracks[t][-1];a=np.asarray(previous['bboxes'][k]);ap=anchors(previous,k)
            av=pose.valid_points(ap,previous['scores'][k][:23],width,height)
            for j,box in enumerate(frame['bboxes']):
                b=np.asarray(box);bp=anchors(frame,j);bv=pose.valid_points(bp,frame['scores'][j][:23],width,height)
                common=np.flatnonzero(av&bv&np.isin(np.arange(23),np.arange(5,17)))
                height_scale=max(1.,max(a[3]-a[1],b[3]-b[1]))
                distance=float(np.median(np.linalg.norm(ap[common]-bp[common],axis=1))/height_scale) if len(common)>=4 else 1.
                overlap=pose.iou(a,b)
                ankles=[j for j in (15,16) if av[j] and bv[j]]
                if ankles and abs(float(np.median(ap[ankles,0])-np.median(bp[ankles,0])))/height_scale>POLICY['association_ankle_step']:continue
                if distance<.25 or (overlap>.2 and distance<.5):costs[i,j]=.5*(1-overlap)+2*distance
        if costs.size:
            aa,bb=linear_sum_assignment(costs);used={int(j):active[int(i)] for i,j in zip(aa,bb) if costs[i,j]<1e5}
        frame['track_ids']=[]
        for k in range(len(frame['bboxes'])):
            t=used.get(k)
            if t is None:t=next_id;next_id+=1;tracks[t]=[]
            tracks[t].append((slot,frame,k));frame['track_ids'].append(t)
    return clean,tracks


def candidate_metrics(track_id,rows,total,width,height):
    boxes=np.asarray([f['bboxes'][k] for _,f,k in rows]);p=np.asarray([anchors(f,k) for _,f,k in rows]);s=np.asarray([f['scores'][k][:23] for _,f,k in rows])
    valid=pose.valid_points(p,s,width,height);h=max(1.,float(np.median(boxes[:,3]-boxes[:,1])))
    core=valid[:,[5,6,11,12]].all(1)
    shoulder=p[:,[5,6]].mean(1);hip=p[:,[11,12]].mean(1)
    def excursion(a):return float(np.diff(np.quantile(a[core,1],[.1,.9]))[0]/h) if core.sum()>=8 else 0.
    shoulder_motion=excursion(shoulder);hip_motion=excursion(hip)
    hands=((np.abs(p[:,[9,10],1]-shoulder[:,None,1])<.2*h)&valid[:,[9,10]]).any(1)&core
    area=float(np.mean((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]))/(width*height))
    coverage=len(rows)/total;motion=min(shoulder_motion,hip_motion)
    ankle_valid=valid[:,[15,16]];ankle_count=ankle_valid.sum(1)
    ankle_x=(p[:,[15,16],0]*ankle_valid).sum(1)/np.maximum(1,ankle_count)
    observed=ankle_x[ankle_count>0]
    ankle_range=float(np.diff(np.quantile(observed,[.1,.9]))[0]/h) if len(observed)>=8 else float('inf')
    adjacent=(ankle_count[1:]>0)&(ankle_count[:-1]>0)
    ankle_step=float(np.max(np.abs(np.diff(ankle_x))[adjacent])/h) if adjacent.any() else float('inf')
    score=coverage*np.sqrt(max(0,area))*min(.6,motion)*float(hands.mean())
    return dict(track_id=track_id,frame_coverage=coverage,leg_coverage=pose.leg_coverage(p,s,width,height),
        mean_box_area_fraction=area,shoulder_motion=shoulder_motion,hip_motion=hip_motion,
        hands_fraction=float(hands.mean()),candidate_score=float(score),ankle_horizontal_range=ankle_range if np.isfinite(ankle_range) else None,
        ankle_horizontal_step=ankle_step if np.isfinite(ankle_step) else None)


def process_case(case):
    meta=case['metadata'];frames,tracks=track(case['frames'],meta['width'],meta['height'])
    candidates=[candidate_metrics(t,rows,len(frames),meta['width'],meta['height']) for t,rows in tracks.items()]
    max_area=max((r['mean_box_area_fraction'] for r in candidates if r['frame_coverage']>=.5),default=0.)
    eligible=[]
    for r in candidates:
        reasons=[]
        if r['frame_coverage']<POLICY['minimum_coverage']:reasons.append('fragmented_track')
        if r['leg_coverage']<POLICY['minimum_leg_coverage']:reasons.append('missing_legs')
        if min(r['shoulder_motion'],r['hip_motion'])<POLICY['minimum_motion']:reasons.append('insufficient_squat_motion')
        if r['hands_fraction']<POLICY['minimum_hands_fraction']:reasons.append('hands_not_in_lifting_position')
        if r['mean_box_area_fraction']<POLICY['relative_area_min']*max_area:reasons.append('small_background_track')
        if r['ankle_horizontal_range'] is None or r['ankle_horizontal_range']>POLICY['max_ankle_range'] or r['ankle_horizontal_step'] is None or r['ankle_horizontal_step']>POLICY['max_ankle_step']:reasons.append('unstable_foot_position')
        r['rejection_reasons']=reasons
        if not reasons:eligible.append(r)
    candidates.sort(key=lambda r:(-r['candidate_score'],r['track_id']));eligible.sort(key=lambda r:(-r['candidate_score'],r['track_id']))
    best=eligible[0] if eligible else None
    margin=(best['candidate_score']-eligible[1]['candidate_score'])/max(best['candidate_score'],1e-8) if len(eligible)>1 else 1.
    enabled=best is not None and margin>=POLICY['ambiguity_relative_margin']
    reason='selected' if enabled else 'ambiguous_lifters' if best is not None else 'no_reliable_lifter'
    result=copy.deepcopy({k:v for k,v in case.items() if k!='frames'})
    result.update(frames=frames,candidates=candidates,proposed_track_id=best['track_id'] if best else None,
        persistent_people=sum(r['frame_coverage']>=.25 for r in candidates),
        selection=dict(pose_enabled=enabled,reason=reason,relative_margin=float(margin),selected_track_id=best['track_id'] if enabled else None),
        subject_review='automatic_rule_not_human_review')
    return result
