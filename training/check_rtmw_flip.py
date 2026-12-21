"""Independent flip-input consistency screen; agreement is not ground-truth accuracy."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
try:
    from . import rtmw_pose_pilot as pose
    from .rtmw_subject_cache import pose_input
except ImportError:
    import rtmw_pose_pilot as pose
    from rtmw_subject_cache import pose_input


def unflip(points,scores,width):
    p=np.asarray(points).copy()[...,pose.FLIP23,:];p[...,0]=width-1-p[...,0]
    return p,np.asarray(scores)[...,pose.FLIP23]


def consistency_mask(points,scores,alternative,alternative_scores,width,height,body_height):
    valid=pose.valid_points(points,scores,width,height)&pose.valid_points(alternative,alternative_scores,width,height)
    distance=np.linalg.norm(np.asarray(points)-alternative,axis=-1)/max(1.,body_height)
    border=max(2.,.015*min(width,height));p=np.asarray(points)
    edge=(p[...,0]<border)|(p[...,0]>width-1-border)|(p[...,1]<border)|(p[...,1]>height-1-border)
    # shortcut: consistency and border tests flag uncertainty, not correlated pose errors.
    return valid&(distance<=.05)&~edge,distance


def run(args):
    cache=Path(args.output);source=args.source
    frozen=dict(protocol='fitguide_rtmw_flip_quality_v1',code_sha256=pose.sha256(Path(__file__)),
        source_verification_sha256=pose.sha256(source/'verification.json'),assets_sha256=pose.sha256(args.assets/'reference.json'),
        max_distance_body_fraction=.05,edge_fraction=.015,minimum_usable_leg_frames=16,fusion_training_allowed=False)
    ref=cache/'protocol.json'
    if ref.exists() and json.loads(ref.read_text(encoding='utf-8'))!=frozen:raise ValueError('Quality protocol changed; use new output')
    pose.save(ref,frozen);estimator=pose.Estimator(args.assets,'cuda');results=[]
    for stage in ('pilot','holdout'):
        root=source/stage;manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        for row in manifest['samples']:
            name=row['id'].replace(':','_');path=root/'cases'/(name+'.json');case=json.loads(path.read_text(encoding='utf-8'))
            raw_points,raw_scores=pose.chosen_pose(case,case['selection']['selected_track_id']);meta=case['metadata'];w,h=meta['width'],meta['height']
            altfile=cache/'flip_cases'/(name+'.npz');alt=np.zeros_like(raw_points);alt_scores=np.zeros_like(raw_scores);heights=[]
            if case['selection']['pose_enabled']:
                if altfile.exists():
                    with np.load(altfile,allow_pickle=False) as a:
                        if str(a['case_sha256'].item())!=pose.sha256(path):raise ValueError('Stale flipped case')
                        alt=a['points'];alt_scores=a['scores']
                else:
                    if pose.sha256(args.data/row['path'])!=row['sha256']:raise ValueError('Video changed')
                    indices,images,_=pose.sampled_frames(args.data/row['path'],row['duration'])
                    if indices!=case['frame_indices']:raise ValueError('Frame mismatch')
                    for slot,f in enumerate(case['frames']):
                        t=case['selection']['selected_track_id']
                        if t not in f['track_ids']:continue
                        k=f['track_ids'].index(t);b=np.array(f['bboxes'][k]);flipped_box=np.array([w-b[2],b[1],w-b[0],b[3]])
                        image=cv2.cvtColor(cv2.flip(images[indices[slot]],1),cv2.COLOR_BGR2RGB)
                        p,s=estimator.pose(image,bboxes=flipped_box[None])
                        alt[slot],alt_scores[slot]=unflip(p[0,:23],s[0,:23],w)
                    altfile.parent.mkdir(parents=True,exist_ok=True)
                    with altfile.open('wb') as f:np.savez_compressed(f,points=alt,scores=alt_scores,case_sha256=np.array(pose.sha256(path)))
                for f in case['frames']:
                    t=case['selection']['selected_track_id']
                    if t in f['track_ids']:
                        b=f['bboxes'][f['track_ids'].index(t)];heights.append(b[3]-b[1])
            mask,distance=consistency_mask(raw_points,raw_scores,alt,alt_scores,w,h,float(np.median(heights)) if heights else 1.)
            if not case['selection']['pose_enabled']:mask[:]=False
            # A manual pilot finding: lower legs are cropped/occluded throughout this clip.
            if row['id']=='squat:46772_1':mask[:,15:23]=False
            legs=mask[:,[11,13,15,17]].all(1)|mask[:,[12,14,16,20]].all(1)
            enabled=bool(case['selection']['pose_enabled'] and legs.sum()>=16)
            if not enabled:mask[:]=False
            points=pose.letterbox_points(raw_points,w,h)/384;points[~mask]=0;scores=np.where(mask,raw_scores,0)
            dest=cache/'poses'/(name+'.npz');dest.parent.mkdir(exist_ok=True)
            with dest.open('wb') as f:np.savez_compressed(f,points=points.astype(np.float32),scores=scores.astype(np.float32),mask=mask,frame_indices=np.asarray(case['frame_indices']))
            comparable=pose.valid_points(raw_points,raw_scores,w,h)&pose.valid_points(alt,alt_scores,w,h)
            vals=distance[:,11:23][comparable[:,11:23]]
            r=dict(id=row['id'],stage=stage,label=row['label'],case_sha256=pose.sha256(path),subject_enabled=case['selection']['pose_enabled'],
                quality_enabled=enabled,usable_leg_frames=int(legs.sum()),lower_body_flip_distance_median=float(np.median(vals)) if len(vals) else None,
                lower_body_flip_distance_p95=float(np.quantile(vals,.95)) if len(vals) else None,manual_crop_exclusion=row['id']=='squat:46772_1',
                path=dest.relative_to(cache).as_posix(),sha256=pose.sha256(dest))
            results.append(r);pose.save(cache/'progress.json',dict(completed=len(results),total=48,last_id=row['id']))
            print(json.dumps(dict(completed=len(results),id=row['id'],quality_enabled=enabled,usable_leg_frames=r['usable_leg_frames'])),flush=True)
    pose.save(cache/'manifest.json',dict(**frozen,samples=results,videos=len(results),quality_enabled=sum(r['quality_enabled'] for r in results),
        formal_training_ready=False,keypoint_accuracy_evaluated=False,manual_exclusions_scope='pilot clip only; not an automatic occlusion detector'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=pose.ROOT/'reports/rtmw_subjects_v2_20261211');p.add_argument('--data',type=Path,default=pose.ROOT/'work/md_m2_data');p.add_argument('--assets',type=Path,default=pose.ROOT/'work/rtmw_assets');p.add_argument('--output',type=Path,default=pose.ROOT/'work/rtmw_quality_cache_48')
    run(p.parse_args())
