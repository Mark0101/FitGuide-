"""Apply pilot-only exclusion annotations; never restore a rejected point."""
import argparse
import json
from pathlib import Path
import numpy as np
try:
    from . import rtmw_pose_pilot as pose
except ImportError:
    import rtmw_pose_pilot as pose


def review_mask(mask,decision):
    result=np.asarray(mask,dtype=bool).copy()
    if result.shape!=(32,23):raise ValueError('Expected 32 x 23 mask')
    if not decision.get('reviewed',False) or decision.get('disable_pose',False):result[:]=False
    for slot in decision.get('blocked_slots',[]):
        if not isinstance(slot,int) or not 0<=slot<32:raise ValueError('Invalid slot')
        result[slot]=False
    for slot,joints in decision.get('blocked_joints_by_slot',{}).items():
        slot=int(slot)
        if not 0<=slot<32 or any(not isinstance(j,int) or not 0<=j<23 for j in joints):raise ValueError('Invalid joint annotation')
        result[slot,joints]=False
    return result


def run(source,review_path,output):
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'));reviews=json.loads(review_path.read_text(encoding='utf-8'));rows=[]
    if reviews['source_manifest_sha256']!=pose.sha256(source/'manifest.json'):raise ValueError('Review source changed')
    for row in manifest['samples']:
        path=source/row['path']
        if pose.sha256(path)!=row['sha256']:raise ValueError('Pose cache changed')
        decision=reviews['samples'].get(row['id'],{})
        if decision.get('case_sha256')!=row['case_sha256']:raise ValueError('Review refers to a different case')
        with np.load(path,allow_pickle=False) as data:
            mask=review_mask(data['mask'],decision);points=data['points'].copy();scores=data['scores'].copy();indices=data['frame_indices'].copy()
        legs=mask[:,[11,13,15,17]].all(1)|mask[:,[12,14,16,20]].all(1)
        enabled=bool(row['quality_enabled'] and legs.sum()>=16)
        if not enabled:mask[:]=False
        points[~mask]=0;scores[~mask]=0
        target=output/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('wb') as f:np.savez_compressed(f,points=points,scores=scores,mask=mask,frame_indices=indices)
        rows.append(dict(row,quality_enabled=enabled,usable_leg_frames=int(legs.sum()),sha256=pose.sha256(target),review_note=decision.get('note','')))
    pose.save(output/'manifest.json',dict(manifest,protocol='fitguide_rtmw_reviewed_quality_v1',samples=rows,
        source_manifest_sha256=pose.sha256(source/'manifest.json'),review_sha256=pose.sha256(review_path),
        review_application_sha256=pose.sha256(Path(__file__)),quality_enabled=sum(r['quality_enabled'] for r in rows),
        fusion_training_allowed=False,formal_training_ready=False))
    print(json.dumps(dict(videos=len(rows),quality_enabled=sum(r['quality_enabled'] for r in rows),output=str(output))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=pose.ROOT/'work/rtmw_quality_cache_48');p.add_argument('--review',type=Path,default=pose.ROOT/'reports/rtmw_quality_20261211/visual_review.json');p.add_argument('--output',type=Path,default=pose.ROOT/'work/rtmw_quality_reviewed_cache_48')
    a=p.parse_args();run(a.source,a.review,a.output)
