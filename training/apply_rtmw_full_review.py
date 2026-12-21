"""Apply fit-only exclusion notes to a separate full cache; preserve every video."""
import argparse
import json
from pathlib import Path
import numpy as np
try:
    from . import rtmw_pose_pilot as pose
    from .apply_rtmw_quality_review import review_mask
except ImportError:
    import rtmw_pose_pilot as pose
    from apply_rtmw_quality_review import review_mask


def run(source,review_path,output):
    if source.resolve()==output.resolve():raise ValueError('Preserve source cache')
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    reviews=json.loads(review_path.read_text(encoding='utf-8'))
    if reviews['source_manifest_sha256']!=pose.sha256(source/'manifest.json'):raise ValueError('Review source changed')
    originals={r['id']:r for r in manifest['samples']};decisions=reviews['samples']
    if len(originals)!=1378 or not set(decisions)<=set(originals):raise ValueError('Unexpected scope')
    for ident,d in decisions.items():
        r=originals[ident]
        if r['partition']!='fit' or not d['reviewed'] or d['case_sha256']!=r['case_sha256']:raise ValueError('Review must match fit case')
    rows=[];changed=[]
    for r in manifest['samples']:
        if pose.sha256(source/r['pose'])!=r['pose_sha256']:raise ValueError('Source pose changed')
        with np.load(source/r['pose'],allow_pickle=False) as a:
            old=a['mask'].copy();mask=review_mask(old,decisions[r['id']]) if r['id'] in decisions else old.copy()
            points=a['points'].copy();scores=a['scores'].copy();indices=a['frame_indices'].copy()
        legs=mask[:,[11,13,15,17]].all(1)|mask[:,[12,14,16,20]].all(1)
        enabled=bool(r['quality_enabled'] and legs.sum()>=16)
        if not enabled:mask[:]=False
        assert not (mask & ~old).any()
        points[~mask]=0;scores[~mask]=0
        path=Path('poses')/(r['id'].replace(':','_')+'.npz');target=output/path;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('wb') as f:np.savez_compressed(f,points=points,scores=scores,mask=mask,frame_indices=indices)
        with np.load(target,allow_pickle=False) as a:
            assert np.array_equal(a['mask'],mask) and np.array_equal(a['frame_indices'],indices)
            assert not a['points'][~mask].any() and not a['scores'][~mask].any()
            assert np.isfinite(a['points']).all() and np.isfinite(a['scores']).all()
        if not np.array_equal(old,mask):changed.append(r['id'])
        rows.append(dict(id=r['id'],group=r['group'],partition=r['partition'],label=r['label'],source_sha256=r['source_sha256'],
            case_sha256=r['case_sha256'],path=path.as_posix(),sha256=pose.sha256(target),subject_enabled=r['subject_enabled'],
            quality_enabled=enabled,usable_leg_frames=int(legs.sum()),manual_reviewed=bool(r['manual_reviewed'] or r['id'] in decisions),
            review_note=decisions.get(r['id'],{}).get('note','')))
    result=dict(protocol='fitguide_full_pose_review_exclusions_v1',status='pending_quality_fixes',samples=rows,videos=len(rows),
        quality_candidates=sum(r['quality_enabled'] for r in rows),rgb_fallbacks=sum(not r['quality_enabled'] for r in rows),
        manually_sampled_videos=sum(r['manual_reviewed'] for r in rows),changed_ids=changed,
        source_manifest=str((source/'manifest.json').resolve()),source_manifest_sha256=pose.sha256(source/'manifest.json'),
        review_sha256=pose.sha256(review_path),code_sha256=pose.sha256(Path(__file__)),
        fusion_training_allowed=False,formal_training_ready=False,keypoint_accuracy_evaluated=False)
    pose.save(output/'manifest.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=pose.ROOT/'work/rtmw_full_quality_20261211')
    p.add_argument('--review',type=Path,default=pose.ROOT/'reports/rtmw_full_quality_20261211/visual_review.json')
    p.add_argument('--output',type=Path,default=pose.ROOT/'work/rtmw_full_reviewed_20261211');a=p.parse_args();run(a.source,a.review,a.output)
