"""Export aligned pilot pose inputs; rejected subjects get an all-invalid mask."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
try:
    from . import rtmw_pose_pilot as pose
except ImportError:
    import rtmw_pose_pilot as pose


def pose_input(case):
    enabled=case['selection']['pose_enabled'];target=case['selection']['selected_track_id']
    if not enabled:
        return np.zeros((32,23,2),np.float32),np.zeros((32,23),np.float32),np.zeros((32,23),bool)
    if target is None:raise ValueError('Enabled pose has no selected subject')
    points,scores=pose.chosen_pose(case,target);meta=case['metadata']
    mask=pose.valid_points(points,scores,meta['width'],meta['height'])
    points=pose.letterbox_points(points,meta['width'],meta['height'])/384
    points[~mask]=0;scores[~mask]=0
    return points.astype(np.float32),scores.astype(np.float32),mask


def export(source,output):
    samples=[];groups=set();ids=set();signatures={}
    for stage in ('pilot','holdout'):
        root=source/stage;manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        frozen=json.loads((root/'frozen_policy.json').read_text(encoding='utf-8'))
        for name,h in frozen['code_sha256'].items():
            if pose.sha256(Path(__file__).with_name(name))!=h:raise ValueError('Frozen subject implementation changed')
        signatures[stage]=pose.sha256(root/'frozen_policy.json')
        for row in manifest['samples']:
            if row['partition']!='fit' or row.get('augmentation') or row['id'] in ids or row['group'] in groups:raise ValueError('Expected unique fit source groups')
            name=row['id'].replace(':','_');path=root/'cases'/(name+'.json');case=json.loads(path.read_text(encoding='utf-8'))
            if case['source_sha256']!=row['sha256']:raise ValueError('Pose/video fingerprint differs')
            indices=np.asarray(case['frame_indices'],np.int64)
            if indices.shape!=(32,) or not np.array_equal(indices,[f['frame_index'] for f in case['frames']]):raise ValueError('Frame indices differ')
            points,scores,mask=pose_input(case);target=output/'poses'/(name+'.npz');target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('wb') as f:np.savez_compressed(f,points=points,scores=scores,mask=mask,frame_indices=indices)
            ids.add(row['id']);groups.add(row['group'])
            samples.append(dict(id=row['id'],group=row['group'],partition='fit',label=row['label'],stage=stage,source_sha256=row['sha256'],
                pose_case_sha256=pose.sha256(path),pose_enabled=case['selection']['pose_enabled'],reason=case['selection']['reason'],
                path=target.relative_to(output).as_posix(),sha256=pose.sha256(target),valid_point_fraction=float(mask.mean())))
    result=dict(protocol='fitguide_pg_pose_input_smoke_v1',videos=len(samples),frames=32,joints=23,coordinate_space='384 letterbox xy / 384',
        score_semantics='raw RTMW SimCC response, not probability',source_policy_sha256=signatures,exporter_sha256=pose.sha256(Path(__file__)),
        dataset_sha256=pose.DATA_SHA,samples=samples,pose_enabled=sum(r['pose_enabled'] for r in samples),
        formal_training_ready=False,scope='48 fit-source quality/wiring samples, not a full training dataset')
    pose.save(output/'manifest.json',result);print(json.dumps(dict(videos=len(samples),pose_enabled=result['pose_enabled'],output=str(output))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=pose.ROOT/'reports/rtmw_subjects_v2_20261211');p.add_argument('--output',type=Path,default=pose.ROOT/'work/rtmw_subject_cache_48')
    a=p.parse_args();export(a.source,a.output)
