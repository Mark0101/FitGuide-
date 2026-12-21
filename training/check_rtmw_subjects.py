"""Freeze subject policy on the pilot, then check new fit source groups only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import time
try:
    from . import rtmw_pose_pilot as pose
    from . import rtmw_subjects as subjects
except ImportError:
    import rtmw_pose_pilot as pose
    import rtmw_subjects as subjects

ROOT=Path(__file__).resolve().parents[1]


def select_holdout(data,excluded):
    rows=[];groups=set(excluded)
    for label in (0,1):
        for b,(lo,hi) in enumerate(((0,3),(3,4),(4,float('inf')))):
            pool=sorted([r for r in data['samples'] if r['partition']=='fit' and not r.get('augmentation') and r['label']==label and lo<=r['duration']<hi and r['group'] not in groups],key=lambda r:r['id'])
            random.Random(20261211+10*label+b).shuffle(pool);selected=[]
            for row in pool:
                if row['group'] in groups:continue
                selected.append(dict(row,duration_bin=b));groups.add(row['group'])
                if len(selected)==4:break
            if len(selected)!=4:raise ValueError('Insufficient unused source groups')
            rows.extend(selected)
    return rows


def run(args):
    if pose.sha256(args.data/'dataset.json')!=pose.DATA_SHA:raise ValueError('Wrong dataset')
    pilot=json.loads((args.pilot/'manifest.json').read_text(encoding='utf-8'))
    if pilot['signature']['runtime'].get('pose_color_order')!='RGB':raise ValueError('Require RGB-corrected pilot')
    data=json.loads((args.data/'dataset.json').read_text(encoding='utf-8'))
    rows=pilot['samples'] if args.command=='pilot' else select_holdout(data,{r['group'] for r in pilot['samples']})
    output=args.output/args.command
    signature=dict(protocol='fitguide_subject_check_v1',stage=args.command,policy=subjects.POLICY,
        code_sha256={name:pose.sha256(Path(__file__).with_name(name)) for name in ('rtmw_subjects.py','check_rtmw_subjects.py','rtmw_pose_pilot.py')},
        dataset_sha256=pose.DATA_SHA,selection_seed=20261211 if args.command=='holdout' else 42,
        excluded_groups=sorted({r['group'] for r in pilot['samples']}) if args.command=='holdout' else [],
        samples=[dict(id=r['id'],group=r['group'],sha256=r['sha256']) for r in rows])
    frozen=output/'frozen_policy.json'
    if frozen.exists() and json.loads(frozen.read_text(encoding='utf-8'))!=signature:raise ValueError('Frozen policy/inputs changed; use new output')
    pose.save(frozen,signature)
    estimator=pose.Estimator(args.assets,'cuda') if args.command=='holdout' else None
    runtime=estimator.runtime if estimator else pilot['signature']['runtime']
    pose.save(output/'manifest.json',dict(signature=dict(signature,runtime=runtime),samples=rows))
    decisions={};start=time.monotonic()
    for number,row in enumerate(rows,1):
        name=row['id'].replace(':','_')+'.json'
        if pose.sha256(args.data/row['path'])!=row['sha256']:raise ValueError('Video changed')
        raw_path=args.pilot/'cases'/name if args.command=='pilot' else output/'raw_cases'/name
        if raw_path.exists():raw=json.loads(raw_path.read_text(encoding='utf-8'))
        else:
            began=time.monotonic();indices,images,meta=pose.sampled_frames(args.data/row['path'],row['duration'])
            predictions={index:estimator(image) for index,image in images.items()}
            frames=[dict(frame_index=index,**predictions[index]) for index in indices]
            old_candidates=pose.assign_tracks(frames,meta['width'],meta['height'])
            raw=dict(id=row['id'],source_sha256=row['sha256'],metadata=meta,frame_indices=indices,frames=frames,
                candidates=old_candidates,proposed_track_id=old_candidates[0]['track_id'] if old_candidates else None,
                unique_decoded_frames=len(images),elapsed_seconds=time.monotonic()-began)
            pose.save(raw_path,raw)
        if raw['source_sha256']!=row['sha256']:raise ValueError('Raw pose source changed')
        result=subjects.process_case(raw);result['raw_case_sha256']=pose.sha256(raw_path)
        pose.save(output/'cases'/name,result)
        decisions[row['id']]=dict(track_id=result['proposed_track_id'],approved=result['selection']['pose_enabled'],reviewed=False,
            note='自动规则结果，尚非人工核验。'+result['selection']['reason'],source_sha256=row['sha256'],case_sha256=pose.sha256(output/'cases'/name))
        pose.save(output/'progress.json',dict(completed=number,total=len(rows),last_id=row['id'],elapsed_seconds=time.monotonic()-start))
        print(json.dumps(dict(completed=number,id=row['id'],**result['selection'])),flush=True)
    # This file drives previews only; independent visual judgments live separately.
    pose.save(output/'subject_review.json',decisions);pose.report(output,args.data)
    pose.save(output/'automatic_summary.json',dict(stage=args.command,videos=len(rows),pose_enabled=sum(r['approved'] for r in decisions.values()),
        policy_sha256=pose.sha256(frozen),visual_review_complete=False,formal_training_complete=False,KFE_accuracy_evaluated=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('pilot','holdout'));p.add_argument('--data',type=Path,default=ROOT/'work/md_m2_data');p.add_argument('--assets',type=Path,default=ROOT/'work/rtmw_assets')
    p.add_argument('--pilot',type=Path,default=ROOT/'reports/rtmw_pose_pilot_rgb_20261211');p.add_argument('--output',type=Path,default=ROOT/'reports/rtmw_subjects_v1_20261211')
    run(p.parse_args())
