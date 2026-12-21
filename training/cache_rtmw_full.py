"""Resumable full-original pose/flip cache, with fusion disabled pending quality review."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import time
import traceback
import cv2
import numpy as np
try:
    from . import rtmw_pose_pilot as pose,rtmw_subjects as subjects
    from .rtmw_runtime import estimator,OPTIONS
    from .check_rtmw_flip import unflip,consistency_mask
    from .check_rtmw_quality import screen
    from .apply_rtmw_quality_review import review_mask
except ImportError:
    import rtmw_pose_pilot as pose,rtmw_subjects as subjects
    from rtmw_runtime import estimator,OPTIONS
    from check_rtmw_flip import unflip,consistency_mask
    from check_rtmw_quality import screen
    from apply_rtmw_quality_review import review_mask

PARTS={'fit':794,'development':170,'calibration':171,'external_validation':243}
CODE=('cache_rtmw_full.py','rtmw_runtime.py','rtmw_pose_pilot.py','rtmw_subjects.py','check_rtmw_flip.py','check_rtmw_quality.py','apply_rtmw_quality_review.py')


@contextmanager
def output_lock(output):
    output.mkdir(parents=True,exist_ok=True)
    with (output/'runner.lock').open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        if __import__('os').name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:yield
            finally:fcntl.flock(f.fileno(),fcntl.LOCK_UN)


def original_rows(data):
    if data.get('formal_test_included',False):raise ValueError('Formal test is not allowed')
    rows=[r for r in data['samples'] if not r.get('augmentation')]
    if Counter(r['partition'] for r in rows)!=Counter(PARTS):raise ValueError('Expected fixed 1378 originals')
    if len({r['id'] for r in rows})!=1378 or any(r['label'] not in (0,1) for r in rows):raise ValueError('Invalid labels/IDs')
    return rows


def known_sources(root):
    sources={}
    for stage in ('pilot','holdout'):
        folder=root/'reports/rtmw_subjects_v2_20261211'/stage
        frozen=json.loads((folder/'frozen_policy.json').read_text(encoding='utf-8'))
        for name,h in frozen['code_sha256'].items():
            if pose.sha256(Path(__file__).with_name(name))!=h:raise ValueError('Subject pilot implementation changed')
        manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        for r in manifest['samples']:
            name=r['id'].replace(':','_')+'.json';case=folder/'cases'/name
            raw=root/('reports/rtmw_pose_pilot_rgb_20261211/cases' if stage=='pilot' else 'reports/rtmw_subjects_v2_20261211/holdout/raw_cases')/name
            c=json.loads(case.read_text(encoding='utf-8'))
            if pose.sha256(raw)!=c['raw_case_sha256']:raise ValueError('Pilot raw case changed')
            flip=root/'work/rtmw_quality_cache_48/flip_cases'/(r['id'].replace(':','_')+'.npz')
            sources[r['id']]=dict(raw=str(raw),raw_sha256=pose.sha256(raw),case=str(case),case_sha256=pose.sha256(case),
                flip=str(flip) if flip.exists() else None,flip_sha256=pose.sha256(flip) if flip.exists() else None,source_sha256=r['sha256'])
    return sources


def arrays_for(case,alternative,alternative_scores,decision=None):
    meta=case['metadata'];p,s=pose.chosen_pose(case,case['selection']['selected_track_id']);heights=[]
    for f in case['frames']:
        t=case['selection']['selected_track_id']
        if t is not None and t in f['track_ids']:
            b=f['bboxes'][f['track_ids'].index(t)];heights.append(b[3]-b[1])
    mask,dist=consistency_mask(p,s,alternative,alternative_scores,meta['width'],meta['height'],float(np.median(heights)) if heights else 1.)
    if not case['selection']['pose_enabled']:mask[:]=False
    if decision is not None:mask=review_mask(mask,decision)
    legs=mask[:,[11,13,15,17]].all(1)|mask[:,[12,14,16,20]].all(1)
    enabled=bool(case['selection']['pose_enabled'] and legs.sum()>=16)
    if not enabled:mask[:]=False
    coords=pose.letterbox_points(p,meta['width'],meta['height'])/384;coords[~mask]=0
    return coords.astype(np.float32),np.where(mask,s,0).astype(np.float32),mask,enabled,int(legs.sum()),dist


def checked_record(output,row):
    record_path=output/'records'/(row['id'].replace(':','_')+'.json')
    if not record_path.exists():return None
    r=json.loads(record_path.read_text(encoding='utf-8'))
    if r['source_sha256']!=row['sha256'] or r['partition']!=row['partition'] or r['label']!=row['label']:raise ValueError('Resume source differs')
    for key in ('raw','case','pose','flip'):
        if r.get(key) and pose.sha256(output/r[key])!=r[key+'_sha256']:raise ValueError('Cached artifact changed: '+key)
    return r


def summary(records,total,status):
    return dict(status=status,completed=len(records),total=total,quality_candidates=sum(r['quality_enabled'] for r in records),
        by_partition={p:dict(videos=sum(r['partition']==p for r in records),quality_candidates=sum(r['partition']==p and r['quality_enabled'] for r in records)) for p in PARTS},
        by_label={str(y):dict(videos=sum(r['label']==y for r in records),quality_candidates=sum(r['label']==y and r['quality_enabled'] for r in records)) for y in (0,1)},
        fusion_training_allowed=False,formal_training_ready=False,keypoint_accuracy_evaluated=False)


def run(args):
    with output_lock(args.output):
        if pose.sha256(args.data/'dataset.json')!=pose.DATA_SHA:raise ValueError('Dataset changed')
        all_rows=original_rows(json.loads((args.data/'dataset.json').read_text(encoding='utf-8')))
        rows=all_rows[:args.limit] if args.limit else all_rows
        root=pose.ROOT;known=known_sources(root);review_path=root/'reports/rtmw_quality_20261211/visual_review.json'
        decisions=json.loads(review_path.read_text(encoding='utf-8'))['samples']
        frozen=dict(protocol='fitguide_full_pose_quality_v1',dataset_sha256=pose.DATA_SHA,scope='partial_check' if args.limit else 'all_1378_originals',
            code_sha256={n:pose.sha256(Path(__file__).with_name(n)) for n in CODE},subject_policy=subjects.POLICY,execution_options=OPTIONS,
            quality=dict(max_flip_distance_body_fraction=.05,edge_fraction=.015,minimum_leg_frames=16),
            assets_sha256=pose.sha256(args.assets/'reference.json'),review_sha256=pose.sha256(review_path),known_sources=known,
            samples=[dict(id=r['id'],sha256=r['sha256'],partition=r['partition'],label=r['label']) for r in rows],
            fusion_training_allowed=False,formal_test_included=False)
        config=args.output/'protocol.json'
        if config.exists() and json.loads(config.read_text(encoding='utf-8'))!=frozen:raise ValueError('Frozen full-cache protocol changed; use new output')
        pose.save(config,frozen)
        for name in CODE:
            dest=args.output/'sources'/name;dest.parent.mkdir(exist_ok=True);dest.write_bytes(Path(__file__).with_name(name).read_bytes())
        records=[];engine=None;start=time.monotonic();new=0
        pose.save(args.output/'state.json',dict(summary(records,len(rows),'running'),runner_active=True))
        try:
            for row in rows:
                video=args.data/row['path']
                if pose.sha256(video)!=row['sha256']:raise ValueError('Video changed: '+row['id'])
                previous=checked_record(args.output,row)
                if previous:records.append(previous);continue
                if (args.output/'pause.request').exists():
                    pose.save(args.output/'state.json',dict(summary(records,len(rows),'paused'),runner_active=False));return
                began=time.monotonic();name=row['id'].replace(':','_');raw_path=args.output/'raw_cases'/(name+'.json');case_path=args.output/'cases'/(name+'.json')
                prior=known.get(row['id']);images=None
                if prior:
                    if prior['source_sha256']!=row['sha256']:raise ValueError('Pilot source mismatch')
                    for target,key in ((raw_path,'raw'),(case_path,'case')):
                        if pose.sha256(prior[key])!=prior[key+'_sha256']:raise ValueError('Imported pilot changed')
                        target.parent.mkdir(exist_ok=True);target.write_bytes(Path(prior[key]).read_bytes())
                    case=json.loads(case_path.read_text(encoding='utf-8'))
                elif case_path.exists():
                    case=json.loads(case_path.read_text(encoding='utf-8'))
                    if case['source_sha256']!=row['sha256']:raise ValueError('Partial case source changed')
                else:
                    if raw_path.exists():raw=json.loads(raw_path.read_text(encoding='utf-8'))
                    else:
                        if engine is None:engine=estimator(args.assets);pose.save(args.output/'runtime.json',engine.runtime)
                        indices,images,meta=pose.sampled_frames(video,row['duration']);predictions={i:engine(im) for i,im in images.items()}
                        raw=dict(id=row['id'],source_sha256=row['sha256'],metadata=meta,frame_indices=indices,frames=[dict(frame_index=i,**predictions[i]) for i in indices],
                            unique_decoded_frames=len(images),elapsed_seconds=time.monotonic()-began)
                        pose.save(raw_path,raw)
                    if raw['source_sha256']!=row['sha256']:raise ValueError('Partial raw source changed')
                    case=subjects.process_case(raw);case['raw_case_sha256']=pose.sha256(raw_path);pose.save(case_path,case)
                case_sha=pose.sha256(case_path);flip_path=args.output/'flip_cases'/(name+'.npz');alt=np.zeros((32,23,2),np.float32);alt_scores=np.zeros((32,23),np.float32)
                if case['selection']['pose_enabled']:
                    if not flip_path.exists() and prior and prior['flip']:
                        if pose.sha256(prior['flip'])!=prior['flip_sha256']:raise ValueError('Imported flip changed')
                        flip_path.parent.mkdir(exist_ok=True);flip_path.write_bytes(Path(prior['flip']).read_bytes())
                    if flip_path.exists():
                        with np.load(flip_path,allow_pickle=False) as a:
                            if a['case_sha256'].item()!=case_sha:raise ValueError('Flip case mismatch')
                            alt=a['points'];alt_scores=a['scores']
                    else:
                        if engine is None:engine=estimator(args.assets);pose.save(args.output/'runtime.json',engine.runtime)
                        if images is None:
                            indices,images,_=pose.sampled_frames(video,row['duration'])
                            if indices!=case['frame_indices']:raise ValueError('Frame mismatch')
                        w=case['metadata']['width']
                        for slot,f in enumerate(case['frames']):
                            t=case['selection']['selected_track_id']
                            if t not in f['track_ids']:continue
                            b=f['bboxes'][f['track_ids'].index(t)];box=np.array([w-b[2],b[1],w-b[0],b[3]])
                            im=cv2.cvtColor(cv2.flip(images[case['frame_indices'][slot]],1),cv2.COLOR_BGR2RGB)
                            p,s=engine.pose(im,bboxes=box[None]);alt[slot],alt_scores[slot]=unflip(p[0,:23],s[0,:23],w)
                        flip_path.parent.mkdir(exist_ok=True)
                        temp=flip_path.with_suffix('.partial')
                        with temp.open('wb') as f:np.savez_compressed(f,points=alt,scores=alt_scores,case_sha256=np.array(case_sha))
                        temp.replace(flip_path)
                decision=decisions.get(row['id'])
                if decision and decision['case_sha256']!=case_sha:raise ValueError('Manual annotation case changed')
                points,scores,mask,enabled,leg_frames,distance=arrays_for(case,alt,alt_scores,decision)
                target=args.output/'poses'/(name+'.npz');target.parent.mkdir(exist_ok=True);temp=target.with_suffix('.partial')
                with temp.open('wb') as f:np.savez_compressed(f,points=points,scores=scores,mask=mask,frame_indices=np.asarray(case['frame_indices']))
                temp.replace(target);diagnostic=screen(case)
                r=dict(id=row['id'],group=row['group'],partition=row['partition'],label=row['label'],source_sha256=row['sha256'],
                    subject_enabled=case['selection']['pose_enabled'],quality_enabled=enabled,usable_leg_frames=leg_frames,
                    manual_reviewed=decision is not None,origin='reused_48_pilot' if prior else 'new_full_extraction',
                    diagnostics=diagnostic,seconds=time.monotonic()-began)
                for key,path in (('raw',raw_path),('case',case_path),('pose',target),('flip',flip_path)):
                    r[key]=path.relative_to(args.output).as_posix() if path.exists() else None;r[key+'_sha256']=pose.sha256(path) if path.exists() else None
                pose.save(args.output/'records'/(name+'.json'),r);records.append(r);new+=1
                state=dict(summary(records,len(rows),'running'),runner_active=True,new_videos=new,last_id=row['id'],elapsed_seconds=time.monotonic()-start)
                pose.save(args.output/'state.json',state)
                if len(records)%10==0 or len(records)==len(rows):print(json.dumps(state),flush=True)
            pose.save(args.output/'manifest.json',dict(protocol_sha256=pose.sha256(config),samples=records,**summary(records,len(rows),'cache_complete_pending_review')))
            pose.save(args.output/'state.json',dict(summary(records,len(rows),'cache_complete_pending_review'),runner_active=False,elapsed_seconds=time.monotonic()-start))
            print('CACHE_COMPLETE_PENDING_QUALITY_REVIEW',args.output,flush=True)
        except BaseException as e:
            pose.save(args.output/'state.json',dict(summary(records,len(rows),'failed'),runner_active=False,error=type(e).__name__,message=str(e)))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=pose.ROOT/'work/md_m2_data');p.add_argument('--assets',type=Path,default=pose.ROOT/'work/rtmw_assets');p.add_argument('--output',type=Path,default=pose.ROOT/'work/rtmw_full_quality_20261211');p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.limit is not None and not 1<=a.limit<=1378:p.error('limit must be 1..1378')
    run(a)
