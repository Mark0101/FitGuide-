"""Verify the full cache and prepare a fit-only, new-source visual audit queue."""
import argparse
import copy
import html
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image,ImageDraw,ImageFont
try:
    from . import rtmw_pose_pilot as pose
    from .check_rtmw_quality import crop_leg
except ImportError:
    import rtmw_pose_pilot as pose
    from check_rtmw_quality import crop_leg


def audit_queue(records,excluded_groups):
    selected=[];groups=set(excluded_groups)
    for label in (0,1):
        pool=[r for r in records if r['partition']=='fit' and r['label']==label and r['group'] not in groups]
        rank=lambda r:(-r.get('audit_risk_score',r['diagnostics']['review_priority']),r['id'])
        disabled=sorted([r for r in pool if not r['quality_enabled']],key=rank)
        enabled=sorted([r for r in pool if r['quality_enabled']],key=rank)
        chosen=[]
        for candidates,limit in ((disabled,4),(enabled,8)):
            count=0
            for r in candidates:
                if r['group'] in groups:continue
                chosen.append(dict(r,audit_reason='fallback_review' if not r['quality_enabled'] else 'high_risk_review'));groups.add(r['group']);count+=1
                if count==limit:break
        remaining=sorted(pool,key=lambda r:r['id']);random.Random(20261212+label).shuffle(remaining)
        for r in remaining:
            if len(chosen)==16:break
            if r['group'] in groups:continue
            chosen.append(dict(r,audit_reason='random_review'));groups.add(r['group'])
        selected.extend(chosen)
    return selected


def run(args):
    manifest=json.loads((args.cache/'manifest.json').read_text(encoding='utf-8'));protocol=json.loads((args.cache/'protocol.json').read_text(encoding='utf-8'))
    if protocol['scope']!='all_1378_originals' or len(manifest['samples'])!=1378 or manifest['status']!='cache_complete_pending_review':raise ValueError('Require completed full-original cache')
    if pose.sha256(args.data/'dataset.json')!=protocol['dataset_sha256']:raise ValueError('Dataset changed')
    rows={r['id']:r for r in json.loads((args.data/'dataset.json').read_text(encoding='utf-8'))['samples'] if not r.get('augmentation')}
    for name,h in protocol['code_sha256'].items():
        if pose.sha256(args.cache/'sources'/name)!=h:raise ValueError('Frozen extraction source changed')
    records=manifest['samples'];zero=0
    if len({r['id'] for r in records})!=1378 or {r['id'] for r in records}!=set(rows):raise ValueError('Missing or duplicate original IDs')
    for r in records:
        if r['id'] not in rows or r['source_sha256']!=rows[r['id']]['sha256'] or any(r[k]!=rows[r['id']][k] for k in ('partition','label','group')):raise ValueError('Unexpected sample')
        for key in ('raw','case','pose','flip'):
            if r.get(key) and pose.sha256(args.cache/r[key])!=r[key+'_sha256']:raise ValueError('Cache artifact changed')
        with np.load(args.cache/r['pose'],allow_pickle=False) as a:
            if a['points'].shape!=(32,23,2) or a['scores'].shape!=(32,23) or a['mask'].shape!=(32,23) or a['mask'].dtype!=bool or a['frame_indices'].shape!=(32,):raise ValueError('Unexpected pose shape')
            if not np.isfinite(a['points']).all() or not np.isfinite(a['scores']).all():raise ValueError('Nonfinite cache')
            if a['points'][~a['mask']].any() or a['scores'][~a['mask']].any():raise ValueError('Masked points not zero')
            if not r['quality_enabled']:
                if a['mask'].any():raise ValueError('Fallback cache contains pose')
                zero+=1
            r['kept_lower_body_point_fraction']=float(a['mask'][:,11:23].mean())
            r['audit_risk_score']=r['diagnostics']['review_priority']+3*(1-r['kept_lower_body_point_fraction'])
    excluded=set()
    for stage in ('pilot','holdout'):
        m=json.loads((pose.ROOT/'reports/rtmw_subjects_v2_20261211'/stage/'manifest.json').read_text(encoding='utf-8'))
        excluded.update(r['group'] for r in m['samples'])
    queue=audit_queue(records,excluded);pose.save(args.output/'audit_queue.json',dict(samples=queue,fit_only=True,excluded_prior_source_groups=sorted(excluded),selection_seed=20261212,code_sha256=pose.sha256(Path(__file__))))
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14);cards=[];overviews=[]
    for r in queue:
        row=rows[r['id']];case=json.loads((args.cache/r['case']).read_text(encoding='utf-8'));indices,images,_=pose.sampled_frames(args.data/row['path'],row['duration'])
        if indices!=case['frame_indices']:raise ValueError('Audit frame mismatch')
        with np.load(args.cache/r['pose'],allow_pickle=False) as a:mask=a['mask'].copy()
        target=case['selection']['selected_track_id']
        if target is None:target=case['proposed_track_id']
        if target is None and case['candidates']:target=case['candidates'][0]['track_id']
        slots=r['diagnostics']['review_slots'];sheet=Image.new('RGB',(1000,32+280*((len(slots)+3)//4)*2),'#edf2f7');draw=ImageDraw.Draw(sheet);thumbs={}
        draw.text((3,2),r['id']+' | '+r['audit_reason']+' | candidate='+str(r['quality_enabled']),font=font,fill='#193040')
        half=280*((len(slots)+3)//4)
        for col,slot in enumerate(slots):
            frame=case['frames'][slot];after=copy.deepcopy(frame)
            if target in after['track_ids']:
                k=after['track_ids'].index(target)
                for j in range(23):
                    if not mask[slot,j]:after['scores'][k][j]=0
            for offset,item,label in ((0,frame,'raw'),(half,after,'masked')):
                im=crop_leg(images[indices[slot]],item,target);x=(col%4)*250;y=32+(col//4)*280+offset;sheet.paste(im,(x,y));draw.text((x+3,y+251),f'slot {slot} / {label}',font=font,fill='#193040')
                if label=='masked':thumbs[slot]=im
        folder=args.output/'preview';folder.mkdir(parents=True,exist_ok=True);name=r['id'].replace(':','_')+'.jpg';sheet.save(folder/name,quality=92)
        overviews.append((r['id'],r['quality_enabled'],[thumbs[i] for i in (0,12,19,31)]))
        cards.append(f'<article><h2>{html.escape(r["id"])}</h2><p>{r["audit_reason"]}; 自动候选={r["quality_enabled"]}，不是已验收</p><img src="preview/{name}"></article>')
    for page in range(0,len(overviews),4):
        sheet=Image.new('RGB',(1000,1140),'#edf2f7');draw=ImageDraw.Draw(sheet)
        for i,(ident,enabled,thumbs) in enumerate(overviews[page:page+4]):
            draw.text((3,i*285+2),ident+' | candidate='+str(enabled),font=font,fill='#193040')
            for j,im in enumerate(thumbs):sheet.paste(im,(j*250,i*285+30))
        sheet.save(args.output/'preview'/f'overview_{page//4+1}.jpg',quality=92)
    result=dict(videos=1378,cache_hashes_verified=True,zero_fallback_videos=zero,audit_queue_videos=len(queue),
        by_partition=manifest['by_partition'],by_label=manifest['by_label'],candidate_rate_is_not_accuracy=True,
        by_partition_label={part:{str(y):dict(videos=sum(r['partition']==part and r['label']==y for r in records),
            subject_candidates=sum(r['partition']==part and r['label']==y and r['subject_enabled'] for r in records),
            quality_candidates=sum(r['partition']==part and r['label']==y and r['quality_enabled'] for r in records)) for y in (0,1)} for part in manifest['by_partition']},
        fusion_training_allowed=False,formal_training_ready=False,visual_audit_complete=False,
        cache_manifest_sha256=pose.sha256(args.cache/'manifest.json'),report_code_sha256=pose.sha256(Path(__file__)))
    pose.save(args.output/'summary.json',result)
    page='<!doctype html><meta charset="utf-8"><title>全量骨架质量核查</title><style>body{max-width:1050px;margin:24px auto;font:16px/1.6 system-ui}img{max-width:100%}article{border-top:1px solid #ddd}pre{white-space:pre-wrap}</style><h1>1378段姿态缓存与训练原片审核队列</h1><p>上半为原始点，下半为筛查后。全部审核片段来自fit新来源，类别标签不在图中显示。空骨架代表回退或缺失，不删除视频。候选可用率不是准确率，融合训练仍关闭。</p><pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre>'+''.join(cards)
    (args.output/'review.html').write_text(page,encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=pose.ROOT/'work/rtmw_full_quality_20261211');p.add_argument('--data',type=Path,default=pose.ROOT/'work/md_m2_data');p.add_argument('--output',type=Path,default=pose.ROOT/'reports/rtmw_full_quality_20261211');run(p.parse_args())
