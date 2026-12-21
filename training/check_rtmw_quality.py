"""Pose quality screening and leg close-ups; diagnostics are not keypoint accuracy."""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
try:
    from . import rtmw_pose_pilot as pose
except ImportError:
    import rtmw_pose_pilot as pose

JOINTS=list(range(11,23))
EDGES=[(11,13),(13,15),(15,17),(15,18),(15,19),(12,14),(14,16),(16,20),(16,21),(16,22)]


def screen(case):
    target=case['selection']['selected_track_id'];meta=case['metadata'];w,h=meta['width'],meta['height']
    p,s=pose.chosen_pose(case,target);valid=pose.valid_points(p,s,w,h)
    present=np.array([target is not None and target in f['track_ids'] for f in case['frames']])
    border=max(2.,.015*min(w,h))
    near=valid&((p[...,0]<border)|(p[...,0]>w-1-border)|(p[...,1]<border)|(p[...,1]>h-1-border))
    step=np.zeros(32);bone_change=np.zeros(32);bottom=np.zeros(32,bool)
    sizes=[]
    for i,f in enumerate(case['frames']):
        if present[i]:
            b=f['bboxes'][f['track_ids'].index(target)];sizes.append(b[3]-b[1]);bottom[i]=b[3]>=h-border
    scale=max(1.,float(np.median(sizes))) if sizes else max(w,h)
    for i in range(1,32):
        # Identical decoded frames are not independent motion observations.
        if case['frame_indices'][i]<=case['frame_indices'][i-1] or not (present[i] and present[i-1]):continue
        common=valid[i,JOINTS]&valid[i-1,JOINTS]
        if common.any():step[i]=float(np.max(np.linalg.norm(p[i,JOINTS][common]-p[i-1,JOINTS][common],axis=1))/scale)
        for a,b in ((11,13),(13,15),(12,14),(14,16)):
            if valid[i,[a,b]].all() and valid[i-1,[a,b]].all():
                now=np.linalg.norm(p[i,a]-p[i,b]);before=np.linalg.norm(p[i-1,a]-p[i-1,b]);bone_change[i]=max(bone_change[i],abs(now-before)/scale)
    flags=[]
    if not case['selection']['pose_enabled']:flags.append('subject_fallback')
    if not present.all():flags.append('missing_subject_slots')
    if bottom.any():flags.append('body_box_touches_bottom')
    if near[:,15:23].any():flags.append('ankle_or_foot_near_image_edge')
    if step.max()>.15:flags.append('large_joint_step_for_review')
    if bone_change.max()>.12:flags.append('projected_bone_change_for_review')
    risks=3*bottom.astype(float)+2*near[:,15:23].any(1)+step*10+bone_change*10+(~present)
    slots=sorted(set([0,6,12,19,25,31]+np.argsort(-risks,kind='stable')[:2].tolist()))
    return dict(pose_enabled=bool(case['selection']['pose_enabled']),subject_slots=int(present.sum()),
        knee_point_presence=float(valid[:,13:15].mean()),ankle_point_presence=float(valid[:,15:17].mean()),foot_point_presence=float(valid[:,17:23].mean()),
        near_edge_foot_slots=np.flatnonzero(near[:,15:23].any(1)).tolist(),box_bottom_slots=np.flatnonzero(bottom).tolist(),
        max_joint_step_body_fraction=float(step.max()),max_bone_change_body_fraction=float(bone_change.max()),
        flags=flags,review_slots=slots,review_priority=float(risks.max()),keypoint_accuracy_evaluated=False)


def crop_leg(image,frame,target):
    h,w=image.shape[:2]
    if target in frame['track_ids']:
        k=frame['track_ids'].index(target);b=np.asarray(frame['bboxes'][k]);bw,bh=b[2]-b[0],b[3]-b[1]
        x0=max(0,int(b[0]-.15*bw));x1=min(w,int(b[2]+.15*bw)+1)
        y0=max(0,int(b[1]+.25*bh));y1=min(h,int(b[3]+.1*bh)+1)
    else:x0,y0,x1,y1=0,0,w,h
    if x1<=x0 or y1<=y0:raise ValueError('Invalid crop')
    crop=image[y0:y1,x0:x1].copy();scale=min(250/crop.shape[1],250/crop.shape[0]);rw,rh=max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))
    canvas=np.full((250,250,3),114,np.uint8);left,top=(250-rw)//2,(250-rh)//2
    canvas[top:top+rh,left:left+rw]=cv2.resize(crop,(rw,rh),interpolation=cv2.INTER_AREA)
    if target in frame['track_ids']:
        p=np.asarray(frame['keypoints'][k])[:23];s=np.asarray(frame['scores'][k])[:23];valid=pose.valid_points(p,s,w,h)
        xy=(p-[x0,y0])*[rw/(x1-x0),rh/(y1-y0)]+[left,top]
        for a,b in EDGES:
            if valid[a] and valid[b]:cv2.line(canvas,tuple(xy[a].astype(int)),tuple(xy[b].astype(int)),(255,230,30) if a in (11,13,15) else (30,180,255),2)
        for j in JOINTS:
            if valid[j]:
                x,y=xy[j].astype(int)
                if 0<=x<250 and 0<=y<250:
                    color=(255,230,30) if j in (11,13,15,17,18,19) else (30,180,255)
                    cv2.circle(canvas,(x,y),3,color,-1)
                    if j<17:cv2.putText(canvas,str(j),(x+3,y-3),cv2.FONT_HERSHEY_SIMPLEX,.38,color,1)
    return Image.fromarray(cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB))


def run(args):
    if pose.sha256(args.data/'dataset.json')!=pose.DATA_SHA:raise ValueError('Dataset changed')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15);rows=[];tiles=[];cards=[]
    for stage in ('pilot','holdout'):
        root=args.source/stage;m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
        review=json.loads((root/'visual_review.json').read_text(encoding='utf-8'))['samples']
        for row in m['samples']:
            name=row['id'].replace(':','_');file=root/'cases'/(name+'.json');case=json.loads(file.read_text(encoding='utf-8'))
            if row['partition']!='fit' or pose.sha256(file)!=review[row['id']]['case_sha256']:raise ValueError('Unreviewed or changed subject case')
            if pose.sha256(args.data/row['path'])!=row['sha256']:raise ValueError('Source video changed')
            result=screen(case);result.update(id=row['id'],stage=stage,label=row['label'],case_sha256=pose.sha256(file))
            indices,images,_=pose.sampled_frames(args.data/row['path'],row['duration'])
            if indices!=case['frame_indices']:raise ValueError('Sampling mismatch')
            slots=result['review_slots'];sheet=Image.new('RGB',(1000,32+280*((len(slots)+3)//4)),'#edf2f7');draw=ImageDraw.Draw(sheet)
            draw.text((4,3),row['id']+' | '+','.join(result['flags']),font=font,fill='#193040');thumbs={}
            for col,slot in enumerate(slots):
                im=crop_leg(images[indices[slot]],case['frames'][slot],case['selection']['selected_track_id']);x=(col%4)*250;y=32+(col//4)*280;sheet.paste(im,(x,y));draw.text((x+3,y+251),f'slot {slot} / frame {indices[slot]}',font=font,fill='#193040');thumbs[slot]=im
            folder=args.output/'preview';folder.mkdir(parents=True,exist_ok=True);sheet.save(folder/(name+'.jpg'),quality=93)
            tiles.append((row['id'],result['flags'],[thumbs[i] for i in (0,12,19,31)]));rows.append(result)
            cards.append(f'<article><h2>{html.escape(row["id"])}</h2><p>{html.escape(", ".join(result["flags"]))}</p><img src="preview/{name}.jpg"></article>')
    for page in range(0,len(tiles),4):
        sheet=Image.new('RGB',(1000,4*285),'#edf2f7');draw=ImageDraw.Draw(sheet)
        for i,(ident,flags,thumbs) in enumerate(tiles[page:page+4]):
            draw.text((3,i*285+2),ident+' | '+','.join(flags),font=font,fill='#193040')
            for j,im in enumerate(thumbs):sheet.paste(im,(j*250,i*285+30))
        sheet.save(args.output/'preview'/f'overview_{page//4+1}.jpg',quality=93)
    result=dict(protocol='fitguide_pose_quality_screen_v1',videos=len(rows),samples=rows,code_sha256=pose.sha256(Path(__file__)),
        screening_only=True,keypoint_accuracy_evaluated=False,fusion_training_allowed=False,
        flag_counts={flag:sum(flag in r['flags'] for r in rows) for flag in sorted({f for r in rows for f in r['flags']})})
    pose.save(args.output/'screening.json',result)
    page='<!doctype html><meta charset="utf-8"><title>骨架有效性检查</title><style>body{max-width:1050px;margin:24px auto;font:16px/1.6 system-ui}img{max-width:100%}article{border-top:1px solid #ddd}</style><h1>48段骨架有效性检查</h1><p>蓝色为左侧11髋/13膝/15踝，橙色为右侧12髋/14膝/16踝；脚部17–22点仅画点。身体左右指关节定义，不是画面左右。每段含固定6帧及风险位置。指标只用于筛查，不能解释为准确率；二维投影骨长变化不自动表示错误，不按膝角或KFE标签删除点。</p>'+''.join(cards)
    (args.output/'review.html').write_text(page,encoding='utf-8');print(json.dumps(dict(videos=len(rows),flag_counts=result['flag_counts'],report=str(args.output/'review.html'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=pose.ROOT/'reports/rtmw_subjects_v2_20261211');p.add_argument('--data',type=Path,default=pose.ROOT/'work/md_m2_data');p.add_argument('--output',type=Path,default=pose.ROOT/'reports/rtmw_quality_20261211')
    run(p.parse_args())
