"""Offline RTMW pilot: exact RGB frame slots, all detections, explicit subject review."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.optimize import linear_sum_assignment

try:
    from .prepare_rtmw_pilot import sha256
except ImportError:
    from prepare_rtmw_pilot import sha256

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL='fitguide_rtmw_pilot_v2_rgb'
DATA_SHA='855d8cbc0d4fa83e37c2a7c3a39abf6156350c965f83f5a8d150bebeaffd9f58'
BODY_EDGES=[(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(15,17),(15,18),(15,19),(16,20),(16,21),(16,22)]
FLIP23=[0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,20,21,22,17,18,19]


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)


def select_pilot(data,count_per_stratum=4):
    chosen=[];groups=set()
    for label in (0,1):
        for duration_bin,(lo,hi) in enumerate([(0,3),(3,4),(4,float('inf'))]):
            candidates=sorted([r for r in data['samples'] if r['partition']=='fit' and not r.get('augmentation') and r['label']==label and lo<=r['duration']<hi],key=lambda r:r['id'])
            random.Random(42+10*label+duration_bin).shuffle(candidates)
            selected=[]
            for row in candidates:
                if row['group'] in groups:continue
                selected.append(dict(row,duration_bin=duration_bin));groups.add(row['group'])
                if len(selected)==count_per_stratum:break
            if len(selected)!=count_per_stratum:raise ValueError('Not enough independent fit sources')
            chosen.extend(selected)
    return chosen


def sampled_frames(path,duration,frames=32):
    cap=cv2.VideoCapture(str(path));images={}
    try:
        fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps<=0 or count<1:raise ValueError('Unreadable video: '+str(path))
        # Same rounding, endpoint exclusion and clamping as train_kfe_video.read_clip.
        indices=np.clip(np.rint(np.linspace(0.,duration,frames,endpoint=False)*fps).astype(int),0,count-1).tolist()
        wanted=set(indices)
        for i in range(max(wanted)+1):
            if not cap.grab():raise ValueError('Cannot decode frame '+str(i))
            if i in wanted:
                ok,frame=cap.retrieve()
                if not ok:raise ValueError('Cannot retrieve frame '+str(i))
                images[i]=frame.copy()
        return indices,images,dict(fps=fps,frame_count=count,width=next(iter(images.values())).shape[1],height=next(iter(images.values())).shape[0])
    finally:cap.release()


def letterbox_points(points,width,height,size=384):
    scale=size/max(width,height);w,h=max(1,round(width*scale)),max(1,round(height*scale));left,top=(size-w)//2,(size-h)//2
    # Pixel-center mapping also accounts for the rounded resized dimensions.
    return (np.asarray(points,dtype=np.float32)+.5)*np.array([w/width,h/height],np.float32)-.5+np.array([left,top],np.float32)


def letterbox_image(image,size=384):
    h,w=image.shape[:2];scale=size/max(w,h);rw,rh=max(1,round(w*scale)),max(1,round(h*scale))
    canvas=np.full((size,size,3),114,np.uint8);left,top=(size-rw)//2,(size-rh)//2
    canvas[top:top+rh,left:left+rw]=cv2.resize(image,(rw,rh),interpolation=cv2.INTER_AREA)
    return canvas


def mirrored_points(points,scores,size=384):
    result=np.asarray(points).copy();result[...,0]=size-1-result[...,0]
    return result[...,FLIP23,:],np.asarray(scores)[...,FLIP23]


def valid_points(points,scores,width,height,threshold=.3):
    p=np.asarray(points);s=np.asarray(scores)
    return np.isfinite(p).all(-1)&np.isfinite(s)&(s>=threshold)&(p[...,0]>=0)&(p[...,0]<width)&(p[...,1]>=0)&(p[...,1]<height)


def leg_coverage(points,scores,width,height):
    v=valid_points(points,scores,width,height)
    return float(np.mean(np.all(v[..., [11,13,15,17]],axis=-1)|np.all(v[..., [12,14,16,20]],axis=-1)))


def iou(a,b):
    a=np.asarray(a);b=np.asarray(b);lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=float(np.maximum(hi-lo,0).prod())
    return inter/max(1.,float((a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod())-inter)


def assign_tracks(frames,width,height):
    tracks={};next_id=0
    for slot,frame in enumerate(frames):
        boxes=frame['bboxes'];active=[t for t in tracks if slot-tracks[t]['last_slot']<=3];used={}
        if active and boxes:
            costs=np.full((len(active),len(boxes)),1e6)
            for i,t in enumerate(active):
                before=np.asarray(tracks[t]['last_box']);center=(before[:2]+before[2:])/2
                for j,b in enumerate(boxes):
                    b=np.asarray(b);overlap=iou(before,b);distance=np.linalg.norm((b[:2]+b[2:])/2-center)/max(1.,np.linalg.norm(before[2:]-before[:2]))
                    if overlap>=.05 or distance<=.35:costs[i,j]=1-overlap+.5*distance
            aa,bb=linear_sum_assignment(costs)
            used={int(j):active[int(i)] for i,j in zip(aa,bb) if costs[i,j]<1e5}
        ids=[]
        for j,b in enumerate(boxes):
            t=used.get(j)
            if t is None:t=next_id;next_id+=1;tracks[t]=dict(slots=[],areas=[],centers=[],points=[],scores=[])
            track=tracks[t];track.update(last_slot=slot,last_box=b);track['slots'].append(slot)
            track['areas'].append(max(0,(b[2]-b[0])*(b[3]-b[1]))/(width*height));track['centers'].append((b[0]+b[2])/(2*width))
            track['points'].append(frame['keypoints'][j][:23]);track['scores'].append(frame['scores'][j][:23]);ids.append(t)
        frame['track_ids']=ids
    candidates=[]
    for t,track in tracks.items():
        coverage=len(track['slots'])/len(frames);legs=leg_coverage(track['points'],track['scores'],width,height)
        score=coverage*(.55+.25*min(1.,np.mean(track['areas'])/.35)+.2*legs)-.08*abs(np.mean(track['centers'])-.5)
        candidates.append(dict(track_id=t,frame_coverage=coverage,leg_coverage=legs,mean_box_area_fraction=float(np.mean(track['areas'])),candidate_score=float(score)))
    candidates.sort(key=lambda r:(-r['candidate_score'],r['track_id']))
    return candidates


class Estimator:
    def __init__(self,assets,device):
        self.reference=json.loads((assets/'reference.json').read_text(encoding='utf-8'))
        for info in self.reference['models'].values():
            if sha256(assets/info['file'])!=info['sha256']:raise ValueError('Pose model checksum mismatch')
        sys.path.insert(0,str(assets/'deps'))
        import torch
        import onnxruntime as ort
        from rtmlib import YOLOX,RTMPose
        torch.set_num_threads(4);cv2.setNumThreads(1)
        if hasattr(ort,'preload_dlls'):ort.preload_dlls()
        self.detector=YOLOX(str(assets/'detector.onnx'),model_input_size=(640,640),score_thr=.5,backend='onnxruntime',device=device)
        self.pose=RTMPose(str(assets/'pose.onnx'),model_input_size=(288,384),to_openpose=False,backend='onnxruntime',device=device)
        if self.pose.session.get_inputs()[0].shape[-2:]!=[384,288]:raise ValueError('Unexpected RTMW ONNX input dimensions')
        providers=[self.detector.session.get_providers(),self.pose.session.get_providers()]
        if device=='cuda' and any('CUDAExecutionProvider' not in p for p in providers):raise RuntimeError('Requested CUDA provider was not activated; do not silently substitute CPU')
        self.runtime=dict(device=device,onnxruntime=ort.__version__,rtmlib='0.0.16',providers=providers,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,pose_color_order='RGB',detector_color_order='BGR')
    def __call__(self,image):
        boxes=np.asarray(self.detector(image),dtype=np.float32).reshape(-1,4);h,w=image.shape[:2]
        if len(boxes):
            boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,w);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,h)
            boxes=boxes[(boxes[:,2]-boxes[:,0]>=16)&(boxes[:,3]-boxes[:,1]>=16)]
        if not len(boxes):return dict(bboxes=[],keypoints=[],scores=[])
        # Official SDK pipeline Normalize.to_rgb=true; rtmlib does not reorder channels.
        points,scores=self.pose(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),bboxes=boxes)
        if points.shape!=(len(boxes),133,2) or scores.shape!=(len(boxes),133):raise ValueError('Expected COCO WholeBody 133 keypoints')
        if not np.isfinite(points).all() or not np.isfinite(scores).all():raise ValueError('Nonfinite RTMW result')
        return dict(bboxes=boxes.tolist(),keypoints=points.tolist(),scores=scores.tolist())


def extract(args):
    if sha256(args.data/'dataset.json')!=DATA_SHA:raise ValueError('KFE manifest differs from the fixed J1 data')
    data=json.loads((args.data/'dataset.json').read_text(encoding='utf-8'));rows=select_pilot(data)
    estimator=Estimator(args.assets,args.device)
    signature=dict(protocol=PROTOCOL,dataset_sha256=DATA_SHA,code_sha256=sha256(Path(__file__)),models=estimator.reference['models'],runtime=estimator.runtime,
        frames=32,detector_score_threshold=.5,keypoint_threshold=.3,selection_seed=42,fit_only=True)
    manifest=args.output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))['signature']!=signature:raise ValueError('Pilot signature changed; use a new output directory')
    save(manifest,dict(signature=signature,samples=rows));start=time.monotonic()
    for number,row in enumerate(rows,1):
        path=args.output/'cases'/(row['id'].replace(':','_')+'.json')
        if sha256(args.data/row['path'])!=row['sha256']:raise ValueError('Video checksum differs: '+row['id'])
        if path.exists():
            cached=json.loads(path.read_text(encoding='utf-8'))
            if cached['source_sha256']!=row['sha256']:raise ValueError('Cached source changed')
            print('REUSE',row['id'],flush=True);continue
        began=time.monotonic();indices,images,meta=sampled_frames(args.data/row['path'],row['duration']);predictions={}
        for i,(index,image) in enumerate(images.items()):
            predictions[index]=estimator(image)
            if i==0:print(json.dumps(dict(id=row['id'],first_frame_done=True,people=len(predictions[index]['bboxes']))),flush=True)
        frames=[dict(frame_index=index,**predictions[index]) for index in indices]
        candidates=assign_tracks(frames,meta['width'],meta['height']);selected=candidates[0]['track_id'] if candidates else None
        result=dict(id=row['id'],source_sha256=row['sha256'],metadata=meta,frame_indices=indices,unique_decoded_frames=len(images),frames=frames,
            candidates=candidates,proposed_track_id=selected,subject_review='pending',persistent_people=sum(c['frame_coverage']>=.25 for c in candidates),
            elapsed_seconds=time.monotonic()-began)
        save(path,result);save(args.output/'progress.json',dict(completed=number,total=len(rows),last_id=row['id'],elapsed_seconds=time.monotonic()-start))
        print(json.dumps(dict(completed=number,total=len(rows),id=row['id'],people=result['persistent_people'],seconds=round(result['elapsed_seconds'],2))),flush=True)
    report(args.output,args.data)


def chosen_pose(case,track_id):
    points=np.zeros((32,23,2),np.float32);scores=np.zeros((32,23),np.float32)
    for i,frame in enumerate(case['frames']):
        if track_id in frame['track_ids']:
            k=frame['track_ids'].index(track_id);points[i]=np.asarray(frame['keypoints'][k])[:23];scores[i]=np.asarray(frame['scores'][k])[:23]
    return points,scores


def report(output,data_root):
    manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8'));review_path=output/'subject_review.json';reviews=json.loads(review_path.read_text(encoding='utf-8')) if review_path.exists() else {}
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16);cards=[];summary=[];overviews=[]
    for row in manifest['samples']:
        case=json.loads((output/'cases'/(row['id'].replace(':','_')+'.json')).read_text(encoding='utf-8'));review=reviews.get(row['id'],{})
        target=review.get('track_id',case['proposed_track_id']);approved=review.get('approved',False);checked=review.get('reviewed',False)
        if target is not None and target not in [c['track_id'] for c in case['candidates']]:raise ValueError('Unknown reviewed track')
        p,s=chosen_pose(case,target);meta=case['metadata'];coverage=leg_coverage(p,s,meta['width'],meta['height'])
        indices,images,_=sampled_frames(data_root/row['path'],row['duration']);sheet=Image.new('RGB',(1152,824),'#edf2f7');draw=ImageDraw.Draw(sheet)
        selected_slots=[0,6,12,19,25,31]
        draw.text((10,3),f"{row['id']} | label={row['label']} | target T{target} | people={case['persistent_people']} | legs={coverage:.0%} | pose_enabled={approved}",font=font,fill='#183342')
        thumbs=[]
        for col,slot in enumerate(selected_slots):
            canvas=Image.fromarray(letterbox_image(cv2.cvtColor(images[indices[slot]],cv2.COLOR_BGR2RGB)));paint=ImageDraw.Draw(canvas)
            frame=case['frames'][slot]
            for k,t in enumerate(frame['track_ids']):
                xy=letterbox_points(np.asarray(frame['keypoints'][k])[:23],meta['width'],meta['height']);mask=valid_points(np.asarray(frame['keypoints'][k])[:23],frame['scores'][k][:23],meta['width'],meta['height'])
                color='#38ff5c' if t==target else '#ffad32';box=letterbox_points(np.asarray(frame['bboxes'][k]).reshape(2,2),meta['width'],meta['height'])
                paint.rectangle(tuple(box.reshape(-1)),outline=color,width=2);paint.text((max(0,float(box[0,0])),max(0,float(box[0,1]))),f'T{t}',fill=color,font=font)
                for a,b in BODY_EDGES:
                    if mask[a] and mask[b]:paint.line([tuple(xy[a]),tuple(xy[b])],fill=color,width=2)
                for j in range(5,23):
                    if mask[j]:x,y=xy[j];paint.ellipse((x-2,y-2,x+2,y+2),fill=color)
            x=(col%3)*384;y=30+(col//3)*397;sheet.paste(canvas,(x,y));draw.text((x+8,y+365),f'slot {slot} / frame {indices[slot]}',font=font,fill='#183342');thumbs.append(canvas)
        name=row['id'].replace(':','_')+'.jpg';folder=output/'preview';folder.mkdir(exist_ok=True);sheet.save(folder/name,quality=90)
        summary.append(dict(id=row['id'],label=row['label'],duration_bin=row['duration_bin'],persistent_people=case['persistent_people'],proposed_track=case['proposed_track_id'],selected_track=target,reviewed=checked,pose_enabled=approved,leg_coverage=coverage,seconds=case['elapsed_seconds'],frame_slots=32,unique_frames=case['unique_decoded_frames']))
        cards.append(f'<article><h2>{html.escape(row["id"])} — T{target}, people={case["persistent_people"]}, leg coverage={coverage:.0%}, reviewed={checked}, pose_enabled={approved}</h2><img src="preview/{name}"><p>{html.escape(review.get("note","Subject review pending; green is the proposed target, orange other tracks."))}</p></article>')
        overviews.append((row['id'],target,coverage,thumbs))
    for page in range(0,len(overviews),4):
        sheet=Image.new('RGB',(1024,4*280),'#edf2f7');draw=ImageDraw.Draw(sheet)
        for r,(ident,target,coverage,thumbs) in enumerate(overviews[page:page+4]):
            draw.text((8,r*280+2),f'{ident} | T{target} | legs={coverage:.0%}',font=font,fill='#183342')
            for c,k in enumerate([0,2,3,5]):im=thumbs[k].resize((250,250));sheet.paste(im,(c*256,r*280+25))
        sheet.save(output/'preview'/f'overview_{page//4+1}.jpg',quality=92)
    result=dict(protocol=PROTOCOL,videos=len(summary),frame_slots=sum(r['frame_slots'] for r in summary),unique_frames=sum(r['unique_frames'] for r in summary),
        strata={f'{y}/{b}':sum(r['label']==y and r['duration_bin']==b for r in summary) for y in (0,1) for b in (0,1,2)},
        reviewed=sum(r['reviewed'] for r in summary),pose_enabled=sum(r['pose_enabled'] for r in summary),multi_person=sum(r['persistent_people']>1 for r in summary),
        mean_leg_coverage=float(np.mean([r['leg_coverage'] for r in summary])),total_extract_seconds=sum(r['seconds'] for r in summary),
        inference_runtime=manifest['signature']['runtime'],KFE_accuracy_evaluated=False,full_dataset_extracted=False,samples=summary)
    save(output/'summary.json',result)
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>RTMW姿态试提取</title><style>body{max-width:1200px;margin:24px auto;font:16px/1.6 system-ui;color:#203040;padding:0 16px}img{max-width:100%}article{border-top:1px solid #ddd;margin-top:24px}pre{white-space:pre-wrap}</style><h1>RTMW 24段训练原片试提取</h1><p>只检查主体、膝脚点与时间对齐，不是KFE效果验收。label=0只表示无KFE标签，不代表整套动作正确。绿色为当前候选主体，橙色为其他轨迹；多人时必须检查举杠者身份，不能把保护者当主体。未完成主体核查的候选不能直接当作可靠姿态。覆盖率只表示原始响应分数过阈值且落点在图内，不是关节准确率；RGB回退视频仍保留在数据集中。</p><pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre>'+''.join(cards)+'</html>'
    (output/'review.html').write_text(page,encoding='utf-8');print('REPORT',output/'review.html',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=('extract','report'));p.add_argument('--assets',type=Path,default=ROOT/'work/rtmw_assets');p.add_argument('--data',type=Path,default=ROOT/'work/md_m2_data');p.add_argument('--output',type=Path,default=ROOT/'reports/rtmw_pose_pilot_rgb_20261211');p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    a=p.parse_args();extract(a) if a.command=='extract' else report(a.output,a.data)
