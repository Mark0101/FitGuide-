"""Local video observability check, without labels, accuracy claims, or retraining."""
import argparse,json,hashlib,html,time,shutil
from pathlib import Path
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
from .pose_features import read_frames,_resize
from .improve_pose import sequence
from .single_arm_baseline import features as arm_features

OUT=Path('reports/phone_validation/2026-11-25')
EDGES=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28)]

def contact(frames,indices,path):
 chosen=np.linspace(0,len(frames)-1,6).round().astype(int)
 page=Image.new('RGB',(960,940),'#172034');d=ImageDraw.Draw(page)
 for slot,k in enumerate(chosen):
  im=Image.fromarray(cv2.cvtColor(frames[k],cv2.COLOR_BGR2RGB));im.thumbnail((312,430))
  x=slot%3*320;y=slot//3*470;page.paste(im,(x,y+26));d.text((x+4,y+5),'frame '+str(indices[k]),fill='white')
 page.save(path)

def run(manifest,preview_only=False,rois=None):
 entries=json.loads(Path(manifest).read_text(encoding='utf-8-sig'));OUT.mkdir(parents=True,exist_ok=True)
 roi_map=json.loads(Path(rois).read_text()) if rois else {};results=[]
 if not preview_only:import mediapipe as mp
 for item in sorted(entries,key=lambda v:v['id']):
  source=Path(item['path']);digest=hashlib.sha256(source.read_bytes()).hexdigest()
  if digest.upper()!=item['sha256'].upper():raise ValueError('Source changed: '+item['id'])
  sid=item['id'];exercise={'row':'barbell_row','press':'overhead_press','squat':'squat'}[sid.split('_')[0]]
  cap=cv2.VideoCapture(str(source));n=int(cap.get(7));fps=cap.get(5);cap.release()
  if n<2 or not np.isfinite(fps) or fps<=0:raise ValueError('Invalid video: '+sid)
  indices=np.linspace(0,n-1,min(96,n)).round().astype(int);frames=list(read_frames(source,'video',96));assert len(frames)==len(indices)
  h,w=frames[0].shape[:2];contact(frames,indices,OUT/(sid+'_original.jpg'))
  if preview_only:print(sid,n,fps,w,h,flush=True);continue
  variants=[('full',1,None)]
  if exercise=='squat':variants += [('heavy',2,None)]+([('heavy_roi',2,roi_map[sid])] if sid in roi_map else [])
  for name,complexity,roi in variants:
   pixels=[];positions=[];visibility=[];inside=[];overlays=[];started=time.perf_counter()
   with mp.solutions.pose.Pose(model_complexity=complexity,min_detection_confidence=.5,min_tracking_confidence=.5) as pose:
    for frame in frames:
     x0,y0,x1,y1=(0,0,w,h) if roi is None else (int(roi[0]*w),int(roi[1]*h),int(roi[2]*w),int(roi[3]*h))
     if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('Invalid ROI')
     result=pose.process(cv2.cvtColor(_resize(frame[y0:y1,x0:x1]),cv2.COLOR_BGR2RGB))
     if result.pose_landmarks and result.pose_world_landmarks:
      lm=result.pose_landmarks.landmark;xy=np.array([(x0+p.x*(x1-x0),y0+p.y*(y1-y0)) for p in lm]);vis=np.array([p.visibility for p in lm]);pos=np.array([(p.x,p.y,p.z) for p in result.pose_world_landmarks.landmark]);ok=np.array([0<p.x<1 and 0<p.y<1 for p in lm])&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h);vis[~ok]=0
     else:xy=np.full((33,2),np.nan);vis=np.zeros(33);pos=np.full((33,3),np.nan);ok=np.zeros(33,dtype=bool)
     pixels.append(xy);positions.append(pos);visibility.append(vis);inside.append(ok);im=frame.copy()
     for a,b in EDGES:
      if np.isfinite(xy[[a,b]]).all() and ok[[a,b]].all():cv2.line(im,tuple(xy[a].astype(int)),tuple(xy[b].astype(int)),(0,220,80) if min(vis[a],vis[b])>=.5 else (0,100,255),2)
     if roi is not None:cv2.rectangle(im,(x0,y0),(x1,y1),(255,180,0),2)
     overlays.append(im)
   raw=dict(pixels=np.array(pixels),positions=np.array(positions),visibility=np.array(visibility),times=indices/fps,width=w,height=h)
   with np.errstate(invalid='ignore',divide='ignore'):
    _,bilateral=sequence(raw,'KIE' if exercise=='squat' else 'Elbow',True)
    _,arm=arm_features(raw)
   detected=np.isfinite(raw['pixels']).any((1,2));row=dict(id=sid,exercise=exercise,model=name,frames=n,fps=fps,width=w,height=h,duration=n/fps,sampled_frames=len(frames),detected=float(detected.mean()),bilateral_quality=float(bilateral.mean()) if exercise!='barbell_row' else None,left_arm=float(arm[0].mean()) if exercise=='overhead_press' else None,right_arm=float(arm[1].mean()) if exercise=='overhead_press' else None,seconds=time.perf_counter()-started,source_sha256=digest)
   if exercise=='overhead_press':good=arm[np.argmax(arm.mean(axis=1))]
   elif exercise=='squat':good=bilateral
   else:
    vis=raw['visibility'];good=np.any([(vis[:,j]>=.5).all(axis=1) for j in [[11,23,25],[12,24,26]]],axis=0)
   row.update(task_observable=float(good.mean()),numerical_gate=bool(good.mean()>=.45 and good.sum()>=4),classification_status='unvalidated_exercise_variant' if sid=='press_a' else 'not_validated',roi=roi)
   v=raw['visibility'];shadow=(v[:,[11,12,23,24]]>=.5).all(1)&(v[:,[25,26,27,28]]>=.3).all(1)&np.isfinite(raw['positions'][:,[11,12,23,24,25,26,27,28]]).all((1,2))
   row['shadow_03_quality']=float(shadow.mean()) if exercise=='squat' else None
   np.savez_compressed(OUT/(sid+'_'+name+'.npz'),**raw,frame_indices=indices,crop_inside=inside)
   contact(overlays,indices,OUT/(sid+'_'+name+'.jpg'))
   video=cv2.VideoWriter(str(OUT/(sid+'_'+name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),len(frames)/(n/fps),(w,h));assert video.isOpened()
   for im in overlays:video.write(im)
   video.release();results.append(row);print(sid,name,'observable',row['task_observable'],flush=True)
 if preview_only:return
 pd.DataFrame(results).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
 (OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 write_report(results)

def write_report(results):
 text='4段视频的本地流程检查；没有动作对错标签，不计算准确率或F1。数值门槛通过不等于骨架正确，也不代表动作正确。动作类型来自文件名和目视检查，不是自动动作识别。划船仅检查可见躯干链，推举按固定一侧统计，KIE保留双侧要求。0.3仅为影子配置，不改变正式门槛。注意：推举A是坐姿哑铃推举，训练集是否覆盖此变式尚未核实，暂不直接给错误分类结论；划船B含剪辑和非划船阶段；两段划船的字幕和偏暗画面影响观察。深蹲ROI由本次目视检查后人工指定，不是自动选人。'
 body='<h1>本批视频姿态检查</h1><p>'+text+'</p>'+pd.DataFrame(results).drop(columns=['source_sha256','roi']).to_html(index=False)
 for r in results:body+='<h2>'+html.escape(r['id']+' / '+r['model'])+'</h2><img style="max-width:100%" src="'+r['id']+'_'+r['model']+'.jpg">'
 (OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px/1.6 system-ui;margin:24px}table{border-collapse:collapse}td,th{padding:5px}img{max-width:100%}</style>'+body,encoding='utf-8')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--preview-only',action='store_true');p.add_argument('--rois');a=p.parse_args();run(a.manifest,a.preview_only,a.rois)
