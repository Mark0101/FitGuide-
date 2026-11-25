"""Fixed small pose reference set, independent human review, and pose comparison."""
import argparse,json,hashlib,time,shutil
from pathlib import Path
import cv2,numpy as np,pandas as pd
from .pose_features import cache_name,read_frames,_resize
OUT=Path('reports/next_stage'); REF=OUT/'reference'; CACHE=Path('data/processed/pose_v4_probe')
JOINTS={'KIE':[23,24,25,26,27,28,11,12],'Elbow':[11,12,13,14,15,16,23,24]}


def prepare():
 REF.mkdir(parents=True,exist_ok=True)
 m=pd.read_csv('data/processed/fitness_aqa_manifest.csv');old=set(pd.read_csv('reports/kie_elbow_diagnosis/reviewed_40.csv').sample_id)
 m=m[m.error_code.isin(JOINTS)&m.split.isin(['train','valid'])&~m.sample_id.isin(old)].sort_values('sample_id')
 selected=m.groupby(['error_code','split','label'],group_keys=False).sample(n=3,random_state=2026).sort_values(['error_code','split','sample_id'])
 assert len(selected)==24
 selected.to_csv(REF/'clips.csv',index=False,encoding='utf-8-sig')
 items=[]
 for r in selected.itertuples():
  with np.load(Path('data/processed/pose_v3')/cache_name(r.sample_id)) as z:
   pixels=z['pixels'];visibility=z['visibility'];indices=z['frame_indices'];width=int(z['width']);height=int(z['height'])
  path=Path('data/raw/fitness_aqa/labeled')/r.source_path;cap=cv2.VideoCapture(str(path))
  for phase in [.1,.5,.9]:
   k=int(round(phase*(len(indices)-1)));index=int(indices[k]);cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read();assert ok
   key=r.sample_id.replace(':','_')+f'_{index}'
   cv2.imwrite(str(REF/(key+'.jpg')),frame)
   draft={str(j):{'x':float(pixels[k,j,0]),'y':float(pixels[k,j,1]),'visibility':float(visibility[k,j])} for j in JOINTS[r.error_code] if np.isfinite(pixels[k,j]).all()}
   items.append(dict(id=key,sample_id=r.sample_id,code=r.error_code,split=r.split,frame_index=index,width=width,height=height,joints=JOINTS[r.error_code],draft=draft,image=key+'.jpg'))
  cap.release()
 (REF/'manifest.json').write_text(json.dumps({'version':1,'items':items},ensure_ascii=False),encoding='utf-8')
 template=Path('training/reference_editor.html').read_text(encoding='utf-8')
 (REF/'review.html').write_text(template.replace('__DATA__',json.dumps(items,ensure_ascii=False)),encoding='utf-8')
 print('24 clips / 72 frames ready; annotations are NOT ground truth until human-reviewed.')


def validate_annotations(path,frame_list=None):
 data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
 manifest=json.loads((REF/'manifest.json').read_text(encoding='utf-8'))['items']
 if frame_list is not None:
  selected=json.loads(Path(frame_list).read_text(encoding='utf-8-sig'))
  known={i['id'] for i in manifest}
  if not isinstance(selected,list) or not selected or any(not isinstance(v,str) for v in selected) or len(set(selected))!=len(selected) or not set(selected)<=known:raise ValueError('Invalid frame list')
  manifest=[i for i in manifest if i['id'] in selected]
 if data.get('version')!=1:raise ValueError('Annotation version mismatch')
 records=data.get('annotations',{});missing=[]
 for item in manifest:
  a=records.get(item['id'],{})
  if a.get('reviewed') is not True:missing.append(item['id']);continue
  bbox=a.get('bbox',[])
  if not isinstance(bbox,list) or len(bbox)!=4 or not (0<=bbox[0]<bbox[2]<=item['width'] and 0<=bbox[1]<bbox[3]<=item['height']):raise ValueError('Invalid bbox: '+item['id'])
  for j in item['joints']:
   p=a.get('points',{}).get(str(j),{})
   if p.get('status') not in ['visible','occluded','outside','uncertain']:raise ValueError('Missing joint state: '+item['id'])
   if p['status']=='visible' and not (0<=p.get('x',-1)<item['width'] and 0<=p.get('y',-1)<item['height']):raise ValueError('Invalid point: '+item['id'])
 if missing:raise ValueError(f'{len(missing)}/{len(manifest)} frames still need review; first: {missing[0]}')
 return manifest,records


def probe(annotations=None):
 import mediapipe as mp
 CACHE.mkdir(parents=True,exist_ok=True)
 clips=pd.read_csv(REF/'clips.csv');rois={}
 if annotations:
  items,records=validate_annotations(annotations)
  for sid,g in pd.DataFrame(items).groupby('sample_id'):
   boxes=np.array([records[r.id]['bbox'] for r in g.itertuples()]);w=g.width.iloc[0];h=g.height.iloc[0]
   # One locked subject region per clip. This is human-assisted, never automatic selection.
   x0,y0=boxes[:,:2].min(axis=0);x1,y1=boxes[:,2:].max(axis=0)
   dx=(x1-x0)*.1;dy=(y1-y0)*.1
   rois[sid]=[max(0,(x0-dx)/w),max(0,(y0-dy)/h),min(1,(x1+dx)/w),min(1,(y1+dy)/h)]
 results=[]
 for complexity in [1,2]:
  weight=Path(mp.__file__).parent/'modules/pose_landmark'/('pose_landmark_full.tflite' if complexity==1 else 'pose_landmark_heavy.tflite')
  if not weight.exists():
   results.append(dict(model=complexity,status='missing_weight',path=str(weight)));continue
  digest=hashlib.sha256(weight.read_bytes()).hexdigest()
  for kind in (['full','roi'] if annotations else ['full']):
   folder=CACHE/f'{complexity}_{kind}';folder.mkdir(exist_ok=True)
   with mp.solutions.pose.Pose(model_complexity=complexity,min_detection_confidence=.5,min_tracking_confidence=.5) as pose:
    for r in clips.itertuples():
     source=Path('data/raw/fitness_aqa/labeled')/r.source_path;dest=folder/cache_name(r.sample_id)
     roi=rois.get(r.sample_id) if kind=='roi' else None
     signature=json.dumps(dict(version=4,complexity=complexity,sha256=digest,roi=roi,mtime=source.stat().st_mtime_ns,size=source.stat().st_size),sort_keys=True)
     if dest.exists():
      with np.load(dest) as z:
       if str(z['signature'])==signature:continue
     pose.reset();cap=cv2.VideoCapture(str(source));n=int(cap.get(7));fps=cap.get(5);cap.release()
     xy=[];visibility=[];inside=[];world=[];started=time.perf_counter()
     for frame in read_frames(source,'video',96):
      h,w=frame.shape[:2];x0,y0,x1,y1=(0,0,w,h) if roi is None else (int(roi[0]*w),int(roi[1]*h),int(roi[2]*w),int(roi[3]*h))
      result=pose.process(cv2.cvtColor(_resize(frame[y0:y1,x0:x1]),cv2.COLOR_BGR2RGB))
      if result.pose_landmarks and result.pose_world_landmarks:
       lm=result.pose_landmarks.landmark
       points=np.array([(x0+p.x*(x1-x0),y0+p.y*(y1-y0)) for p in lm]);vis=np.array([p.visibility for p in lm])
       crop=np.array([0<p.x<1 and 0<p.y<1 for p in lm]);original=(points[:,0]>=0)&(points[:,0]<w)&(points[:,1]>=0)&(points[:,1]<h)
       vis[~(crop&original)]=0;pos=np.array([(p.x,p.y,p.z) for p in result.pose_world_landmarks.landmark])
      else:points=np.full((33,2),np.nan);vis=np.zeros(33);crop=np.zeros(33,dtype=bool);pos=np.full((33,3),np.nan)
      xy.append(points);visibility.append(vis);inside.append(crop);world.append(pos)
     indices=np.linspace(0,n-1,min(96,n)).round().astype(int);assert len(xy)==len(indices)
     np.savez_compressed(dest,pixels=xy,visibility=visibility,crop_inside=inside,positions=world,frame_indices=indices,times=indices/fps,width=w,height=h,signature=signature,seconds=time.perf_counter()-started)
     results.append(dict(sample_id=r.sample_id,model=complexity,input=kind,status='ok'))
     print(complexity,kind,r.sample_id,flush=True)
 (OUT/'pose_probe_status.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 if not annotations:print('ROI and accuracy evaluation pending reviewed annotations; full-image outputs are not accuracy results.')


def evaluate(path,identity_path=None,frame_list=None,reference_type='assisted',models=None):
 if reference_type not in ['assisted','blind']:raise ValueError('Unknown reference type')
 source=json.loads(Path(path).read_text(encoding='utf-8-sig'))
 if reference_type=='blind' and source.get('reference_type')!='blind':raise ValueError('Blind reference provenance required')
 items,records=validate_annotations(path,frame_list);rows=[]
 if identity_path is None:raise ValueError('Human identity review required; pass --identity-review')
 identity=json.loads(Path(identity_path).read_text(encoding='utf-8-sig'))
 if identity.get('version')!=1:raise ValueError('Identity version mismatch')
 folders=sorted(CACHE.glob('*_*')) if models is None else [CACHE/name for name in models]
 if models is not None and (not models or len(set(models))!=len(models) or not set(models)<={'1_full','2_full','1_roi','2_roi'}):raise ValueError('Invalid model selection')
 for folder in folders:
  for item in items:
   p=folder/cache_name(item['sample_id'])
   if not p.exists():raise FileNotFoundError('Missing probe output: '+str(p))
   with np.load(p) as z:
    k=int(np.flatnonzero(z['frame_indices']==item['frame_index'])[0]);xy=z['pixels'][k];inside=z['crop_inside'][k];confidence=z['visibility'][k];sec=float(z['seconds'])
   a=records[item['id']];box=a['bbox'];height=box[3]-box[1]
   person=identity.get('identity',{}).get(item['id'],{}).get(folder.name)
   if person not in ['same','different','undetected','uncertain']:raise ValueError('Identity review incomplete: '+item['id']+'/'+folder.name)
   for j in item['joints']:
    g=a['points'][str(j)]
    if g['status']!='visible':continue
    detected=bool(person=='same' and np.isfinite(xy[j]).all() and inside[j]);err=float(np.linalg.norm(xy[j]-[g['x'],g['y']])/height) if detected else np.nan
    rows.append(dict(code=item['code'],model=folder.name,sample_id=item['sample_id'],reference_type=reference_type,frame=item['id'],joint=j,identity=person,confidence=float(confidence[j]),confidence_pass=bool(confidence[j]>=.5),detected=detected,error=err,hit=bool(detected and err<=.05)))
 if not rows:raise ValueError('No human-visible reference points available for accuracy evaluation')
 df=pd.DataFrame(rows);suffix='' if frame_list is None and reference_type=='assisted' else '_'+reference_type+'_subset'
 df.to_csv(OUT/f'point_errors{suffix}.csv',index=False,encoding='utf-8-sig')
 df.groupby(['reference_type','code','model']).agg(visible_points=('hit','size'),pck_005=('hit','mean'),median_error=('error','median'),detected=('detected','mean')).to_csv(OUT/f'pose_accuracy{suffix}.csv',encoding='utf-8-sig')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','probe','evaluate']);p.add_argument('--annotations');p.add_argument('--identity-review');p.add_argument('--frame-list');p.add_argument('--reference-type',choices=['assisted','blind'],default='assisted');p.add_argument('--models',nargs='+',choices=['1_full','2_full','1_roi','2_roi']);a=p.parse_args()
 if a.action=='prepare':prepare()
 elif a.action=='probe':probe(a.annotations)
 else:
  if not a.annotations:p.error('--annotations required')
  evaluate(a.annotations,a.identity_review,a.frame_list,a.reference_type,a.models)
