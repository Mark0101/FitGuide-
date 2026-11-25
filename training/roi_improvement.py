"""Controlled ROI demonstration; excluded from RF training/evaluation."""
from pathlib import Path
import json,cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
from .improve_pose import extract
from .pose_features import cache_name,read_frames

def main():
 out=Path('reports/rf_v2/roi');out.mkdir(exist_ok=True)
 rois={'squat:47808_1':[.25,.12,.65,1.],'squat:33028_2':[.12,0,.74,1.],'squat:48046_2':[.4,.05,.82,1.]}
 manifest=pd.read_csv('data/processed/fitness_aqa_manifest.csv').drop_duplicates('sample_id').set_index('sample_id')
 results=[]
 for sid,roi in rois.items():
  path=Path('data/raw/fitness_aqa/labeled')/manifest.loc[sid,'source_path']
  result=extract((sid,str(path),str(out),roi));results.append({**result,'roi':roi})
  if result['status']=='failed':continue
  with np.load(out/cache_name(sid)) as z:xy=z['pixels'];vis=z['visibility'];duration=float(z['duration'])
  frames=list(read_frames(path,'video',96));h,w=frames[0].shape[:2]
  writer=cv2.VideoWriter(str(out/(sid.replace(':','_')+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),len(frames)/duration,(w,h))
  page=Image.new('RGB',(1280,220*int(np.ceil(len(frames)/8))),'#15202a')
  for i,frame in enumerate(frames):
   for a,b in [(23,25),(25,27),(24,26),(26,28)]:
    if np.isfinite(xy[i,[a,b]]).all():cv2.line(frame,tuple(xy[i,a].astype(int)),tuple(xy[i,b].astype(int)),(0,255,0),3)
   cv2.rectangle(frame,(int(roi[0]*w),int(roi[1]*h)),(int(roi[2]*w)-1,int(roi[3]*h)-1),(255,200,0),2)
   writer.write(frame)
   image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));image.thumbnail((158,195))
   x=(i%8)*160;y=(i//8)*220;page.paste(image,(x,y+20));ImageDraw.Draw(page).text((x+3,y+3),str(i),fill='white')
  writer.release();page.save(out/(sid.replace(':','_')+'.jpg'),quality=92)
 (out/'roi_config.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
 print(results)

if __name__=='__main__':main()
