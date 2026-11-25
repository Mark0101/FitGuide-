"""Reproduce original tracking on the 40 selected clips and render audit sheets."""
import os,json
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
from training.pose_features import read_frames,_resize
OUT=Path('reports/kie_elbow_diagnosis')

def render(r):
 import mediapipe as mp
 path=Path('data/raw/fitness_aqa/labeled')/r['source_path']
 cap=cv2.VideoCapture(str(path)); count=cap.get(cv2.CAP_PROP_FRAME_COUNT); fps=cap.get(cv2.CAP_PROP_FPS); cap.release()
 frames=list(read_frames(path,'video',96)); times=np.linspace(0,(count-1)/fps,len(frames))
 intervals=json.loads(r['intervals'])
 targets=[.05*r['duration'],.5*r['duration'],.95*r['duration']]
 if intervals:
  a,b=intervals[0];targets=[a+(b-a)*.2,(a+b)/2,a+(b-a)*.8]
 indices=[int(np.argmin(abs(times-t))) for t in targets]
 canvas=Image.new('RGB',(960,390),'#121820'); draw=ImageDraw.Draw(canvas)
 title=f"{r['error_code']} {r['sample_id']} {r['audit_category']} y={r['label']} p={r['probability']:.3f} q={r['quality']:.2f}"
 draw.text((8,8),title,fill='white')
 joints=[23,24,25,26,27,28] if r['error_code']=='KIE' else [11,12,13,14,15,16]
 chains=[(joints[0],joints[2]),(joints[2],joints[4]),(joints[1],joints[3]),(joints[3],joints[5])]
 with mp.solutions.pose.Pose(static_image_mode=False,model_complexity=1,min_detection_confidence=.5,min_tracking_confidence=.5) as pose:
  for k,frame in enumerate(frames):
   result=pose.process(cv2.cvtColor(_resize(frame),cv2.COLOR_BGR2RGB))
   if k not in indices:continue
   for col in [c for c,index in enumerate(indices) if index==k]:
    rgb=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));rgb.thumbnail((312,325))
    x=col*320+(320-rgb.width)//2;y=44+(325-rgb.height)//2
    canvas.paste(rgb,(x,y));d=ImageDraw.Draw(canvas)
    if result.pose_landmarks:
     lm=result.pose_landmarks.landmark
     points={j:(x+int(lm[j].x*rgb.width),y+int(lm[j].y*rgb.height)) for j in joints}
     for a,b in chains:d.line([points[a],points[b]],fill='#00ddff',width=2)
     for j,p in points.items():
      inside=.01<lm[j].x<.99 and .01<lm[j].y<.99
      good=inside and lm[j].visibility>=.5
      d.ellipse((p[0]-3,p[1]-3,p[0]+3,p[1]+3),fill='#44ff44' if good else '#ff4444')
      d.text((p[0]+3,p[1]),f'{j}:{lm[j].visibility:.1f}',fill='yellow')
    d.text((col*320+8,370),f't={times[k]:.2f}s',fill='white')
 name=r['sample_id'].replace(':','_')+'.jpg';canvas.save(OUT/'samples'/name,quality=90)
 return name

if __name__=='__main__':
 (OUT/'samples').mkdir(exist_ok=True)
 records=pd.read_csv(OUT/'selected_40.csv').to_dict('records')
 with ProcessPoolExecutor(max_workers=4) as pool:names=list(pool.map(render,records))
 for start in range(0,len(names),5):
  page=Image.new('RGB',(960,390*min(5,len(names)-start)))
  for row,name in enumerate(names[start:start+5]):page.paste(Image.open(OUT/'samples'/name),(0,row*390))
  page.save(OUT/f'sheet_{start//5+1:02}.jpg',quality=90)
 print('Rendered',len(names),'clips and 8 contact sheets.')
