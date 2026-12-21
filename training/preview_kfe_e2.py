"""Show fixed, preselected human-region examples without selecting by accuracy."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import cv2
from PIL import Image,ImageDraw,ImageFont


def preview(data_path,regions_path,reference_path,out,manifest=None):
    data=json.loads((data_path/'dataset.json').read_text(encoding='utf-8'))
    rows={r['id']:r for r in data['samples'] if not r['augmentation']}
    records=json.loads(regions_path.read_text(encoding='utf-8'))['records']
    ids=json.loads(reference_path.read_text(encoding='utf-8'))['preview_ids']
    locations={}
    if manifest:
        with manifest.open(encoding='utf-8-sig',newline='') as f:
            locations={r['sample_id']:manifest.parent/r['output_path'].replace('\\','/') for r in csv.DictReader(f)}
    out.mkdir(parents=True,exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17) if Path('C:/Windows/Fonts/arial.ttf').is_file() else ImageFont.load_default()
    for page in range((len(ids)+5)//6):
        sheet=Image.new('RGB',(1080,1620),'#edf3f5');draw=ImageDraw.Draw(sheet)
        for i,identifier in enumerate(ids[page*6:page*6+6]):
            record=records[identifier];roi=record['roi']
            draw.text((6,i*270+3),identifier+' | '+record['status'],font=font,fill='#173447')
            path=locations[identifier] if locations else data_path/rows[identifier]['path']
            cap=cv2.VideoCapture(str(path));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            try:
                for j,fraction in enumerate((.2,.8,.5)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,round((count-1)*fraction));ok,frame=cap.read()
                    if not ok:raise ValueError('Unreadable preview frame')
                    h,w=frame.shape[:2];x0,y0,x1,y1=int(roi[0]*w),int(roi[1]*h),min(w,int(roi[2]*w)+1),min(h,int(roi[3]*h)+1)
                    if j==2:frame=frame[y0:y1,x0:x1]
                    else:cv2.rectangle(frame,(x0,y0),(x1-1,y1-1),(0,225,255),3)
                    im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));im.thumbnail((350,235))
                    sheet.paste(im,(j*360+(360-im.width)//2,i*270+30+(235-im.height)//2))
            finally:cap.release()
        sheet.save(out/f'regions_{page+1}.jpg',quality=89)
    print('Fixed region previews: '+str(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','regions','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--local-manifest',type=Path)
    a=p.parse_args();preview(a.data,a.regions,a.reference,a.output,a.local_manifest)
