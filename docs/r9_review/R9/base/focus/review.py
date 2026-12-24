"""Local, blinded clip review. No training, raw image writes or network access."""
from pathlib import Path
import argparse,csv,math
import cv2
import numpy as np

LABELS=('target_visible','is_squat','shallow_depth','forward_lean','unclear')
HEADER=['selection','start_s','bottom_s','end_s','confidence',*LABELS,'notes']

def load_queue(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        if r.fieldnames!=HEADER:raise ValueError('Use a queue from focus/monitor.py')
        rows=list(r)
    for row in rows:
        if any(row[k] for k in LABELS) or row['notes']:raise ValueError('Use the blank queue')
        start,t,end=[float(row[k]) for k in ('start_s','bottom_s','end_s')]
        if (not all(math.isfinite(x) for x in [start,t,end]) or not 0<=start<=t<end
            or not 0<end-start<=3 or not row['selection'].isdigit() or row['confidence']!='低'):
            raise ValueError('Unexpected time range or session')
    return rows

def mark(row,key):
    if key not in range(49,54):return
    label=LABELS[key-49]
    row[label]={'':'1','1':'0','0':''}[row[label]]
    if label=='target_visible' and row[label]=='0':
        row['unclear']='1'
        for field in LABELS[1:4]:row[field]=''
    if label=='is_squat' and row[label]=='0':row['shallow_depth']=row['forward_lean']=''

def valid(row):
    if row['unclear']=='1':return not any(row[k] for k in LABELS[1:4])
    if row['target_visible']!='1' or row['unclear']!='0':return False
    if row['is_squat']=='0':return not (row['shallow_depth'] or row['forward_lean'])
    return row['is_squat']=='1' and all(row[k] in ('0','1') for k in LABELS[2:4])

def frames(cap,row,fps):
    start=int(float(row['start_s'])*fps)
    end=int(math.ceil(float(row['end_s'])*fps))
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,start):raise IOError('Cannot seek video')
    out=[]
    for i in range(start,end):
        ok,img=cap.read()
        if not ok:break
        if len(out)>500:raise ValueError('Use a constant frame rate video up to 120 fps')
        h,w=img.shape[:2]
        ratio=min(900/w,540/h,1.)
        img=cv2.resize(img,(max(1,round(w*ratio)),max(1,round(h*ratio))),interpolation=cv2.INTER_AREA)
        out.append((i/fps,img))
    if not out or out[-1][0]+1/fps<float(row['bottom_s']):raise ValueError('Queue does not match this video')
    return out

def player(row,clip,fps,num,total):
    name='FitGuide R6 | Human review'
    paused=False
    i=0
    err=False
    def text(canvas,line,y,color=(240,240,240)):
        cv2.putText(canvas,line,(15,y),cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    while True:
        t,img=clip[i]
        h,w=img.shape[:2]
        canvas=np.full((h+142,940,3),(33,28,22),dtype='uint8')
        x=(canvas.shape[1]-w)//2
        canvas[38:38+h,x:x+w]=img
        text(canvas,f"Review {num}/{total}   Selection {row['selection']}    {t:.2f}s    Check the rep near {row['bottom_s']}s",24,(105,220,247))
        status={'1':'yes','0':'no','':'?'}
        text(canvas,'   '.join(str(k+1)+' '+v+': '+status[row[LABELS[k]]] for k,v in enumerate(['Visible','Squat','Shallow','Lean','Unclear'])),h+64)
        text(canvas,'1-5 cycle yes / no / ?     Space pause     A/D step     Enter save & next     Q exit',h+94)
        if err:text(canvas,'Check labels. If you cannot judge the rep, mark 5 as yes and leave action labels blank.',h+124,(60,155,245))
        cv2.imshow(name,canvas)
        key=cv2.waitKey(40 if paused else max(1,round(1000/fps)))&255
        if key in (27,ord('q')) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:return False
        if key in (10,13):
            if valid(row):return True
            err=True
        if 49<=key<=53:
            mark(row,key)
            err=False
        if key==32:paused=not paused
        if key in (ord('a'),ord('d')):
            i=(i+(1 if key==ord('d') else -1))%len(clip)
            paused=True
        elif not paused:i=(i+1)%len(clip)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--video',type=Path,required=True)
    ap.add_argument('--queue',type=Path,required=True)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--labels',type=Path)
    ap.add_argument('--start-row',type=int,default=1)
    a=ap.parse_args()
    if not a.video.is_file():ap.error('Supply the original local file')
    if a.start_row<1:ap.error('Rows start at 1')
    rows=load_queue(a.queue)
    if len(rows)<a.start_row:
        print('No review clips')
        return
    cap=cv2.VideoCapture(str(a.video))
    f=None
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 7.49<=fps<=120.:raise ValueError('Use the original constant frame rate video')
        if a.labels is not None:
            f=a.labels.open('x',encoding='utf-8-sig',newline='')
            writer=csv.DictWriter(f,fieldnames=HEADER)
            writer.writeheader()
        completed=0
        for i,row in enumerate(rows[a.start_row-1:],a.start_row):
            clip=frames(cap,row,fps)
            if not a.check:
                if not player(row,clip,fps,i,len(rows)):
                    print('Stopped before saving row',i)
                    break
                writer.writerow(row)
                f.flush()
            completed+=1
        print('Decoded' if a.check else 'Saved',completed,'clips' if a.check else 'rows')
    finally:
        cap.release()
        if f is not None:f.close()
        if not a.check:cv2.destroyAllWindows()
if __name__=='__main__':main()
