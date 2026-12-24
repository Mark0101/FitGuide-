"""Training ONLY. Use annotated intervals and a crop from the last tracked stance.
Never used by the runtime, on validation/test subjects or for evaluation.
"""
from collections import defaultdict,Counter
from pathlib import Path
import sys,json,concurrent.futures,threading
from extract import load,cv2,np
from delta_data import audited,valid,split,BAD,ROOT,digest
from transfer_features import vectors,at_bottom
from motion import frame

local=threading.local()

def extract(item):
    w,video,name,rr=item
    if split(name)!='train' or name==BAD:raise ValueError('Disallowed source')
    if not hasattr(local,'net'):local.net=load(ROOT/'base/models')
    mp4=video/(name+'.mp4');requests=defaultdict(list);out=[];poses=defaultdict(list)
    with np.load(w/'safe12'/(name+'.npz'),allow_pickle=False) as z:
        if str(z['sha'])!=digest(mp4):raise ValueError('Wrong video')
        t,ok,p=z['t'],z['strong'],z['pose']
        for r in rr:
            b=(float(r['bottom_start_s'])+float(r['bottom_end_s']))/2
            ii=np.flatnonzero(ok&(t<b-.12)&(t>=b-2.))
            if not len(ii):continue
            y=p[ii];foot=np.median(y[:,15:17,:2].mean(1),axis=0)
            h=float(np.percentile(y[:,15:17,1].mean(1)-y[:,5:7,1].mean(1),90))
            if h<60:continue
            x=float(np.median(y[:,[5,6,11,12,15,16],0]))
            box=np.array([x-.57*h,foot[1]-1.33*h,x+.57*h,foot[1]+.16*h],dtype='f')
            for i in range(round(b*15)-2,round(b*15)+3):
                if float(r['descent_start_s'])<=i/15<=float(r['ascent_end_s']):
                    requests[i].append((r['rep_idx'],box,foot,h))
    cap=cv2.VideoCapture(str(mp4),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        assert cap.isOpened() and abs(cap.get(5)-15)<.01
        for i in range(max(requests,default=-1)+1):
            assert cap.grab()
            if i not in requests:continue
            ret,img=cap.retrieve();assert ret
            for idx,box,foot,h in requests[i]:
                pose=local.net.estimate(img,[box])[0][0]
                if (frame(pose) is not None and np.median(pose[[5,6,11,12,13,14,15,16],2])>=.40 and
                    np.linalg.norm(pose[15:17,:2].mean(0)-foot)<.19*h):
                    poses[idx].append(pose)
    finally:cap.release()
    for r in rr:
        seq=poses[r['rep_idx']]
        if len(seq)<3:continue
        x=at_bottom(vectors(np.stack(seq)),np.ones(len(seq),bool)).get('forward_lean')
        if x is not None:
            out.append(dict(clip=name,person=name[:11],rep=int(r['rep_idx']),label=int(r['forward_lean']),x=x))
    return out

def prepare(w,videos):
    labels=audited(w/'labels.csv');cv2.setNumThreads(1)
    tasks=[(w,videos,k,[r for r in rr if valid(r) and r['tag_source']=='user']) for k,rr in sorted(labels.items())
          if split(k)=='train' and k!=BAD]
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        rows=sum(pool.map(extract,[t for t in tasks if t[-1]]),[])
    print('Training only',sum(len(t[-1]) for t in tasks),'valid crops',len(rows),'positive',Counter(r['person'] for r in rows if r['label']))
    (w/'lean_crops.json').write_text(json.dumps(rows,allow_nan=False),encoding='utf8')

if __name__=='__main__':prepare(*map(Path,sys.argv[1:]))
