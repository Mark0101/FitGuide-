"""Controlled two-person input test, composed in RAM only. Never writes source frames or individual poses."""
from pathlib import Path
import sys,csv,json,argparse,time,threading
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from runtime import Feedback,Reacquire,Lock,observe,pose_ok,load,cv2,np,ROOT
from station import Station
from target import Baseline,center
from validate import match,summary,TASKS
local=threading.local()

def open_video(path):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-15)>.01:raise ValueError('Require 15 fps clips')
    return cap

class Trial:
    def __init__(self,name,view):
        self.name=name
        self.tr=Baseline([720,640]) if name=='r3' else Lock() if name=='lock' else Station() if name=='station' else Reacquire()
        self.stats=Counter()
        self.fb=Feedback(view)
        self.events=defaultdict(list)
        self.extra=Counter()
        self.last_wrong=False
    def add(self,events):
        for e in events:
            if 'results' not in e:continue
            k=next(iter(e['results']))
            if self.last_wrong:
                self.extra[k]+=int(e['results'][k]['hit'])
            else:self.events[k].append(e)
    def step(self,t,b,c,valid,poses,seed,which,hidden):
        if seed is not None:
            j=seed
            if self.name=='station':self.tr.start(t,b,c,j,poses[j])
            else:self.tr.start(t,b,c,j)
            self.tr.generation=1
        else:
            if self.name=='r3' and self.tr.misses>=5:self.tr.generation+=1
            j=self.tr.step(t,b,c,valid,poses) if self.name=='station' else self.tr.step(t,b,c,valid)
        self.last_wrong=bool(j>=0 and (hidden or (center(b[j])[0]>=360)!=which))
        if seed is None:
            self.stats['hidden' if hidden else 'visible']+=1
            if j>=0:
                label='hidden_selected' if hidden else 'other' if self.last_wrong else 'correct'
                self.stats[label]+=1
        state=getattr(self.tr,'state','locked' if j>=0 else 'missing')
        self.add(self.fb.update(t,poses[j] if j>=0 else None,self.tr.generation,state not in ('locked','missing')))
    def finish(self,rows):
        self.add(self.fb.finish())
        matched={}
        for task in TASKS:
            d=match(self.events[task],rows,task)
            d['extra']+=self.extra[task]
            matched[task]=d
            self.stats['wrong_alerts_'+task]+=self.extra[task]
        return self.stats,matched

def process(item):
    key,distractor,rows,side,root=item
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    net=local.net
    v1=open_video(root/(key+'.mp4'))
    v2=open_video(root/(distractor+'.mp4'))
    trials={m:Trial(m,rows[0]['view']) for m in ['r3','lock','relock','station']}
    begin=False
    try:
        n=int(min(v1.get(cv2.CAP_PROP_FRAME_COUNT),v2.get(cv2.CAP_PROP_FRAME_COUNT)))
        duration=n/15
        blackout=duration/2-1.
        for i in range(n):
            if not v1.grab() or not v2.grab():raise ValueError('Missing frame')
            if i%2:continue
            t=i/15
            hidden=blackout<=t<blackout+2.
            panels=[]
            for cap in [v1,v2]:
                ok,f=cap.retrieve()
                if not ok:raise IOError('decode')
                panels.append(cv2.resize(f,(360,640),interpolation=cv2.INTER_AREA))
            if hidden:panels[0].fill(114)
            img=np.concatenate(panels[::-1] if side else panels,axis=1)
            b,c=observe(net,img)
            poses={}
            def valid(j):
                if j not in poses:poses[j]=net.estimate(img,[b[j]])[0][0]
                return pose_ok(poses[j])
            seed=None
            if not begin:
                opts=[j for j in range(len(b)) if (center(b[j])[0]>=360)==side and valid(j)]
                if not opts:continue
                seed=max(opts,key=lambda j:b[j,3]-b[j,1])
                begin=True
            for trial in trials.values():trial.step(t,b,c,valid,poses,seed,side,hidden)
    finally:
        v1.release();v2.release()
    labels=[r for r in rows if r['ascent_end_s'] and float(r['ascent_end_s'])<=duration+.006]
    return {m:trial.finish(labels) for m,trial in trials.items()},begin

def main(args):
    cv2.setNumThreads(1)
    keys=sorted(json.loads((args.calib/'public_labels'/'splits'/(args.split+'_keys.json')).read_text()))
    by=defaultdict(list)
    with open(args.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):by[row['clip_id']].append(row)
    work=[]
    for view in ('side','diagonal'):
        bad=[k for k in keys if k.endswith('_bad_'+view)]
        good=[k for k in keys if k.endswith('_good_'+view)]
        for i,k in enumerate(bad):
            other=good[(i+1)%len(good)]
            if k.split('_squat_')[0]==other.split('_squat_')[0]:other=good[(i+2)%len(good)]
            assert k.split('_squat_')[0]!=other.split('_squat_')[0]
            work.append((k,other,by[k],bool((i+(view=='side'))%2),args.calib/'videos_squat'))
    results=[]
    start=time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        for item in pool.map(process,work):
            results.append(item)
            print('processed',len(results),'of',len(work),round(time.perf_counter()-start,1),flush=True)
    out=dict(split=args.split,scenes=len(work),initialized=sum(int(started) for _,started in results))
    for m in ('r3','lock','relock','station'):
        count=Counter()
        for r,_ in results:count.update(r[m][0])
        out[m]=dict(counts=dict(count))
        for k in TASKS:
            out[m][k]=summary([r[m][1][k] for r,_ in results])
    args.out.write_text(json.dumps(out,indent=2),encoding='utf8')
    print(out)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('calib',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--split',choices=['val','test'],default='test')
    main(ap.parse_args())
