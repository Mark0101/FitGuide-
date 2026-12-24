"""Score independent trials on the same source frames. Cache only requested poses, not images."""
from pathlib import Path
import json,sys,threading,argparse,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import Adaptive,FileTrial
from cache_external import load,ROOT,cv2,np,source,key
from timing import summary
# Public clip torso points from the previous comparison, used unchanged.
POINTS=[(.547,.409),(.503,.421),(.509,.335),(.524,.371),(.502,.410),
        (.512,.414),(.496,.440),(.487,.376),(.506,.461),(.508,.378),
        (.512,.412),(.515,.337),(.490,.376),(.493,.364),(.488,.344),
        (.530,.344),(.523,.368),(.499,.342),(.508,.369),(.471,.449)]
local=threading.local()

class PoseMemo:
    def __init__(self,net,cache,sig):
        self.net=net
        self.entries={}
        self.path=cache
        self.sig=sig
        self.added=0
        if cache.exists():
            with np.load(cache,allow_pickle=False) as z:
                assert z['sig'].item()==sig
                self.entries=dict(zip(z['names'].tolist(),z['poses']))
    def estimate(self,frame,boxes):
        assert len(boxes)==1
        k=str(self.index)+':'+np.asarray(boxes[0],dtype='f').tobytes().hex()
        if k not in self.entries:
            self.entries[k]=self.net.estimate(frame,boxes)[0][0].copy()
            self.added+=1
        return self.entries[k][None],None
    def close(self):
        if self.added:
            tmp=self.path.with_suffix('.new.npz')
            np.savez_compressed(tmp,sig=self.sig,names=list(self.entries),poses=np.array(list(self.entries.values())))
            tmp.replace(self.path)

def one(a,i):
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    file=source(a.root,i)
    with np.load(a.cache/f'{i}.npz',allow_pickle=False) as z:
        ptr,det,fps=z['ptr'],z['dets'],float(z['rate'])
        sig=z['signature'].item()
    assert sig==key(file)+a.dig
    memo=PoseMemo(local.net,a.cache/f'poses_{i}.npz',sig+a.pose)
    modes={str(k):Adaptive(memo,'side',solo=True,fast=k) for k in (7.5,12,15)}
    modes.update({'carry_'+str(k):Adaptive(memo,'side',solo=True,fast=k,carry=True) for k in (12,15)})
    modes.update({'file_'+str(k):FileTrial(memo,'side',fast=k) for k in (12,15)})
    due={k:0. for k in modes}
    states={k:Counter() for k in modes}
    events={k:[] for k in modes}
    cap=cv2.VideoCapture(str(file),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        for index in range(len(ptr)-1):
            if not cap.grab():raise IOError('Video read failed')
            t=index/fps
            todo=[k for k in modes if t+1.e-6>=due[k]]
            if not todo:continue
            ok,img=cap.retrieve()
            if not ok:raise IOError('Decode failed')
            memo.index=index
            for k in todo:
                engine=modes[k]
                pre=engine.period() if k.startswith('file_') else None
                try:res=engine.step(t,img,POINTS[i-1] if index==0 else None,det=det[ptr[index]:ptr[index+1]])
                except ValueError:
                    if index!=0:raise
                    states[k]['initialization_failed']+=1
                    due[k]=float('inf')
                    continue
                states[k][engine.state]+=1
                events[k].extend(res)
                due[k]=due[k]+(pre or engine.period()) if engine.state!='expired' else float('inf')
    finally:cap.release()
    memo.close()
    for k,engine in modes.items():events[k].extend(engine.finish())
    return i,{k:dict(events=events[k],states=states[k],seeds=modes[k].weak_seeds,
                    provisional=modes[k].provisional) for k in modes},memo.added

def main(a):
    start=time.perf_counter()
    cv2.setNumThreads(1)
    a.dig=key(ROOT/'models/rtmdet_nano_end2end.onnx')+key(ROOT/'focus/detector.py')+key(ROOT/'rtmpose.py')
    a.pose=key(ROOT/'models/rtmpose_m_end2end.onnx')
    scores={}
    seen=0
    with ThreadPoolExecutor(a.workers) as pool:
        for j,f in enumerate(as_completed([pool.submit(one,a,i) for i in range(1,21)]),1):
            idx,r,n=f.result()
            scores[idx]=r
            seen+=n
            print(j,'of 20, new poses',seen,'elapsed',round(time.perf_counter()-start,1),flush=True)
    output={}
    for hz in ('7.5','12','15','carry_12','carry_15','file_12','file_15'):
        rows={'side_person'+str(k):r[hz] for k,r in scores.items()}
        rates=[r['states']['locked']/sum(r['states'].values()) for r in rows.values()]
        record=dict(clips=20,initialized=sum(x['states']['initialization_failed']==0 for x in rows.values()),
            weak_seeds=sum(r['seeds'] for r in rows.values()),
            provisional=sum(r['provisional'] for r in rows.values()),
            samples=sum(sum(r['states'].values()) for r in rows.values()),
            lock_min_median=[min(rates),float(np.median(rates))],agreement=summary(rows,a.root))
        output[str(hz)]=record
        print(hz,record['initialized'],record['samples'],record['lock_min_median'],[(k,d['events'],d['matched'],d['within_200ms'],d['flags']) for k,d in record['agreement'].items()],flush=True)
    output['sha256']={f:key(HERE/f) for f in ('timing.py','engine.py','cache_external.py','benchmark.py')}
    a.output.write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ('root','cache','output'):parser.add_argument(arg,type=Path)
    parser.add_argument('--workers',type=int,default=4)
    main(parser.parse_args())
