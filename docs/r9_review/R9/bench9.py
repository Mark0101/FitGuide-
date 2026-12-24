"""On-device CPU check, entire recordings. Compare identical samples, rotate execution order."""
import sys,time,json,platform
from pathlib import Path
from collections import defaultdict
from confirm9 import Phone9,LEAN,np
from phone_live_81 import Phone81,load_cpu
from phone_delta import ROOT,digest
from diagnose_81 import read
from train import save
import cv2,onnxruntime

def bench(data,videos,out):
    cv2.setNumThreads(1);net=load_cpu(4)
    arms=['r81','strict','solo']
    summaries=[];times=defaultdict(list);deltas=defaultdict(list)
    truth=read(out/'combined_events.csv')
    for sid,typ in [('010','bad'),('026','bad'),('009','good'),('026','good')]:
        name=f'subject_{sid}_squat_{typ}_diagonal';mp4=videos/(name+'.mp4')
        with np.load(data/'safe12'/(name+'.npz'),allow_pickle=False) as z:
            assert str(z['sha'])==digest(mp4)
            point=json.loads(str(z['click']));indices=np.rint(z['t']*15).astype(int)
        sessions=[Phone81(net),Phone9(net),Phone9(net,solo_review=True)]
        predicted=defaultdict(dict);confirmed=defaultdict(dict)
        v=cv2.VideoCapture(str(mp4),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);n=0
        try:
            for i in range(indices[-1]+1):
                assert v.grab()
                if i!=indices[n]:continue
                ok,img=v.retrieve();assert ok
                events=[None]*3
                for j in range(3):
                    a=(n+j)%3
                    st=time.perf_counter();events[a]=sessions[a].step(i/15,img,point if n==0 else None)
                    times[arms[a]].append((time.perf_counter()-st)*1000)
                assert len({s.state for s in sessions})==len({s.period() for s in sessions})==1
                for j in (1,2):
                    arm=arms[j]
                    original=[{k:v for k,v in e.items() if k!='r9_angle_study'} for e in events[j] if e.get('event')!='r9_review']
                    assert events[0]==original
                    for e in events[j]:
                        if 'r9_angle_study' in e:
                            predicted[arm][e['emitted_s']]=int(e['r9_angle_study']['candidate'])
                        if e.get('event')=='r9_review':
                            assert e['shadow_only'] and not e['would_display']
                            if e['reason']=='confirmed':
                                assert e['original']<e['time_s']<=e['original']+.36
                                confirmed[arm][e['original']]=e['time_s']
                                deltas[arm].append(1000*(e['time_s']-e['original']))
                n+=1
        finally:v.release()
        for j in (1,2):
            arm=arms[j];records=[r for r in truth if r['mode']==arm and r['clip']==name]
            for r in records:
                t=float(r['emit'])
                assert predicted[arm][t]==int(r['angle'])
                assert int(predicted[arm][t] or t in confirmed[arm])==int(r['combined']),(r,confirmed[arm])
            row=dict(clip=name,arm=arm,samples=n,checked=len(records),unchanged_base=True,
                     extra_pose=sessions[j].extra_pose,delayed=len(confirmed[arm]))
            summaries.append(row);print(row,flush=True)
    perf={}
    for m,tm in times.items():
        p=np.percentile(tm,[50,95,99])
        perf[m]=dict(n=len(tm),p50_ms=p[0],p95_ms=p[1],p99_ms=p[2],max_ms=max(tm),
                   over_budget=sum(v>1000/12 for v in tm),delay_ms=deltas[m])
    save(out/'bench9.json',dict(python=platform.python_version(),onnxruntime=onnxruntime.__version__,numpy=np.__version__,
              opencv=cv2.__version__,cpu_threads=4,recordings=summaries,performance=perf))
    print(perf)
if __name__=='__main__':bench(*map(Path,sys.argv[1:]))
