"""Sequential CPU benchmarks on identical sampled frames, rotating execution order."""
import sys,time,platform,csv,json
from pathlib import Path
from collections import defaultdict
from phone_live_81 import Phone81,PhoneSession,load_cpu,ROOT
from engine import Adaptive
from phone_delta import np,digest
import cv2,onnxruntime

def run_bench(data,video,out,threads=1):
    cv2.setNumThreads(1);net=load_cpu(threads)
    models=['r7','r8','r81'];times=defaultdict(list);audit={}
    with (out/'predictions.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    for sid in ('004','010'):
        k='subject_'+sid+'_squat_bad_diagonal'
        src=video/(k+'.mp4')
        sessions=[Adaptive(net,'diagonal',fast=12),PhoneSession(net),Phone81(net,out/'weights.json')]
        matched=changes=reviews=n=0
        expected={(round(float(r['emitted_s']),6),r['task']):r for r in rows if r['clip']==k and r['emitted_s']}
        with np.load(data/'safe12'/(k+'.npz'),allow_pickle=False) as z:
            point=json.loads(str(z['click']));indices=[round(t*15) for t in z['t']]
            assert str(z['sha'])==digest(src)
        cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        try:
            for i in range(indices[-1]+1):
                assert cap.grab()
                if i!=indices[n]:continue
                ok,img=cap.retrieve();assert ok;ev=[None]*3
                for j in range(3):
                    a=(n+j)%3;tic=time.perf_counter()
                    ev[a]=sessions[a].step(i/15,img,point if n==0 else None)
                    times[models[a]].append(1000*(time.perf_counter()-tic))
                assert len(set(x.state for x in sessions))==len(set(x.period() for x in sessions))==1
                assert ev[1]==[{k:v for k,v in e.items() if k!='r81_research'} for e in ev[2]]
                assert ev[0]==[{k:v for k,v in e.items() if k not in ('r8_research_only','phone_display','singlephone_research')}
                               for e in ev[1] if e.get('event')!='camera_guidance']
                for event in ev[2]:
                    for task,r in event.get('r81_research',{}).items():
                        nkey=(round(i/15,6),task)
                        if nkey not in expected:continue
                        row=expected.pop(nkey)
                        assert int(r['hit'])==int(row['r81_hit']) and abs(float(row['r81_score'])-r['score'])<1e-6
                        assert int(r['adapted']['hit'])==int(row['adapt_hit'])
                        assert r['would_display']==(r['hit'] and row['allowed']=='True')
                        assert not r['would_display'] or (r['confidence']!='低' and not r['review_only'])
                        matched+=1;changes+=r['changed'];reviews+=r['review_only']
                n+=1
        finally:cap.release()
        assert not expected and n==len(indices)
        audit[k]=dict(samples=n,paired_outputs=matched,changes=changes,review_only=reviews,raw_events_equal=True)
        print(k,audit[k],flush=True)
    perf={}
    for name,vals in times.items():
        p=np.percentile(vals,[50,95,99])
        perf[name]=dict(samples=len(vals),p50_ms=p[0],p95_ms=p[1],p99_ms=p[2],over_83ms=int(sum(t>1000/12 for t in vals)),
                        compute_only_hz=1000/np.mean(vals))
    print(perf)
    result=dict(python=platform.python_version(),numpy=np.__version__,cv2=cv2.__version__,onnxruntime=onnxruntime.__version__,
                provider='CPU',method='rotating-order, step only, same decoded frames, no network or UI',audit=audit,perf=perf)
    result['threads']=threads
    filename='runtime.json' if threads==1 else 'runtime_'+str(threads)+'.json'
    (out/filename).write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':run_bench(*map(Path,sys.argv[1:4]),int(sys.argv[4]) if len(sys.argv)>4 else 1)
