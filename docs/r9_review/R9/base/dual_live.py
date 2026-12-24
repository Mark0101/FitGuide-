"""Single-track, staggered 7.5 Hz detectors. The matcher operates on already emitted events."""
from pathlib import Path
import time,sys,argparse,json,copy
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from run_squat import Session,load,cv2,np
from recover import LiveTrack

class Pair:
    def __init__(self,policy='mean'):
        if policy not in ('mean','any'):raise ValueError('Unknown policy')
        self.policy=policy
        self.pending=[]
    def finish(self,t,entry,partner=None):
        _,k,a=entry
        evidence=[a] if partner is None else [a,partner]
        values=[e['results'][k] for e in evidence]
        usable=[v for v in values if not v.get('suppressed',False)]
        scores=[v['score'] for v in usable]
        valid=len(usable)==2
        threshold=values[0]['threshold']
        assert all(v['threshold']==threshold for v in values)
        support='single' if not valid else ('agree' if values[0]['hit']==values[1]['hit'] else 'split')
        score=(float(np.mean(scores)) if self.policy=='mean' else float(max(scores))) if scores else None
        hit=score is not None and score>=threshold
        interrupted=any(e.get('interrupted',False) for e in evidence)
        weak=(support!='agree' or interrupted or any(v['confidence']=='低' for v in values))
        result=dict(hit=hit,score=score,threshold=threshold,confidence='低' if weak else '中',suppressed=not usable)
        return dict(bottom_s=float(np.mean([e['bottom_s'] for e in evidence])),emitted_s=float(t),
                    shadow_only=True,support=support,interrupted=interrupted,policy=self.policy,
                    sources=len(evidence),wait_s=round(t-a['emitted_s'],4),results={k:result})
    def step(self,t,lane,events):
        ready=[]
        kept=[]
        for row in self.pending:
            if t-row[2]['emitted_s']>.400001:ready.append(self.finish(t,row))
            else:kept.append(row)
        self.pending=kept
        for e in events:
            k=next(iter(e['results']))
            options=[(abs(p['bottom_s']-e['bottom_s']),j) for j,(i,name,p) in enumerate(self.pending)
                     if name==k and i!=lane and abs(p['bottom_s']-e['bottom_s'])<=.400001]
            if options:
                ready.append(self.finish(t,self.pending.pop(min(options)[1]),e))
            else:self.pending.append((lane,k,e))
        return ready
    def flush(self,t):
        out=[self.finish(t,v) for v in self.pending]
        self.pending.clear()
        return out

class Dual:
    def __init__(self,view,policies=('mean',)):
        self.view=view
        self.policies=policies
        self.reset()
    def reset(self):
        self.ident=None
        self.last=None
        self.next=0
        self.heads=[Session(None,self.view,None,True,'shared') for _ in range(2)]
        self.rules={k:Pair(k) for k in self.policies}
    def step(self,t,pose,ident):
        if not np.isfinite(t):raise ValueError('Invalid timestamp')
        if self.last is not None and (not 0<t-self.last<=.275 or self.ident!=ident or ident is None):
            self.reset()
        self.last=t
        self.ident=ident
        lane=self.next
        self.next=1-lane
        events=self.heads[lane].score(t,pose,ident)
        out={k:rule.step(t,lane,events) for k,rule in self.rules.items()}
        out['a'],out['b']=(events,[]) if lane==0 else ([],events)
        return out
    def finish(self):
        return {k:rule.flush(self.last) for k,rule in self.rules.items()}

def run(args):
    cv2.setNumThreads(1)
    track=LiveTrack(load(ROOT/'models'))
    model=Dual(args.view,[args.policy])
    live=args.camera is not None
    cap=cv2.VideoCapture(args.camera if live else str(args.video))
    if not cap.isOpened():raise IOError('Cannot open input')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not live and not (np.isfinite(fps) and fps>=14.99):
        cap.release()
        raise ValueError('15 Hz minimum for the two-phase experiment')
    if live:cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    n=0
    target=0.
    latency=[]
    gap=[]
    previous=None
    emitted=[]
    def log(items):
        for e in items:
            print(json.dumps(e,ensure_ascii=False,allow_nan=False),flush=True)
            emitted.append(e)
    start=time.perf_counter()
    try:
        while not args.samples or len(latency)<args.samples:
            if not cap.grab():break
            t=time.perf_counter()-start if live else n/fps
            n+=1
            if t<target-1e-6:continue
            target=max(target+1/15,t) if live else target+1/15
            ok,img=cap.retrieve()
            if not ok:raise IOError('Failed to decode')
            tic=time.perf_counter()
            pose,ident=track.update(img)
            out=model.step(t,pose,ident)
            latency.append((time.perf_counter()-tic)*1000)
            if previous is not None:gap.append(t-previous)
            previous=t
            log(out[args.policy])
    finally:cap.release()
    if not latency:raise IOError('Empty source')
    log(model.finish()[args.policy])
    seconds=time.perf_counter()-start
    stats=dict(view=args.view,policy=args.policy,samples=len(latency),elapsed_s=seconds,last_sample_s=previous,
               throughput_hz=len(latency)/seconds,compute_ms_p50_p95=np.percentile(latency,[50,95]).tolist(),
               samples_above_66ms=int(np.sum(np.array(latency)>1000/15)),intervals_above_100ms=sum(d>.1 for d in gap),
               event_count=len(emitted),hits={k:sum(e['results'].get(k,{}).get('hit',False) for e in emitted)
               for k in ('shallow_depth','forward_lean')})
    print(json.dumps(stats))
    if args.report:args.report.write_text(json.dumps(stats,indent=2),encoding='utf8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--video',type=Path)
    src.add_argument('--camera',type=int)
    ap.add_argument('--view',choices=['side','diagonal'],required=True)
    ap.add_argument('--policy',choices=['mean','any'],default='mean')
    ap.add_argument('--report',type=Path)
    ap.add_argument('--samples',type=int,default=0)
    run(ap.parse_args())
