"""Single-person video review with staggered independent trackers. Never use across people or cuts."""
from pathlib import Path
import sys,json,time,argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from dual_live import Pair,Session,LiveTrack,load,np,cv2
from review_queue import write_queue

class Lane:
    def __init__(self,view):
        self.tracker=LiveTrack(load(ROOT/'models'))
        self.scorer=Session(None,view,None,True,'shared')
        self.pool=ThreadPoolExecutor(max_workers=1)
    def step(self,t,frame):
        tic=time.perf_counter()
        pose,identity=self.tracker.update(frame)
        events=self.scorer.score(t,pose,identity)
        return events,1000*(time.perf_counter()-tic)

def run(args):
    cv2.setNumThreads(1)
    lanes=[Lane(args.view) for i in range(2)]
    matcher=Pair(args.policy)
    cap=cv2.VideoCapture(str(args.video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps<14.99:
        cap.release()
        raise ValueError('Use a single-person, constant-rate video of at least 15 fps.')
    count=0
    target=0.
    pending=deque()
    events=[]
    latency=[]
    def emit(items):
        for e in items:
            events.append(e)
            print(json.dumps(e,ensure_ascii=False,allow_nan=False),flush=True)
    def commit():
        t,lane,f=pending.popleft()
        rows,ms=f.result()
        latency.append(ms)
        emit(matcher.step(t,lane,rows))
    start=time.perf_counter()
    j=0
    try:
        while cap.grab():
            t=count/fps
            count+=1
            if t<target-1e-6:continue
            target+=1/15
            ok,frame=cap.retrieve()
            if not ok:raise IOError('Invalid video frame')
            lane=j%2
            pending.append((t,lane,lanes[lane].pool.submit(lanes[lane].step,t,frame)))
            j+=1
            if len(pending)>=3:commit()
        while pending:commit()
        if not j:raise IOError('Empty video')
        emit(matcher.flush(t))
    finally:
        cap.release()
        for m in lanes:m.pool.shutdown(wait=True,cancel_futures=True)
    elapsed=time.perf_counter()-start
    report=dict(policy=args.policy,view=args.view,samples=j,source_seconds=count/fps,seconds=elapsed,
                single_person_only=True,throughput_hz=j/elapsed,lane_compute_ms_p50_p95=np.percentile(latency,[50,95]).tolist(),
                events=len(events),hits={k:sum(e['results'].get(k,{}).get('hit',False) for e in events)
                                         for k in ('shallow_depth','forward_lean')})
    if args.queue:
        report['queue_rows']=write_queue(args.queue,events,args.budget)
    print(json.dumps(report))
    if args.report:args.report.write_text(json.dumps(report,indent=2),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video',type=Path,required=True,help='One person throughout, no camera cuts')
    ap.add_argument('--view',required=True,choices=['side','diagonal'])
    ap.add_argument('--policy',choices=['mean','any'],default='mean')
    ap.add_argument('--report',type=Path)
    ap.add_argument('--queue',type=Path,help='Write blank labels at prioritized timestamps to a new CSV')
    ap.add_argument('--budget',type=int,default=10,help='Maximum review windows in CSV')
    run(ap.parse_args())
