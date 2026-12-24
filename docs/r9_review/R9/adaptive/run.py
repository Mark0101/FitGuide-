"""One session per invocation. Uses the unmodified R6 display and R7 sampling cadence."""
from pathlib import Path
import sys,argparse,json,time
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import Adaptive,FileTrial,ROOT,np
from live import Preview
from observe import load,cv2

def run(args, *, engine=None):
    cv2.setNumThreads(1)
    if not np.isfinite(args.start) or args.start<0 or args.samples<0:raise ValueError('Invalid starting time or sample limit')
    session=engine
    if session is None:raise ValueError('A session is required')
    live=args.camera is not None
    cap=cv2.VideoCapture(args.camera if live else str(args.video))
    if not cap.isOpened():raise IOError('Cannot open source')
    if live:cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    rate=cap.get(cv2.CAP_PROP_FPS)
    if not live and (not np.isfinite(rate) or rate<7.49):
        cap.release()
        raise ValueError('Need at least 7.5 fps')
    point=args.point
    display=None
    count=0
    target=args.start
    states=Counter()
    counters=Counter()
    switches=0
    timings=[]
    def emit(events):
        for e in events:
            print(json.dumps(e,ensure_ascii=False,allow_nan=False),flush=True)
            for task,r in e.get('results',{}).items():
                counters[task+'_events']+=1
                counters[task+'_alerts']+=int(r['hit'])
            if 'invalid_score' in e:counters['whole_squat']+=1
    selecting=args.pick
    stopped=False
    start=time.perf_counter()
    status='Click torso to start'
    try:
        if args.pick or args.show:display=Preview()
        while not args.samples or len(timings)<args.samples:
            if not cap.grab():break
            t=time.perf_counter()-start if live else count/rate
            count+=1
            if t+1.e-6<target:continue
            ok,img=cap.retrieve()
            if not ok:raise IOError('decode failed')
            if display:
                while selecting:
                    command=display.render(img,session,status,True)
                    if command=='exit':
                        stopped=True
                        break
                    if command=='advance':
                        display.point=None
                        break
                    if display.point is not None:
                        point=display.point;display.point=None;selecting=False
                        if live:t=time.perf_counter()-start
                        break
                    if live:break
                if stopped:break
                if selecting:continue
            # Match previous-frame scheduling only for the historical file trial.
            before=session.period() if args.profile=='file' and point is None else None
            tic=time.perf_counter()
            try:
                events=session.step(t,img,point)
            except ValueError:
                if point is None or display is None:raise
                status='Ambiguous - click a clear torso'
                selecting=True;point=None
                continue
            period=before or (1/7.5 if args.profile=='file' else session.period())
            if point is not None or (live and t>=target+period):target=t+period
            else:target+=period
            if point is not None:switches+=1
            point=None
            timings.append((time.perf_counter()-tic)*1000)
            states[session.state]+=1
            if session.state!=status:
                status=session.state
                print(json.dumps(dict(time_s=t,target_state=status,reason=session.reason)),flush=True)
            emit(events)
            if display:
                display.display_events(t,events)
                command=display.render(img,session,status,False)
                if command=='exit':break
                if command=='select' or status=='expired':
                    session.reset();selecting=True;status='Click torso to reselect'
            elif status=='expired':break
    finally:
        cap.release()
        if display:
            try:cv2.destroyWindow(display.name)
            except cv2.error:pass
    if stopped and not timings:return
    if not timings:raise IOError('No usable observations')
    emit(session.finish())
    elapsed=time.perf_counter()-start
    result=dict(samples=len(timings),seconds=elapsed,processed_hz=len(timings)/elapsed,
                compute_ms_p50_p95=np.percentile(timings,[50,95]).tolist(),manual_selections=switches,
                status_counts=dict(states),events=dict(counters),profile=args.profile,peak_hz=args.peak,source='camera' if live else 'video',
                frame_budget_ms=1000./args.peak,over_peak_budget=sum(x>1000./args.peak for x in timings))
    if engine is not None:result['review']=engine.finalize()
    print(json.dumps(result))
    if args.report:args.report.write_text(json.dumps(result,indent=2),encoding='utf8')
    return result

def main():
    ap=argparse.ArgumentParser()
    source=ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--video',type=Path)
    source.add_argument('--camera',type=int)
    init=ap.add_mutually_exclusive_group(required=True)
    init.add_argument('--point',nargs=2,type=float)
    init.add_argument('--pick',action='store_true')
    ap.add_argument('--view',choices=['side','diagonal'],required=True)
    ap.add_argument('--show',action='store_true')
    ap.add_argument('--start',type=float,default=0.)
    ap.add_argument('--samples',type=int,default=0)
    ap.add_argument('--report',type=Path)
    ap.add_argument('--queue',type=Path,help='New local CSV for reviewing an existing video after playback')
    ap.add_argument('--profile',choices=['safe','solo','carry','file'],default='safe',
                    help='safe keeps R6 identity rules. Other modes require a single exerciser. file replicates permissive v11 detection only for recorded clips.')
    ap.add_argument('--peak',type=float,choices=[7.5,10,12,15],default=12.)
    a=ap.parse_args()
    if a.profile=='file' and a.camera is not None:ap.error('file comparison is restricted to single-person recordings')
    if a.video and not a.video.is_file():ap.error('Use an existing video file')
    if a.profile!='safe':
        print('Single-exerciser research mode. Do not use with other people in view.',file=sys.stderr)
    if a.queue and a.video is None:ap.error('Review timestamps need an existing video. Camera images are never saved.')
    paths=[p.resolve() for p in (a.queue,a.report) if p]
    if len(paths)!=len(set(paths)) or any(p.exists() or not p.parent.is_dir() for p in paths):
        ap.error('Choose different new output files in existing directories')
    net=load(ROOT/'models')
    if a.profile=='file':engine=FileTrial(net,a.view,a.queue,fast=a.peak)
    else:engine=Adaptive(net,a.view,a.queue,solo=a.profile!='safe',fast=a.peak,carry=a.profile=='carry')
    run(a,engine=engine)
if __name__=='__main__':main()
