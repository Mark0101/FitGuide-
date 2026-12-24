"""Research only: one person in a continuous clip, with a timed 15 Hz shared tracker."""
from pathlib import Path
import sys,argparse,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from extract_timeout import TimedLive,load,ROOT,cv2,np
from dual_live import Dual
from review_queue import write_queue

def pose_stream(video):
    cv2.setNumThreads(1)
    tracker=TimedLive(load(ROOT/'models'))
    cap=cv2.VideoCapture(str(video),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps<14.99:
            raise ValueError('Need a constant-rate 15 fps or faster single-person video')
        sample=frame=0
        while cap.grab():
            t=frame/fps
            frame+=1
            if t+1.e-6<sample/15:continue
            sample+=1
            ok,img=cap.retrieve()
            if not ok:raise IOError('Could not decode video')
            p,i=tracker.update(t,img)
            yield t,p,i
    finally:
        cap.release()

def cached(file):
    with np.load(file,allow_pickle=False) as a:
        if 'misses' not in a:raise ValueError('Expected a timed 15 Hz cache file')
        yield from zip(a['t'],a['pose'],a['ids'],strict=True)

def run(args):
    data=pose_stream(args.video) if args.video is not None else cached(args.cache)
    model=Dual(args.view,('mean',))
    seen=0
    events=[]
    def emit(rows):
        for e in rows:
            print(json.dumps(e,ensure_ascii=False,allow_nan=False),flush=True)
            events.append(e)
    for t,p,i in data:
        emit(model.step(float(t),p,int(i))['mean'])
        seen+=1
    if not seen:raise ValueError('Empty input')
    emit(model.finish()['mean'])
    result=dict(samples=seen,events=len(events),mean_fusion=True,single_person_only=True,
                hits={k:sum(e['results'].get(k,{}).get('hit',False) for e in events)
                      for k in ('shallow_depth','forward_lean')})
    if args.queue:result['queue_rows']=write_queue(args.queue,events,args.budget)
    print(json.dumps(result))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--video',type=Path)
    src.add_argument('--cache',type=Path)
    ap.add_argument('--view',choices=['side','diagonal'],required=True)
    ap.add_argument('--queue',type=Path)
    ap.add_argument('--budget',type=int,default=10)
    run(ap.parse_args())
