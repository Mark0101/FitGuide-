"""Local, read-only squat replay or optional camera trial. Outputs JSON lines, no video writes."""
import argparse, sys, time, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from extract_rtm import Track,load
from recover import Recover
from depth.depth_live import DepthLive
from lean.lean_stream import LeanStream
from quality_live import Quality
from guard.action import Gate
from rescue.stream import FACTORIES
from gap_policy import ConfirmGap

class Session:
    def __init__(self,net,view,quality_weights=None,use_guard=False,depth_head='r2',confirm_gap=False):
        self.track=Track(net)
        self.recover=Recover(net)
        self.depth_head=depth_head
        self.depth=DepthLive(view) if depth_head=='r2' else FACTORIES[depth_head](view)
        self.lean=LeanStream(view)
        self.quality_weights=quality_weights
        self.quality=Quality(view,quality_weights) if quality_weights else None
        self.last=None
        self.gate=Gate() if use_guard else None
        self.rejected=0
        self.gap=ConfirmGap() if confirm_gap else None

    def filter_event(self,event):
        if event is None or self.gate is None:
            return event
        result=self.gate.tag(event)
        if result['accept_squat']:
            return result
        self.rejected+=1
        return None

    def finish(self,t):
        return self.filter_event(self.quality.finish(t)) if self.quality else None

    def step(self,t,bgr):
        if self.last is not None and not 0<t-self.last<=.55:
            count=self.rejected
            self.__init__(self.track.net,self.depth.view,self.quality_weights,self.gate is not None,self.depth_head,self.gap is not None)
            self.rejected=count
        self.last=t
        direct,num=self.track.update(bgr)
        fixed=self.recover.update(bgr,direct,num)
        return self.score(t,fixed,num)

    def score(self,t,fixed,num):
        if self.gate is not None:
            self.gate.update(t,fixed,num)
        wait=self.gap is not None and self.gap.skip(t,fixed,num)
        a=None if wait and self.depth_head=='shared' else self.depth.push(t,fixed,num)
        b=None if wait else self.lean.push(t,fixed,num)
        if self.gap:
            if self.depth_head=='shared':self.gap.tag(a)
            self.gap.tag(b)
        c=self.quality.push(t,fixed,num) if self.quality else None
        return [e for e in map(self.filter_event,(a,b,c)) if e is not None]

def run(args):
    cv2.setNumThreads(1)
    net=load(args.models)
    session=Session(net,args.view,args.quality_weights,getattr(args,'guard',False),getattr(args,'depth_head','r2'),getattr(args,'confirm_gap',False))
    camera=args.camera is not None
    cap=cv2.VideoCapture(args.camera if camera else str(args.video))
    if not cap.isOpened(): raise IOError('Cannot open input')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not camera and (fps<7.5 or not np.isfinite(fps)): raise ValueError('Video must have >=7.5 fps')
    if camera: cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    events=[]
    duration=[]
    i=0
    next_t=0.
    start=time.perf_counter()
    try:
        while not args.samples or len(duration)<args.samples:
            if not cap.grab(): break
            t=(time.perf_counter()-start) if camera else i/fps
            i+=1
            if t<next_t-1e-6: continue
            next_t=max(next_t+1/7.5,t) if camera else next_t+1/7.5
            ok,bgr=cap.retrieve()
            if not ok: raise IOError('Cannot decode current frame')
            tic=time.perf_counter()
            received=session.step(t,bgr)
            duration.append((time.perf_counter()-tic)*1000)
            for e in received:
                events.append(e)
                print(json.dumps(e,ensure_ascii=False),flush=True)
    finally:
        cap.release()
    if duration and session.quality:
        last=session.finish(t)
        if last:
            events.append(last)
            print(json.dumps(last,ensure_ascii=False),flush=True)
    elapsed=time.perf_counter()-start
    if not duration: raise IOError('Input contained no usable frames')
    stats=dict(samples=len(duration),source_frames=i,view=args.view,seconds=elapsed,
               elapsed_source_s=t,processed_samples_per_second=len(duration)/elapsed,
               sample_compute_ms_p50_p95=np.percentile(duration,[50,95]).tolist(),
               samples_over_133ms=int(np.sum(np.array(duration)>1000/7.5)),
               events={k:sum(k in e.get('results',{}) for e in events) for k in ('shallow_depth','forward_lean')})
    stats['events']['whole_squat']=sum('invalid_score' in e for e in events)
    stats['depth_head']=session.depth_head
    stats['confirm_gap']=session.gap is not None
    if session.gate is not None:
        stats['guard']=dict(accepted=len(events),rejected=session.rejected)
    print(json.dumps(stats,ensure_ascii=False))
    if args.report: args.report.write_text(json.dumps(stats,indent=2),encoding='utf8')
    return stats

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--video',type=Path)
    src.add_argument('--camera',type=int)
    ap.add_argument('--view',required=True,choices=['side','diagonal'])
    ap.add_argument('--models',type=Path,default=ROOT/'models')
    ap.add_argument('--quality-weights',type=Path,default=ROOT/'quality_weights.json')
    ap.add_argument('--samples',type=int,default=0)
    ap.add_argument('--report',type=Path)
    ap.add_argument('--guard',action='store_true',help='Suppress events with insufficient squat support, including missing observations')
    ap.add_argument('--confirm-gap',action='store_true',help='Wait for a second missing sample before ending lean or shared depth candidates')
    ap.add_argument('--depth-head',choices=['r2',*FACTORIES],default='r2',help='Use an optional R3 depth model in shadow mode')
    run(ap.parse_args())
