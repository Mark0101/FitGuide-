"""Select a person by pointing at their torso. Processing is local and advisory."""
from pathlib import Path
import sys,json,time,argparse
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from runtime import TargetSession,load,cv2,np,ROOT

class Preview:
    def __init__(self):
        self.name='FitGuide | R: reselect | Space: next | Q: close'
        self.point=None
        self.selecting=False
        self.hud={}
        cv2.namedWindow(self.name,cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.name,self.click)
        self.size=None
    def click(self,event,x,y,flags,param):
        if self.selecting and event==cv2.EVENT_LBUTTONDOWN and self.size is not None:
            self.point=(x/self.size[0],y/self.size[1])
    def display_events(self,t,events):
        for e in events:
            for k,v in e.get('results',{}).items():
                label='Shallow' if k=='shallow_depth' else 'Lean'
                msg='uncertain' if v.get('suppressed') else ('flag' if v['hit'] else 'no flag')
                self.hud[label]=(t,msg,'low' if v['confidence']=='低' else 'medium')
            if 'invalid_score' in e:
                self.hud['Rep quality']=(t,'flag' if e['flag'] else 'no flag','low' if e['confidence']=='低' else 'medium')
        self.now=t
    def render(self,img,session,status,selecting):
        self.selecting=selecting
        if selecting or status!='locked':self.hud.clear()
        h,w=img.shape[:2]
        scale=min(1.,980/w,720/h)
        self.size=(round(w*scale),round(h*scale))
        canvas=cv2.resize(img,self.size,interpolation=cv2.INTER_AREA)
        if session.box is not None and not selecting:
            x,y,r,b=np.rint(session.box*scale).astype(int)
            cv2.rectangle(canvas,(x,y),(r,b),(65,227,163),2)
        color=(65,227,163) if status=='locked' else (70,190,255)
        cv2.rectangle(canvas,(0,0),(canvas.shape[1],32),(34,28,27),-1)
        cv2.putText(canvas,status,(9,22),cv2.FONT_HERSHEY_SIMPLEX,.50,color,1,cv2.LINE_AA)
        line=canvas.shape[0]-10
        for label,(t,msg,confidence) in self.hud.items():
            if self.now-t>1.4:continue
            cv2.rectangle(canvas,(0,line-18),(canvas.shape[1],line+6),(34,28,27),-1)
            cv2.putText(canvas,f'{label}  {msg}  ({confidence})',(9,line),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
            line-=24
        cv2.imshow(self.name,canvas)
        key=cv2.waitKey(12 if selecting else 1)&255
        if key in (27,ord('q')) or cv2.getWindowProperty(self.name,cv2.WND_PROP_VISIBLE)<1:return 'exit'
        if key==ord('r'):return 'select'
        if selecting and key==32:return 'advance'
        return 'continue'

def run(args, *, engine=None):
    cv2.setNumThreads(1)
    if not np.isfinite(args.start) or args.start<0 or args.samples<0:raise ValueError('Invalid starting time or sample limit')
    session=engine if engine is not None else TargetSession(load(ROOT/'models'),args.view,not args.short_only,
                          args.station,scaled=args.stance,guard=args.guard,manual_return=args.manual_return)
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
            if point is not None:target=t+1/7.5
            elif live and t>=target+1/7.5:target=t+1/7.5
            else:target+=1/7.5
            tic=time.perf_counter()
            try:
                events=session.step(t,img,point)
            except ValueError:
                if point is None or display is None:raise
                status='Ambiguous - click a clear torso'
                selecting=True;point=None
                continue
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
                status_counts=dict(states),events=dict(counters),short_only=args.short_only,station=args.station,stance=args.stance,
                guard=args.guard,manual_return=args.manual_return)
    if engine is not None:result['review']=engine.finalize()
    print(json.dumps(result))
    if args.report:args.report.write_text(json.dumps(result,indent=2),encoding='utf8')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    src=ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--camera',type=int)
    src.add_argument('--video',type=Path)
    init=ap.add_mutually_exclusive_group(required=True)
    init.add_argument('--point',nargs=2,type=float,metavar=('X','Y'),help='Normalized point on torso in first frame')
    init.add_argument('--pick',action='store_true',help='Show a local preview. Click a clear torso to start.')
    ap.add_argument('--show',action='store_true')
    ap.add_argument('--view',choices=['side','diagonal'],required=True)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--short-only',action='store_true',help='Expire after 1.2 s instead of 4 s')
    mode.add_argument('--station',action='store_true',help='Use a fixed tripod and a designated stationary foot position')
    mode.add_argument('--stance',action='store_true',help='Use body-scaled stationary foot position on a fixed camera')
    ap.add_argument('--guard',choices=['off','history','consensus'],default='off',
                    help='With --station only. Ignore unexpected clothing until consistency returns.')
    ap.add_argument('--manual-return',action='store_true',
                    help='Require another click after ambiguity, immediate clothing change or >0.55s gap')
    ap.add_argument('--start',type=float,default=0.,help='Seconds to skip before selecting')
    ap.add_argument('--samples',type=int,default=0)
    ap.add_argument('--report',type=Path)
    args=ap.parse_args()
    if args.guard!='off' and not args.station:ap.error('--guard requires --station')
    run(args)
