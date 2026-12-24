"""Single-phone FitGuide entry point. Default camera placement: oblique.
The existing R7 score and alerts are preserved verbatim in ``results``. New
multi-view heads are research-only; phone_display is an opt-in reference JSON
contract for the existing real-time UI, not a modification of mini-program pages.
"""
import sys,json,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from shadow_live import Shadow,weights,load,run,np
from singlephone import load_models,evaluate_event
from view_routing import Router,load_router,MESSAGES

class PhoneSession(Shadow):
    """One instance per phone/user stream, BGR frames in upright orientation."""
    def __init__(self,net,folder=None):
        folder=folder or ROOT/'results';self.router=Router(load_router(folder));self.multi=load_models(folder)
        super().__init__(net,'diagonal',weights(folder))
    def reset(self):
        super().reset();self.router.reset();self.guide=None;self.last_guide=None;self.placement=None;self.placement_time=None
        self.placement_token = None
    def step(self,t,img,point=None,*,det=None):
        events=super().step(t,img,point,det=det)
        p=self.primary;ok=self.state=='locked' and p.source=='direct' and self.last_clear==t
        token = p.selector.generation
        if token != self.placement_token:
            self.router.reset()
            self.placement = self.placement_time = self.last_guide = None
            self.placement_token = token
        self.guide=self.router.push(t,p.last_pose if ok else None,token)
        # Bridge a brief occlusion only within the same track generation.
        if self.guide['view']!='unknown':
            self.placement=self.guide['view'];self.placement_time=t-float(self.guide.get('age_s',0.))
        if self.state in ('expired','unselected') or self.placement_time is not None and t-self.placement_time>5.:
            self.placement=None;self.placement_time=None
        effective=self.placement or 'unknown';ready=ok and effective=='diagonal'
        current=dict(self.guide,observed_view=self.guide['view'],view=effective,guidance=MESSAGES[effective],placement_age_s=None if self.placement_time is None else float(t-self.placement_time))
        self.guide=current
        for e in events:
            results=e.get('results',{})
            if 'shallow_depth' in results:e['singlephone_research']=evaluate_event(self.window,e,t,self.multi)
            if results:
                # Never promote a low-confidence or suppressed alert. The verified R7
                # output is still available unchanged in ``results``.
                display={k:{'score':v.get('score'),'hit':bool(ready and v['hit'] and not v.get('suppressed') and v.get('confidence')!='低' and not e.get('provisional_history')),
                    'status':'unconfirmed_view' if not ready else 'uncertain' if v.get('suppressed') or v.get('confidence')=='低' or e.get('provisional_history') else 'r7_reference'} for k,v in results.items()}
                e['phone_display']=dict(view=self.guide['view'],ready=bool(ready),tasks=display,knee_valgus='research_only',guidance=self.guide['guidance'])
        state=(self.state,self.guide['view'])
        if state!=self.last_guide:
            events.insert(0,dict(event='camera_guidance',time_s=float(t),target_state=self.state,ready=bool(ready),**self.guide));self.last_guide=state
        return events


def make_session():return PhoneSession(load(ROOT/'base/models'))


def main():
    ap=argparse.ArgumentParser(description='FitGuide single-phone oblique camera research preview')
    src=ap.add_mutually_exclusive_group(required=True);src.add_argument('--camera',type=int);src.add_argument('--video',type=Path)
    init=ap.add_mutually_exclusive_group(required=True);init.add_argument('--pick',action='store_true');init.add_argument('--point',nargs=2,type=float)
    ap.add_argument('--show',action='store_true');ap.add_argument('--start',type=float,default=0.);ap.add_argument('--samples',type=int,default=0);ap.add_argument('--report',type=Path)
    a=ap.parse_args();a.profile='safe';a.peak=12.;a.view='diagonal'
    if a.report and (a.report.exists() or not a.report.parent.is_dir()):ap.error('Use a new report file')
    run(a,engine=make_session())
if __name__=='__main__':main()
