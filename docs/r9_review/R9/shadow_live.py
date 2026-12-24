"""Read-only shadow adapter for R7 side/diagonal streams. Public heads never emit user alerts."""
from pathlib import Path
import sys,json,argparse,hashlib
ROOT8=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT8),str(ROOT8/'adaptive')]
from engine import Adaptive
from front import FrontShadow
from detector import load
from run import run
from motion import Window,probability,np,TASKS
from transfer_features import from_window,NAMES

def weights(folder):
    w=json.loads((folder/'public_weights.json').read_bytes());assert not w['production_enabled'] and w['scope']=='shadow_only'
    for t in TASKS:assert w['models'][t]['features']==NAMES[t]
    out=w['models']
    calibration=folder/'calibrated_depth.json'
    if calibration.is_file():
        c=json.loads(calibration.read_bytes())
        if (c.get('production_enabled') is not False or c.get('scope')!='shadow_only'
                or c.get('public_weights_sha256')!=hashlib.sha256((folder/'public_weights.json').read_bytes()).hexdigest()):
            raise ValueError('Calibration is not bound to these public weights')
        out['_depth_calibration']=c['model']
    return out

def evaluate(win,e,now,models):
    bottom=e['bottom_s'];obs,reason=win.at(bottom,now,focus=False)
    v=from_window(win,bottom,now) if obs else {};result={}
    for task,old in e['results'].items():
        if task not in TASKS:continue
        m=models[task];base=old.get('score');skip=old.get('suppressed',False) or base is None or e.get('provisional_history',False)
        score=None if skip or task not in v else float(probability(m,v[task]));flag=score is not None and score>=m['threshold']
        # Fixed weak vote in threshold-relative units. Never re-enable a suppressed alert.
        mix=base if score is None else float(np.clip(base+.35*(score-m['threshold']),0,1))
        agreement=bool(old['hit']) if score is None else mix>=old['threshold']
        result[task]=dict(status='blocked' if skip else reason if score is None and not obs else 'missing_geometry' if score is None else 'scored',
                          public_score=score,public_hit=flag,hybrid_score=mix,hybrid_hit=agreement)
        cal=models.get('_depth_calibration') if task=='shallow_depth' else None
        if cal is not None:
            if score is None:
                z,hit=base,bool(old['hit'])
            else:
                probs=np.clip([base,score],.001,.999)
                z=float(probability(cal,np.log(probs/(1.-probs))))
                hit=z>=cal['threshold']
            result[task].update(calibrated_score=z,calibrated_hit=hit)
    return result

class Shadow(Adaptive):
    def __init__(self,net,view,models):
        self.public=models
        super().__init__(net,view,fast=12,solo=False,carry=False)
    def reset(self):
        super().reset();self.window=Window();self.last_input=None
    def step(self,t,img,point=None,*,det=None):
        if not np.isfinite(t) or (point is None and self.last_input is not None and t<=self.last_input):
            self.reset();raise ValueError('Non-increasing time. Reselect the person.')
        events=super().step(t,img,point,det=det);self.last_input=t
        p=self.primary;ok=self.state=='locked' and p.source=='direct'
        self.window.push(t,p.last_pose if ok else None,p.selector.generation,ok and self.last_clear==t,self.state)
        for e in events:
            if e.get('results'):e['r8_research_only']=evaluate(self.window,e,t,self.public)
        return events

def main():
    ap=argparse.ArgumentParser();src=ap.add_mutually_exclusive_group(required=True);src.add_argument('--camera',type=int);src.add_argument('--video',type=Path)
    init=ap.add_mutually_exclusive_group(required=True);init.add_argument('--pick',action='store_true');init.add_argument('--point',type=float,nargs=2)
    ap.add_argument('--view',required=True,choices=['side','diagonal','front']);ap.add_argument('--samples',type=int,default=0);ap.add_argument('--show',action='store_true')
    ap.add_argument('--start',type=float,default=0.);ap.add_argument('--report',type=Path);a=ap.parse_args();a.profile='safe';a.peak=12.
    if a.report and (a.report.exists() or not a.report.parent.is_dir()):ap.error('Choose an unused report filename')
    net=load(ROOT8/'base/models');models=weights(ROOT8/'results')
    run(a,engine=FrontShadow(net,models['knee_valgus']) if a.view=='front' else Shadow(net,a.view,models))
if __name__=='__main__':main()
