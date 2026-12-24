"""Run a shared detector with two separate trackers. The experimental path cannot issue corrections."""
import sys,csv,argparse
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from group import Grouped,group
from session import np,clothes,split,detect,pose_ok,point_seed,options,proposal
from observe import ROOT,load
from live import run

def positives(events):
    return [(task,e) for e in events for task,v in e.get('results',{}).items() if v['hit']]

def new_clips(primary,secondary):
    chosen=[]
    for task,e in sorted(secondary,key=lambda x:x[1]['bottom_s']):
        t=e['bottom_s']
        if any(k==task and abs(row['bottom_s']-t)<=.40 for k,row in primary):continue
        if any(k==task and abs(row['bottom_s']-t)<=.40 for k,row in chosen):continue
        chosen.append((task,e))
    return chosen

class Parallel:
    def __init__(self,net,view,path=None):
        self.net=net
        self.view=view
        self.path=path
        self.history=[]
        self.total=Counter()
        self.selections=0
        self.reset()
    def reset(self):
        if hasattr(self,'primary'):self.collect()
        self.primary=Grouped(self.view,'base')
        self.reviewer=Grouped(self.view,'group')
        self.direct_hits=[]
        self.review_hits=[]
    def collect(self):
        self.total.update(self.reviewer.stats)
        self.history.extend((self.selections,k,e) for k,e in new_clips(self.direct_hits,self.review_hits))
        self.direct_hits.clear()
        self.review_hits.clear()
        self.reviewer.stats.clear()
    @property
    def state(self):return self.primary.state
    @property
    def box(self):return self.primary.box
    @property
    def reason(self):return None
    def step(self,t,frame,point=None):
        if point is not None:self.reset()
        if point is None and self.state in ('expired','unselected'):return []
        strong,weak=split(detect(self.net,frame),frame.shape[0])
        colors=np.array([clothes(frame,b) for b in strong],dtype='f').reshape(-1,256)
        poses={}
        def valid(j):
            if j not in poses:poses[j]=self.net.estimate(frame,[strong[j]])[0][0]
            return pose_ok(poses[j])
        def get(name):
            det=options(self.reviewer.selector,weak,frame.shape[0])
            if name=='group':det=group(det)
            elif name!='weak':raise ValueError('Only weak candidates and their fragments are supported')
            return proposal(self.net,frame,det)
        idx=None
        if point is not None:
            q=np.asarray(point,dtype=float)
            if q.shape!=(2,) or not np.isfinite(q).all() or np.any((q<0)|(q>1)):raise ValueError('Invalid point')
            idx=point_seed(strong,q*np.array(frame.shape[1::-1]))
            if idx is None or not valid(idx):raise ValueError('Click a single clearly visible person')
            self.selections+=1
        a=self.primary.observe(t,strong,colors,poses,valid,get,idx)
        b=self.reviewer.observe(t,strong,colors,poses,valid,get,idx)
        self.direct_hits.extend(positives(a))
        self.review_hits.extend(positives(b))
        # Only the initial high-score tracker reaches live.py and its preview.
        return a
    def finish(self):return self.primary.finish()
    def finalize(self):
        self.collect()
        totals=Counter(k for _,k,e in self.history)
        if self.path:
            with self.path.open('x',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f)
                w.writerow(['selection','start_s','bottom_s','end_s','confidence','target_visible',
                            'is_squat','shallow_depth','forward_lean','unclear','notes'])
                # Same physical rep may trigger both tasks. Reviewers see neither predicted label.
                unique=[]
                for sid,k,e in self.history:
                    t=e['bottom_s']
                    if any(s==sid and abs(x-t)<=.2 for s,x in unique):continue
                    w.writerow([sid,round(max(0,t-1.4),3),round(t,3),round(t+1.4,3),'低','','','','','',''])
                    unique.append((sid,t))
                totals['queue_rows']=len(unique)
        return dict(extra_flags=len(self.history),additional_pose_calls=self.total['weak_poses'],
                    accepted_supplements=self.total['weak'],counts=dict(totals),live_alerts_from_review=0)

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
    a=ap.parse_args()
    if a.queue and a.video is None:ap.error('Review timestamps need an existing video. Camera images are never saved.')
    paths=[p.resolve() for p in (a.queue,a.report) if p]
    if len(paths)!=len(set(paths)) or any(p.exists() or not p.parent.is_dir() for p in paths):
        ap.error('Choose different new output files in existing directories')
    a.station=True
    a.stance=a.short_only=a.manual_return=False
    a.guard='history'
    run(a,engine=Parallel(load(ROOT/'models'),a.view,a.queue))
if __name__=='__main__':main()
