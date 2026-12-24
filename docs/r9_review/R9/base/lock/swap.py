"""Synthetic same-spot substitution with real detections. No model fitting or video export."""
from pathlib import Path
import argparse,hashlib,sys,json
from collections import Counter
from itertools import groupby
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evidence import cases,cache_file
from station import SameBottom,feet,np
from observe import pose_ok
from return_guard import ReturnGuard
from verified import VerifiedStation,ConsensusStation

def read(path):
    rows=[]
    with np.load(path,allow_pickle=False) as z:
        offset,b,c,p=(z[k] for k in ('ptr','box','c','pose'))
        for a,d in zip(offset,offset[1:]):
            rows.append((b[a:d],c[a:d],p[a:d]))
    return rows

def clean(frame):
    b,c,p=frame
    return len(b)==1 and pose_ok(p[0]) and feet(p[0]) is not None

def episode(rows):
    # Independent of tracker success or action labels. Use at most one excerpt per video.
    for ok,g in groupby(rows,clean):
        if ok:
            seq=list(g)
            if len(seq)>=23:return seq[:23]

def shifted(seq,offset):
    for b,c,p in seq:
        q=p.copy()
        q[:,:,:2]+=offset
        yield (b+np.tile(offset,2),c,q)

def run(seq,start=0):
    tracker=SameBottom()
    verified=VerifiedStation()
    vote=ConsensusStation()
    guards={'confirm':ReturnGuard(),'change':ReturnGuard(True)}
    count=Counter()
    for i,(b,c,p) in enumerate(seq):
        t=i/7.5
        if i==0:
            j=0
            tracker.start(t,b,c,j,p[j])
            verified.start(t,b,c,j,p[j])
            vote.start(t,b,c,j,p[j])
            k=v=j
        else:
            j=tracker.step(t,b,c,lambda k:pose_ok(p[k]),p)
            k=verified.step(t,b,c,lambda k:pose_ok(p[k]),p)
            v=vote.step(t,b,c,lambda k:pose_ok(p[k]),p)
        if i>=start and v>=0:count['vote']+=1
        if vote.state=='expired':count['vote_prompt']=1
        if i>=start and k>=0:count['verified']+=1
        if verified.state=='expired':count['verified_prompt']=1
        if tracker.state=='expired':count['auto_prompt']=1
        if i==7:count['ready']=int(tracker.state=='locked')
        signal=c[j] if j>=0 else None
        for name,guard in guards.items():
            reason=guard.check(t,tracker.state,signal)
            if reason:count[name+'_prompt']=1
            if i>=start and j>=0 and not reason:count[name]+=1
        if i>=start and j>=0:count['auto']+=1
    for name in ('auto','confirm','change','verified','vote'):
        count[name]+=0
        count[name+'_prompt']+=0
        count[name+'_any']=int(count[name]>0)
    count['trials']=1
    count['frames']=len(seq)-start
    return count

def compare(calib,cache,split):
    empty=(np.empty((0,4)),np.empty((0,256)),np.empty((0,17,3)))
    data={}
    clips=Counter()
    for key,_,_ in cases(calib,split,'single'):
        rows=read(cache_file(cache,'single',key))
        e=episode(rows)
        if e is not None:data[key]=e
        idx=next((i for i,q in enumerate(rows) if clean(q)),None)
        if idx is not None:clips.update(run(rows[idx:]))
    out=dict(eligible=len(data),full_clips=dict(clips))
    for delay in [0,5]:
        control,swap=Counter(),Counter()
        for key,seq in data.items():
            start=seq[:8]+[empty]*delay
            control.update(run(start+seq[8:],len(start)))
            for other,donor in data.items():
                if key.split('_squat_')[0]==other.split('_squat_')[0]:continue
                if key.split('_')[-1]!=other.split('_')[-1]:continue
                # Fixed translation only. The donor retains clothes, limb proportions and motion.
                offset=feet(seq[7][2][0])-feet(donor[8][2][0])
                swap.update(run(start+list(shifted(donor[8:],offset)),len(start)))
        out['empty_'+str(delay)]=dict(self_return=dict(control),other_return=dict(swap))
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('calib','cache','output'):ap.add_argument(name,type=Path)
    a=ap.parse_args()
    report={s:compare(a.calib,a.cache,s) for s in ('val','test')}
    report['sha256']={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ('station.py','return_guard.py','swap.py','verified.py')}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(report))
