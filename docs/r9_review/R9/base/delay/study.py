"""R5 local-pose replay with two output policies sharing one set of scores.

The data loop is adapted from lock/eval_bridge.py, intentionally without changes
to the detector, scorer, tracker, pose fallback, or confidence thresholds.
"""
import argparse,csv,json,sys,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
LOCK=HERE.parent/'lock'
sys.path.insert(0,str(LOCK))
from evidence import cases,cache_file
from local_bridge import LocalBridge
from verified import VerifiedStation
from squat_mix import Trial,cv2,np,center,pose_ok,local,load,ROOT,open_video,summary,TASKS
from validate import switches


class ConfirmOutput:
    """Only release bridge-time events on a direct, same-generation observation."""
    horizon=4/7.5
    def __init__(self):
        self.pending=[]
        self.prev=None
        self.direct=None
        self.token=None
        self.counts={k:Counter() for k in TASKS}
        self.wait={k:[] for k in TASKS}

    def count(self,event,key):
        k=next(iter(event['results']))
        self.counts[k][key]+=1
        if event['results'][k]['hit']:self.counts[k][key+'_alerts']+=1
        return k

    def discard(self,reason):
        for e in self.pending:
            self.count(e,'drop_'+reason)
            self.count(e,'dropped')
        self.pending.clear()
        self.direct=None
        self.token=None

    def step(self,t,state,token,direct,events):
        out=[]
        if self.prev is not None and t<=self.prev:self.discard('clock')
        self.prev=t
        if self.direct is not None:
            if token!=self.token:self.discard('identity')
            elif t-self.direct>self.horizon+1e-6:self.discard('timeout')
            elif state not in ('locked','missing'):self.discard(state)
        scored=[e for e in events if 'results' in e]
        if direct and state=='locked':
            for e in self.pending:
                k=self.count(e,'released')
                self.wait[k].append(t-e['emitted_s'])
                out.append(dict(e,emitted_s=t))
            self.pending.clear()
            self.direct=t
            self.token=token
            return out+scored
        for e in scored:
            self.count(e,'held')
            self.pending.append(e)
        if self.direct is None or state!='missing':self.discard('unsafe')
        return out

def one(item):
    calib,cache,kind,(key,donor,side),labels=item
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    bridge=LocalBridge(local.net)
    with np.load(cache_file(cache,kind,key),allow_pickle=False) as z:
        t,ptr,hidden,box,colors,poses=(z[k] for k in ('t','ptr','hidden','box','c','pose'))
        assert side==bool(z['side'].item())
        duration=float(z['duration'])
    caps=[open_video(calib/'videos_squat'/(k+'.mp4')) for k in (key,donor) if k]
    tr=Trial('station',labels[0]['view'])
    sel=tr.tr=VerifiedStation()
    delayed=Trial('station',labels[0]['view'])
    gate=ConfirmOutput()
    started=False
    stats=Counter()
    try:
        for i,time in enumerate(t):
            sec=float(time)
            for cap in caps:
                if i and not cap.grab():raise IOError('skip failed')
                if not cap.grab():raise IOError('read failed')
            def image():
                stats['lookups']+=1
                frames=[]
                for cap in caps:
                    ok,img=cap.retrieve()
                    if not ok:raise IOError('decode failed')
                    if not donor:return img
                    frames.append(cv2.resize(img,(360,640),interpolation=cv2.INTER_AREA))
                if hidden[i]:frames[0].fill(114)
                return np.concatenate(frames[::-1] if side else frames,axis=1)
            cut=slice(ptr[i],ptr[i+1])
            b,c,p=box[cut],colors[cut],poses[cut]
            def valid(j):return pose_ok(p[j])
            if not started:
                opts=[j for j in range(len(b)) if (not donor or (center(b[j])[0]>=360)==side) and valid(j)]
                if not opts:continue
                j=max(opts,key=lambda j:b[j,3]-b[j,1])
                sel.start(sec,b,c,j,p[j])
                started=True
            else:j=sel.step(sec,b,c,valid,p)
            if j>=0:
                pose=p[j]
                bridge.accept(sec,pose)
                tr.last_wrong=bool(donor and (hidden[i] or (center(b[j])[0]>=360)!=side))
                stats['direct_wrong']+=int(tr.last_wrong)
            else:
                pose=bridge.recover(sec,sel,b,image)
                tr.last_wrong=False
                if pose is not None:
                    stats['bridged']+=1
                    tr.last_wrong=bool(donor and (hidden[i] or (pose[11:13,0].mean()>=360)!=side))
                    stats['bridge_wrong']+=int(tr.last_wrong)
                    tr.fb.downgrade_until=max(tr.fb.downgrade_until,bridge.until)
            events=tr.fb.update(sec,pose,sel.generation,sel.state not in ('missing','locked'))
            if j<0 and pose is not None:stats['bridge_events']+=sum('results' in e for e in events)
            tr.add(events)
            delayed.last_wrong=tr.last_wrong
            delayed.add(gate.step(sec,sel.state,sel.generation,j>=0,events))
    finally:
        for cap in caps:cap.release()
    labels=[r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s'])<=duration+.006]
    gate.discard('end')
    return tr.finish(labels)[1],stats,delayed.finish(labels)[1],gate


def check_gate():
    task=TASKS[0]
    e=dict(emitted_s=.13,bottom_s=.04,results={task:dict(hit=True)})
    def begin():
        g=ConfirmOutput()
        assert g.step(0.,'locked',1,True,[])==[]
        assert g.step(.13,'missing',1,False,[e])==[]
        return g
    g=begin()
    out=g.step(.26,'locked',1,True,[])
    assert len(out)==1 and out[0]['emitted_s']==.26 and e['emitted_s']==.13
    assert not g.step(.39,'locked',1,True,[])
    for t,state,token in [(.26,'ambiguous',1),(.26,'low_pose',1),(.26,'confirming',1),(.26,'locked',2),(.55,'locked',1),(.13,'locked',1)]:
        g=begin()
        assert not g.step(t,state,token,state=='locked',[])
        assert not g.step(t+.13,'locked',token,True,[])
        assert g.counts[task]['dropped_alerts']==1

def aggregate(rows,frozen):
    immediate=dict(counts=dict(sum((s for d,s,_,g in rows),Counter())))
    delayed={}
    analysis={}
    for k in TASKS:
        direct=[d[k] for d,_,_,_ in rows]
        wait=[w[k] for _,_,w,_ in rows]
        immediate[k]=summary(direct)
        delayed[k]=summary(wait)
        counts=sum((g.counts[k] for _,_,_,g in rows),Counter())
        times=[v for _,_,_,g in rows for v in g.wait[k]]
        assert counts['held']==counts['released']+counts['dropped']
        assert counts['held_alerts']==counts['released_alerts']+counts['dropped_alerts']
        assert counts['released']==len(times)
        analysis[k]=dict(counts=dict(counts),released_wait_s_p50_p95=np.percentile(times,[50,95]).tolist() if times else None,
                         paired_changes=switches(direct,wait))
    assert immediate==frozen,'Evidence disagrees with lock/bridge.json'
    assert sum(d['counts'].get('held',0) for d in analysis.values())==immediate['counts'].get('bridge_events',0)
    return dict(clips=len(rows),immediate=immediate,delayed=delayed,analysis=analysis)

def run(a):
    cv2.setNumThreads(1)
    by=defaultdict(list)
    with open(a.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):by[r['clip_id']].append(r)
    frozen=json.loads((LOCK/'bridge.json').read_text(encoding='utf8'))
    report={'horizon_s':ConfirmOutput.horizon}
    with ThreadPoolExecutor(a.workers) as pool:
        for kind in ('mix','single'):
            report[kind]={}
            for split in ('val','test'):
                items=[(a.calib,a.cache,kind,x,by[x[0]]) for x in cases(a.calib,split,kind)]
                rows=list(pool.map(one,items))
                block=aggregate(rows,frozen[kind][split])
                report[kind][split]=block
                print(kind,split,[(k,block['delayed'][k]['tp'],block['delayed'][k]['false_alerts'],block['analysis'][k]['counts']) for k in TASKS],flush=True)
    report['sha256']={p.relative_to(HERE.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [Path(__file__).resolve(),LOCK/'bridge.json',LOCK/'local_bridge.py',LOCK/'verified.py',LOCK/'runtime.py',LOCK/'station.py',LOCK/'squat_mix.py',HERE.parent/'validate.py']}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')

def check_saved():
    data=json.loads((HERE/'results.json').read_text(encoding='utf8'))
    ref=json.loads((LOCK/'bridge.json').read_text(encoding='utf8'))
    for n,h in data['sha256'].items():assert hashlib.sha256((HERE.parent/n).read_bytes()).hexdigest()==h,n
    for kind in ('mix','single'):
        for split in ('val','test'):
            d=data[kind][split]
            assert d['immediate']==ref[kind][split]
            for k in TASKS:
                a,b=d['immediate'][k],d['delayed'][k]
                c=Counter(d['analysis'][k]['counts'])
                x=d['analysis'][k]['paired_changes']
                assert c['held']==c['released']+c['dropped']
                assert c['held_alerts']==c['released_alerts']+c['dropped_alerts']
                assert b['tp']==a['tp']-x['lost_tp']+x['gained_tp']
                assert b['fp']==a['fp']-x['lost_fp']+x['gained_fp']
                assert b['strict_f1']==2*b['tp']/(b['tp']+b['positives']+b['false_alerts'])
    print('PASS output delay gate, R5 bridge parity and paired scores')

if __name__=='__main__':
    check_gate()
    if sys.argv[1:]==['--check']:
        check_saved()
    else:
        ap=argparse.ArgumentParser()
        for k in ('calib','cache','output'):ap.add_argument(k,type=Path)
        ap.add_argument('--workers',type=int,default=2,choices=[1,2])
        run(ap.parse_args())
