"""Frozen R5 comparison using only precomputed detections and poses."""
from pathlib import Path
import json,sys,argparse,csv
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from session import StationSession,METHODS,np,center,pose_ok
from recover_cache import seed,signature,fingerprint,cases,cache_file
from squat_mix import match,summary,TASKS
from observe import ROOT

def read(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def query(q,name,i):
    key=name+'_'
    s=q[key+'state'][i]
    if s==-2:raise AssertionError('Observation outside cached set')
    if s==-1:return False
    if s==0:return None
    return tuple(q[key+k][i] for k in ('box','c','p','score'))
def replay(src,extra,labels,mix,methods=METHODS,factory=StationSession):
    a=read(src)
    q=read(extra)
    assert q['signature'].item()==signature(src)
    t,b,c,p,ptr,hidden=[a[n] for n in ['t','box','c','pose','ptr','hidden']]
    side=bool(a['side'].item())
    players={m:factory(labels[0]['view'],m) for m in methods}
    labels=[r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s'])<=float(a['duration'])+.006]
    counts={m:Counter() for m in methods}
    normal={m:defaultdict(list) for m in methods}
    wrong={m:Counter() for m in methods}
    started=False
    for i,sec in enumerate(t):
        sl=slice(ptr[i],ptr[i+1])
        box,col,pose=b[sl],c[sl],p[sl]
        init=None
        if not started:
            init=seed(box,pose,mix,side)
            if init is None:continue
            started=True
        def valid(j):return pose_ok(pose[j])
        def extra_at(name):return query(q,name,i)
        for m,tr in players.items():
            events=tr.observe(float(sec),box,col,pose,valid,extra_at,init)
            bad=bool(mix and tr.box is not None and (hidden[i] or (center(tr.box)[0]>=360)!=side))
            if init is None:
                counts[m]['hidden' if hidden[i] else 'visible']+=1
                if tr.box is not None:
                    counts[m]['hidden_selected' if hidden[i] else 'other' if bad else 'correct']+=1
            for e in events:
                for k,v in e.get('results',{}).items():
                    if bad:wrong[m][k]+=int(v['hit'])
                    else:normal[m][k].append(e)
    assert started
    output={}
    for m,tr in players.items():
        scores={}
        for k in TASKS:
            d=match(normal[m][k],labels,k)
            d['extra']+=wrong[m][k]
            counts[m]['wrong_alerts_'+k]+=wrong[m][k]
            scores[k]=d
        output[m]=(counts[m],tr.stats,scores)
    return output
def score(a,methods=METHODS,factory=StationSession,files=()):
    report={}
    by=defaultdict(list)
    with open(a.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):by[r['clip_id']].append(r)
    frozen=json.loads((ROOT/'lock/guard_scores.json').read_text(encoding='utf8'))
    for kind in ('mix','single'):
        report[kind]={}
        for split in ('val','test'):
            rows=[replay(cache_file(a.cache,kind,k),cache_file(a.extra,kind,k),by[k],kind=='mix',methods,factory)
                  for k,_,_ in cases(a.calib,split,kind)]
            block=report[kind][split]={}
            for m in methods:
                counts=Counter()
                stats=Counter()
                for r in rows:
                    counts.update(r[m][0])
                    stats.update(r[m][1])
                rec=block[m]=dict(counts=dict(counts),stats=dict(stats))
                for k in TASKS:
                    rec[k]=summary([r[m][2][k] for r in rows])
                    if m=='base':
                        ref=frozen[kind][split]['verified']
                        assert rec[k]==ref[k],(kind,split,k,rec[k],ref[k])
                        if kind=='mix':assert counts==Counter(ref['counts'])
                print(kind,split,m,'correct/other/hidden',*[counts[v] for v in ('correct','other','hidden_selected')],
                      'added',stats['weak']+stats['crop'],'TP FP F1',[(rec[k]['tp'],rec[k]['false_alerts'],round(rec[k]['strict_f1'],4)) for k in TASKS],flush=True)
    report['sha256']={k:fingerprint(HERE/k) for k in ('protocol.md','evaluate.py','detector.py','recover_cache.py','session.py',*files)}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
def arguments():
    p=argparse.ArgumentParser()
    for k in ('calib','cache','extra','output'):p.add_argument(k,type=Path)
    return p.parse_args()
if __name__=='__main__':score(arguments())
