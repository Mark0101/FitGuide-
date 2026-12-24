"""Single-observation same-station swaps. Geometry translated, no detector rerun or retuning."""
from pathlib import Path
from collections import Counter, defaultdict
import sys, argparse, json, hashlib, copy
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'focus'))
from evaluate import query, read, cases, cache_file, np, signature
from group import Grouped
from swap import episode, feet, pose_ok

EMPTY = (np.empty((0,4)),np.empty((0,256)),np.empty((0,17,3)))

def history(a,view):
    ptr,box,c,p = (a[k] for k in ('ptr','box','c','pose'))
    rows = [(box[i:j],c[i:j],p[i:j]) for i,j in zip(ptr,ptr[1:])]
    seq = episode(rows)
    if seq is None:
        return None
    tr = Grouped(view,'group')
    for i,(b,col,poses) in enumerate(seq[:8]):
        tr.observe(i/7.5,b,col,poses,lambda j:pose_ok(poses[j]),lambda key:None,0 if i==0 else None)
    if tr.source!='direct':
        return None
    return tr

def probes(q, stats):
    for i in np.flatnonzero(q['weak_state']!=-2):
        raw=query(q,'weak',i)
        method='weak'
        if raw is False:
            method='group'
            raw=query(q,'group',i)
            if raw is False:
                stats['unresolved_conflict']+=1
                continue
        if raw is None:
            stats['empty']+=1
            continue
        stats[method+'_raw']+=1
        if feet(raw[2]) is None:
            stats[method+'_no_ankle']+=1
            continue
        stats[method+'_usable']+=1
        yield method,raw

def attack(origin,method,raw):
    tr = copy.deepcopy(origin)
    b,c,p,s = raw
    delta = feet(tr.last_pose)-feet(p)
    shifted = p.copy()
    shifted[:,:2] += delta
    def get(k):
        if k=='weak' and method=='group':
            return False
        assert k==method
        return b+np.tile(delta,2),c,shifted,s
    emitted=tr.observe(8/7.5,*EMPTY,lambda j:False,get)
    assert tr.source in (None,'weak')
    assert tr.stats['weak_queries']==origin.stats['weak_queries']+1
    return int(tr.box is not None),sum(int(v['hit']) for e in emitted for v in e.get('results',{}).values())

def evaluate(a,split):
    stats=Counter()
    starts={}
    candidates={}
    views={}
    for key,_,_ in cases(a.calib,split,'single'):
        path=cache_file(a.cache,'single',key)
        q=read(cache_file(a.extra,'single',key))
        assert q['signature'].item()==signature(path)
        views[key]=key.split('_')[-1]
        tr=history(read(path),views[key])
        if tr is not None:
            starts[key]=tr
        candidates[key]=list(probes(q,stats))
    table={}
    for control in (False,True):
        bucket={}
        for method in ('weak','group'):
            ct=Counter(trials=0,accepted=0,pairs=0,pairs_with_accept=0,flag_count_at_insertion=0)
            donors=set()
            for key,tr in starts.items():
                for src,rows in candidates.items():
                    same_person=key.split('_squat_')[0]==src.split('_squat_')[0]
                    if (control and key!=src) or (not control and (same_person or views[key]!=views[src])):
                        continue
                    trials=accepted=alerts=0
                    for name,cand in rows:
                        if name!=method:continue
                        ok,flag=attack(tr,method,cand)
                        trials+=1
                        accepted+=ok
                        alerts+=flag
                    if not trials:continue
                    donors.add(src)
                    ct.update(trials=trials,accepted=accepted,pairs=1,pairs_with_accept=int(accepted>0),
                              flag_count_at_insertion=alerts)
            assert 0<=ct['accepted']<=ct['trials']
            assert 0<=ct['pairs_with_accept']<=min(ct['pairs'],ct['accepted'])
            bucket[method]=dict(ct,donor_clips=len(donors),
                                accepted_rate=ct['accepted']/ct['trials'] if ct['trials'] else None)
        table['same_clip' if control else 'other_person']=bucket
    return dict(clips=len(candidates),histories=len(starts),raw=dict(stats),**table)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','cache','extra','output'):
        ap.add_argument(k,type=Path)
    args=ap.parse_args()
    report={s:evaluate(args,s) for s in ('val','test')}
    files=[Path(__file__),ROOT/'lock/swap.py',*(ROOT/('focus/'+k+'.py') for k in ('session','evaluate','group','group_cache'))]
    report['sha256']={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2),encoding='utf8')
    print(json.dumps(report))
