"""Single-target tracking study. Labels are used only to initialize and evaluate."""
import argparse,sys,json,hashlib
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from target import np,Lock,Baseline,overlap
FAMILIAR=['TUD-Campus','TUD-Stadtmitte','ETH-Sunnyday']
ADDED=['KITTI-17','ETH-Pedcross2']
HELD=['ETH-Bahnhof','ADL-Rundle-8']
METHODS=['r3','stop','motion','lock']

def annotate(boxes,rows,thr):
    # MOT15 uses one-based (x,y,w,h).
    who=rows[:,1].astype(int)
    lo=rows[:,2:4]-1
    gt=np.c_[lo,lo+rows[:,4:6]]
    actual=np.full(len(boxes),-1,int)
    assigned=set()
    edges=[]
    crowded=set()
    for i,(person,b) in enumerate(zip(who,gt)):
        scores=overlap(b,boxes)
        for j in np.flatnonzero(scores>=thr):edges.append((scores[j],int(j),person))
        if (overlap(b,gt)>0).sum()>1:crowded.add(person)
    for _,j,k in sorted(edges,reverse=True):
        if actual[j]<0 and k not in assigned:
            actual[j]=k
            assigned.add(k)
    return set(who),actual,crowded

def stats(c):
    def r(a,b):return a/b if b else None
    def local(prefix):
        n,s,hit,other,unknown=[c[prefix+k] for k in ['present','selected','correct','other','unmatched']]
        assert hit+other+unknown==s
        return dict(present=n,selected=s,correct=hit,other=other,unmatched=unknown,precision=r(hit,s),
                    recall=r(hit,n),f1=r(2*hit,s+n),coverage=r(s,n),wrong_person_per_present=r(other,n))
    return dict(all=local(''),overlap=local('crowd_'),exit_frames=c['exit'],exit_selected=c['after'],
                exit_rate=r(c['after'],c['exit']),seeds=c['seed'],identities=c['ids'],evaluable=c['evaluable'],
                init_with_further_match=c['further'],available_detections=c['available'],all_annotated=c['total'],
                sampled_frames=c['samples'],possible_in_scored_frames=c['possible'])
def evaluate(cache,folder,thr,methods=METHODS):
    gt=np.loadtxt(folder/'gt/gt.txt',delimiter=',',ndmin=2)
    gt=gt[gt[:,6]==1]
    samples=[]
    with np.load(cache,allow_pickle=False) as z:
        t,dims,frames,ptr,boxes,col,ok=[z[k] for k in ('t','dims','frames','ptr','boxes','colors','ok')]
    for i,fid in enumerate(frames):
        cut=slice(ptr[i],ptr[i+1])
        b=boxes[cut]
        people,actual,crowd=annotate(b,gt[gt[:,0]==fid],thr)
        samples.append((b,col[cut],ok[cut],people,actual,crowd))
    people=sorted(set.union(*(s[3] for s in samples)))
    common=Counter(ids=len(people),samples=len(t),total=sum(len(s[3]) for s in samples),
                   available=sum(int(((s[4]>=0)&s[2]).sum()) for s in samples))
    result={m:common.copy() for m in methods}
    for person in people:
        present=[i for i,s in enumerate(samples) if person in s[3]]
        hits=[i for i in present if np.any((samples[i][4]==person)&samples[i][2])]
        if not hits:continue
        start=hits[0]
        end=present[-1]
        slot=int(np.flatnonzero(samples[start][4]==person)[0])
        for m in methods:
            if m=='relock':
                from reacquire import Reacquire
                tr=Reacquire()
            else:
                tr=Baseline(dims,m=='r3') if m in ('r3','stop') else Lock(appearance=m=='lock')
            tr.start(t[start],*samples[start][:2],slot)
            c=result[m]
            c['seed']+=1
            c['evaluable']+=int(start<end)
            c['further']+=int(len(hits)>1)
            for i in range(start+1,len(t)):
                if t[i]-t[end]>1.000001:break
                b,cl,v,active,assigned,crowd=samples[i]
                j=tr.step(t[i],b,cl,lambda k:bool(v[k]))
                if i>end:
                    c['exit']+=1
                    c['after']+=int(j>=0)
                    continue
                if person not in active:continue
                c['possible']+=int(((assigned==person)&v).any())
                for p in (['','crowd_'] if person in crowd else ['']):
                    c[p+'present']+=1
                    if j<0:continue
                    c[p+'selected']+=1
                    c[p+('correct' if assigned[j]==person else 'other' if assigned[j]>=0 else 'unmatched')]+=1
    return result

def study(cache,dirs,group,out):
    expected={'prior':FAMILIAR,'new':ADDED,'held':HELD}[group]
    methods=METHODS+['relock']
    assert set(expected)=={d.name for d in dirs}
    hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['protocol.md','evaluate.py','target.py','observe.py','cache.py']}
    hashes['reacquire.py']=hashlib.sha256((HERE/'reacquire.py').read_bytes()).hexdigest()
    result=dict(group=group,sha256=hashes)
    for thr in [.5,.3]:
        res={d.name:evaluate(cache/(d.name+'.npz'),d,thr,methods) for d in dirs}
        total={m:sum((r[m] for r in res.values()),Counter()) for m in methods}
        res['total']=total
        result[str(thr)]={name:{k:stats(v) for k,v in r.items()} for name,r in res.items()}
        for m in methods:
            r=stats(total[m])
            a=r['all']
            print(thr,m,r['seeds'],r['identities'],a['present'],a['correct'],a['other'],a['unmatched'],
                  'p/r/f',*[round(a[k] or 0,4) for k in ('precision','recall','f1')],'out',r['exit_selected'],r['exit_frames'])
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    ap.add_argument('group',choices=['prior','new','held'])
    ap.add_argument('out',type=Path)
    ap.add_argument('sequences',nargs='+',type=Path)
    a=ap.parse_args()
    study(a.cache,a.sequences,a.group,a.out)
