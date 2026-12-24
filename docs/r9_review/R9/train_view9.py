"""Fit one view head per nominal direction, compare frozen R8 and R9 in the same streams."""
from collections import Counter,defaultdict
import json,sys
from pathlib import Path
from view9 import feature,classify,Router,load_router,View9,KEYS,ROOT,VIEWS,np
from train import fit,save,write_csv
from build import split,BAD
from phone_delta import digest

def sequence(path):
    with np.load(path,allow_pickle=False) as z:
        return list(zip(z['t'],z['pose'],z['strong'],z['ids'],z['state'],strict=True))

def fit_camera(paths):
    rows=[]
    for p in paths:
        if split(p.stem)!='train' or p.stem==BAD:continue
        pool=defaultdict(list)
        for t,pose,ok,token,state in sequence(p):
            if ok and (f:=feature(pose)) is not None:pool[int(t),token].append((t,f))
        for bucket in pool.values():
            if len(bucket)<4 or bucket[-1][0]-bucket[0][0]<.30:continue
            rows.append((p.stem[:11],p.stem.split('_')[-1],np.median([v for _,v in bucket],0)))
    person,view,X=map(np.stack,zip(*rows))
    res={key:fit(X,(view==key).astype(int),person) for key in VIEWS}
    return dict(features=KEYS,models=res,min_score=.45,min_margin=.10,production_enabled=False,
                participants=sorted(set(person)),samples=dict(Counter(view)))

def compare(paths,w):
    old=load_router(ROOT/'results')
    clock=defaultdict(Counter);details=[]
    for p in paths:
        k=p.stem;g=split(k);v=k.split('_')[-1]
        if g=='train':continue
        assert k[:11] not in w['participants']
        legacy=Router(old);model=View9(w);place='unknown';stamp=None
        for t,pose,ok,token,state in sequence(p):
            x=pose if ok else None
            r=legacy.push(t,x,token)
            if r['view']!='unknown':stamp=t-float(r.get('age_s',0));place=r['view']
            if state in ('unselected','expired') or stamp is not None and t-stamp>5:place='unknown';stamp=None
            y=model.push(t,x,token,state)
            if not ok:continue
            for key,val in [('old',place),('new',y)]:clock[g,v,key][val]+=1
            details.append(dict(clip=k,s=round(float(t),6),old=place,new=y))
    table=[]
    for (g,v,m),c in sorted(clock.items()):
        a=dict(split=g,view=v,method=m,locked_samples=sum(c.values()),**{n:c[n] for n in (*VIEWS,'unknown')})
        print(a);table.append(a)
    return table,details

def main(base,front,out,cache):
    paths=sorted((base/'safe12').glob('*.npz'))+sorted((front/'safe12').glob('*.npz'))
    inv=json.loads((ROOT/'results/inventory.json').read_bytes())['safe12']
    cat=json.loads((ROOT/'sources/fitness7_frontal_catalog.json').read_bytes())
    assert len(paths)==108 and set(p.stem for p in paths)==set(inv)|set(cat)
    for p in paths:
        if p.stem in inv:
            with np.load(p,allow_pickle=False) as z:assert str(z['sha'])==inv[p.stem]['sha256']
    out.mkdir(exist_ok=True,parents=True)
    w=fit_camera(paths);save(out/'view_weights.json',w)
    print('locked',digest(out/'view_weights.json'),w['participants'],w['samples'])
    table,details=compare(paths,w)
    write_csv(out/'views.csv',table);write_csv(cache,details)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
