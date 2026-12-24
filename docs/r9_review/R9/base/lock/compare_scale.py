"""Test fixed versus body-scaled station on exactly the same cached detections."""
from pathlib import Path
import json,sys,csv,argparse,hashlib
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evidence import cases,cache_file
from squat_mix import Trial,center,pose_ok,summary,TASKS,np
from stance import Stance,ScaleOnly
from station import Station,SameBottom
OPTIONS=dict(station=Station,aligned=SameBottom,scaled=ScaleOnly,stance=Stance)

def replay(path,labels,paired):
    with np.load(path,allow_pickle=False) as z:
        t,ptr,hidden,box,colors,poses=(z[k] for k in ['t','ptr','hidden','box','c','pose'])
        side=bool(z['side'].item())
        duration=float(z['duration'])
    trials={key:Trial('station',labels[0]['view']) for key in OPTIONS}
    for key,cls in OPTIONS.items():trials[key].tr=cls()
    begin=False
    states={k:Counter() for k in trials}
    for i,sec in enumerate(t):
        cut=slice(ptr[i],ptr[i+1])
        b,c,p=box[cut],colors[cut],poses[cut]
        def valid(j):return pose_ok(p[j])
        seed=None
        if not begin:
            opts=[j for j in range(len(b)) if (not paired or (center(b[j])[0]>=360)==side) and valid(j)]
            if not opts:continue
            seed=max(opts,key=lambda j:b[j,3]-b[j,1])
            begin=True
        for k,tr in trials.items():
            # Trial uses x>=360 only to label wrong selections on the mixed-scene benchmark.
            # For single-person recordings the only annotated subject is the full-frame target.
            if paired:
                tr.step(float(sec),b,c,valid,p,seed,side,bool(hidden[i]))
            else:
                if seed is not None:
                    j=seed
                    tr.tr.start(sec,b,c,j,p[j])
                else:j=tr.tr.step(sec,b,c,valid,p)
                if seed is None:
                    tr.stats['observed']+=1
                    tr.stats['selected']+=int(j>=0)
                tr.add(tr.fb.update(float(sec),p[j] if j>=0 else None,tr.tr.generation,
                                    tr.tr.state not in ('missing','locked')))
            states[k][tr.tr.state]+=1
    labels=[r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s'])<=duration+.006]
    return {k:tr.finish(labels) for k,tr in trials.items()},states,begin

def evaluate(args):
    by=defaultdict(list)
    with open(args.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):by[r['clip_id']].append(r)
    out={}
    for kind in ('mix','single'):
        out[kind]={}
        for split in ('val','test'):
            inputs=[(cache_file(args.cache,kind,k),by[k]) for k,_,_ in cases(args.calib,split,kind)]
            results=[replay(p,labels,kind=='mix') for p,labels in inputs]
            block=dict(scenes=len(results),initialized=sum(started for _,_,started in results))
            for m in OPTIONS:
                counts=Counter()
                states=Counter()
                for rows,st,_ in results:
                    counts.update(rows[m][0])
                    states.update(st[m])
                data=dict(counts=dict(counts),states=dict(states),expired_clips=sum(int(st[m]['expired']>0) for _,st,_ in results))
                for task in TASKS:data[task]=summary([r[m][1][task] for r,_,_ in results])
                if m=='station' and kind=='mix':
                    ref=json.loads((HERE/f'mix_{split}.json').read_text(encoding='utf8'))[m]
                    for task in TASKS:
                        for name in ('tp','fp','extra','fn','matched','n'):
                            assert data[task][name]==ref[task][name],(split,name,data[task][name],ref[task][name])
                    assert data['counts']==ref['counts']
                block[m]=data
                print(kind,split,m,'expired',data['expired_clips'],data['counts'],
                      [(k,round(data[k]['strict_f1'],4),data[k]['tp'],data[k]['false_alerts']) for k in TASKS],flush=True)
            out[kind][split]=block
    out['sha256']={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['evidence.py','station.py','stance.py','compare_scale.py','squat_mix.py']}
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','cache','output'):ap.add_argument(k,type=Path)
    evaluate(ap.parse_args())
