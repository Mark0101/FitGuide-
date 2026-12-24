"""Only run local pose estimates on short losses. Detection and direct poses are reused."""
from pathlib import Path
import json,csv,argparse,hashlib,sys
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evidence import cases,cache_file
from local_bridge import LocalBridge
from verified import VerifiedStation
from squat_mix import Trial,cv2,np,center,pose_ok,local,load,ROOT,open_video,summary,TASKS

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
    finally:
        for cap in caps:cap.release()
    labels=[r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s'])<=duration+.006]
    return tr.finish(labels)[1],stats

def run(a):
    cv2.setNumThreads(1)
    by=defaultdict(list)
    with open(a.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):by[r['clip_id']].append(r)
    frozen=json.loads((HERE/'guard_scores.json').read_text(encoding='utf8'))
    report={}
    with ThreadPoolExecutor(a.workers) as pool:
        for kind in ('mix','single'):
            report[kind]={}
            for split in ('val','test'):
                items=[(a.calib,a.cache,kind,x,by[x[0]]) for x in cases(a.calib,split,kind)]
                rows=list(pool.map(one,items))
                block=dict(counts=dict(sum((s for d,s in rows),Counter())))
                for k in TASKS:
                    block[k]=summary([d[k] for d,s in rows])
                    assert block[k]['n']==frozen[kind][split]['verified'][k]['n']
                report[kind][split]=block
                print(kind,split,block['counts'],[(k,block[k]['tp'],block[k]['false_alerts'],round(block[k]['strict_f1'],4)) for k in TASKS],flush=True)
    report['sha256']={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['eval_bridge.py','local_bridge.py','verified.py','runtime.py']}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','cache','output'):ap.add_argument(k,type=Path)
    ap.add_argument('--workers',type=int,default=4)
    run(ap.parse_args())
