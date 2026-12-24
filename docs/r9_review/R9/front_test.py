"""End-to-end negative-control replay, using only user-coded frontal labels for false alert counts."""
import sys,collections,json,csv,zlib,threading,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root))
from shadow_live import weights,FrontShadow,load,np
from internal import first
from detector import detect,cv2
from build import split,align
from train import save,write_csv
local=threading.local()

def replay(arg):
    path,ref,model,d=arg;b=path.read_bytes();assert len(b)==ref['size'] and zlib.crc32(b)==ref['crc32'];sha=hashlib.sha256(b).hexdigest();del b
    fp=d/(path.stem+'.json');sig=hashlib.sha256((root/'front.py').read_bytes()+(root/'transfer_features.py').read_bytes()+json.dumps(model).encode()+sha.encode()).hexdigest()
    if fp.with_suffix('.npz').exists() and fp.exists() and (old:=json.loads(fp.read_bytes()))['sig']==sig:return old
    trace=d/(path.stem+'.npz')
    if trace.exists():
        from front import FrontTurn
        gate=FrontTurn(model);events=[]
        with np.load(trace,allow_pickle=False) as z:
            assert str(z['sha'])==sha
            for t,pose,token,ok in zip(z['t'],z['pose'],z['token'],z['ok'],strict=True):
                events.extend(gate.push(t,pose if ok else None,token))
            entry=dict(sig=sig,sha256=sha,clip=path.stem,events=events,sampled=len(z['ok']),locked=int(z['ok'].sum()))
            save(fp,entry);return entry
    seq=[]
    if not hasattr(local,'net'):local.net=load(root/'base/models')
    net=local.net;tr=FrontShadow(net,model);v=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);fps=v.get(5);assert v.isOpened() and abs(fps-15)<.01
    due=0;started=False;rows=[];n=0;locked=0
    try:
        for i in range(int(v.get(7))):
            assert v.grab();t=i/fps
            if t+1e-6<due:continue
            ok,im=v.retrieve();assert ok;det=detect(net,im);point=first(net,im,det) if not started else None
            if not started:
                if point is None:due=t+1/7.5;continue
                started=True;due=t
            rows+=tr.step(t,im,point,det=det);n+=1;locked+=tr.state=='locked';due+=tr.period()
            good=tr.state=='locked' and tr.primary.source=='direct' and tr.last_clear==t
            seq.append((t,tr.primary.last_pose.copy() if good else np.zeros((17,3),'f'),tr.primary.selector.generation,good))
            if tr.state=='expired':break
    finally:v.release()
    if seq:
        ts,poses,tokens,ok=zip(*seq);np.savez_compressed(trace,t=ts,pose=poses,token=tokens,ok=ok,sha=sha)
    item=dict(sig=sig,sha256=sha,clip=path.stem,events=rows,sampled=n,locked=locked);save(fp,item);print(path.stem,n,locked,len(rows),flush=True);return item

def main(data,out,orig):
    cv2.setNumThreads(1);d=data/'frontal';cache=d/'events';cache.mkdir(exist_ok=True);cat=json.loads((d/'catalog.json').read_bytes());model=weights(out)['knee_valgus']
    video={p.stem:p for f in [orig,d/'extra'] for p in f.glob('*.mp4') if p.stem in cat};labels=collections.defaultdict(list)
    with (data/'labels.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['clip_id'] in cat:labels[r['clip_id']].append(r)
    with ThreadPoolExecutor(5) as pool:logs=list(pool.map(replay,[(p,cat[k],model,cache)for k,p in sorted(video.items())]))
    baseline=[]
    from front_baseline import FrontTurn as OldTurn
    for log in logs:
        tr=OldTurn(model);events=[]
        with np.load(cache/(log['clip']+'.npz'),allow_pickle=False) as z:
            for t,pose,token,ok in zip(z['t'],z['pose'],z['token'],z['ok'],strict=True):
                events+=tr.push(t,pose if ok else None,token)
        baseline.append(dict(log,events=events))
    for name,run in [('front_baseline',baseline),('front_negative',logs)]:report(run,labels,cat,video,out,name)

def report(logs,labels,cat,video,out,name):
    details=[];extra=0
    for log in logs:
        k=log['clip'];events=log['events'];rows=labels[k];matched,used=align(events,rows)
        extra+=sum(e['r8_research_only']['knee_valgus']['public_hit'] for i,e in enumerate(events) if i not in used)
        for i,r in enumerate(rows):
            if r['unclear']!='0' or r['tag_source']!='user' or r['knee_valgus'] not in ('0','1'):continue
            assert r['knee_valgus']=='0';e=events[matched[i]] if i in matched else {};res=e.get('r8_research_only',{}).get('knee_valgus',{})
            details.append(dict(clip=k,rep=r['rep_idx'],split=split(k),bottom=e.get('bottom_s'),score=res.get('public_score'),false_alert=res.get('public_hit',False)))
    stats=dict(clips=len(logs),missing_files=sorted(set(cat)-set(video)),n=len(details),matched=sum(r['score'] is not None for r in details),fp=sum(r['false_alert'] for r in details),unmatched_alerts=extra,positives=0,recall=None)
    print(name,stats);save(out/(name+'.json'),stats);write_csv(out/(name+'.csv'),details)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
