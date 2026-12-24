"""Replay R7 safe or explicit single-person carry at 12Hz, recording only the primary track (no stored appearance)."""
from pathlib import Path
import sys,time,csv,json,hashlib,zlib,threading,argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE/'adaptive'))
from internal import first
from engine import Adaptive,detect,np
from detector import load,cv2
from bridge import GapAssist
local=threading.local()

def replay(path,record,cache,profile):
    data=path.read_bytes()
    if len(data)!=record['size'] or zlib.crc32(data)!=record['crc32']:raise ValueError('CRC '+path.name)
    sha=hashlib.sha256(data).hexdigest(); del data
    dst=cache/(path.stem+'.npz')
    if dst.is_file():
        with np.load(dst,allow_pickle=False) as z:
            if str(z['sha'])==sha: return len(z['t']),int(z['ok'].sum()),'cached'
    if not hasattr(local,'net'):local.net=load(HERE/'base/models')
    net=local.net;view=path.stem.split('_')[-1];solo=profile=='carry12'
    tr=GapAssist(net,view) if profile=='bridge12' else Adaptive(net,view,fast=12,solo=solo,carry=solo)
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    fps=cap.get(5);n=int(cap.get(7));assert cap.isOpened() and abs(fps-15)<.01
    due=0.;started=False;rows=[];events=[];point=None
    try:
        for i in range(n):
            if not cap.grab(): raise IOError(path.name)
            t=i/fps
            if t+1.e-6<due:continue
            valid,im=cap.retrieve();assert valid
            start=time.perf_counter(); det=detect(net,im)
            click=first(net,im,det) if not started else None
            if not started:
                if click is None:due=t+1/7.5;continue
                point=click.tolist();started=True;due=t
            ev=tr.step(t,im,click,det=det); events.extend(ev)
            state=tr.state; primary=tr.primary; ok=state=='locked' and primary.source=='direct'
            rows.append((t,ok,ok and tr.last_clear==t and not (click is not None and tr.weak_seeds),primary.selector.generation,primary.last_pose.copy() if ok else np.zeros((17,3),'f'),state,1000*(time.perf_counter()-start)))
            if state=='expired':break
            due+=tr.period()
        events.extend(tr.finish())
    finally:cap.release()
    ts,ok,strong,ids,poses,states,ms=zip(*rows) if rows else ([],)*7
    np.savez_compressed(dst,crop_hits=getattr(tr,'crop_hits',0),crop_attempts=getattr(tr,'crop_attempts',0),t=ts,ok=np.array(ok,bool),strong=np.array(strong,bool),ids=ids,pose=np.asarray(poses).reshape(-1,17,3),state=states,ms=ms,n=n,fps=fps,sha=sha,click=json.dumps(point),events=json.dumps(events,ensure_ascii=False,allow_nan=False))
    return len(rows),sum(ok),len(events)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('videos',nargs='+',type=Path);parser.add_argument('--workers',type=int,default=6);parser.add_argument('--profiles',nargs='+',choices=['safe12','carry12','bridge12'],default=['safe12','carry12']);parser.add_argument('--follow',type=int,default=0);a=parser.parse_args()
    cv2.setNumThreads(1);st=time.perf_counter()
    cat=json.loads((a.data/'catalog.json').read_bytes());errors=[];queued=set()
    for profile in a.profiles:(a.data/profile).mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.workers) as pool:
        while True:
            found={p.stem:p for root in a.videos for p in root.glob('*.mp4') if p.stem in cat}
            todo=[(k,p,profile) for profile in a.profiles for k,p in sorted(found.items()) if (k,profile) not in queued]
            pending={pool.submit(replay,p,cat[k],a.data/profile,profile):(k,profile) for k,p,profile in todo}
            for f in as_completed(pending):
                queued.add(pending[f])
                try:
                    res=f.result()
                    if res[2]!='cached':print(len(queued),pending[f],res,round(time.perf_counter()-st,1),flush=True)
                except Exception as err:
                    import traceback;traceback.print_exc();errors.append((pending[f],repr(err)))
            if len(found)==len(cat) or time.perf_counter()-st>=a.follow:break
            time.sleep(2)
    if errors:raise RuntimeError(errors)
    print('Processed',len(found),'of',len(cat),'videos',a.profiles)
if __name__=='__main__':main()
