"""Local benchmark cache. Labels are not read by the detector. No training."""
import argparse,sys,time,configparser,threading,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from observe import observe,load,pose_ok,cv2,np,ROOT
local=threading.local()
def sample(path):
    if not hasattr(local,'net'):local.net=load(ROOT/'models')
    img=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    boxes,colors=observe(local.net,img)
    ok=np.array([pose_ok(local.net.estimate(img,[b])[0][0]) for b in boxes],bool)
    return boxes,colors,ok
def extract(directory,pool,args):
    config=configparser.ConfigParser()
    config.read(directory/'seqinfo.ini')
    seq=config['Sequence']
    files=sorted((directory/seq['imDir']).glob('*'+seq['imExt']))
    rate=seq.getfloat('frameRate')
    assert len(files)==seq.getint('seqLength') and rate>=7.5
    idx=np.ceil(np.arange(len(files))*rate/7.5-1e-6).astype(int)
    idx=idx[idx<len(files)]
    assert (np.diff(idx)>0).all()
    digest=hashlib.sha256()
    for p in [Path(__file__),HERE/'observe.py',ROOT/'rtmpose.py',ROOT/'extract_rtm.py',*sorted((ROOT/'models').glob('*.onnx')),directory/'seqinfo.ini',*[files[i] for i in idx]]:
        digest.update(p.read_bytes())
    out=args.out/(directory.name+'.npz')
    if out.exists():
        with np.load(out,allow_pickle=False) as z:assert z['stamp'].item()==digest.hexdigest()
        return
    rows=list(pool.map(sample,[files[i] for i in idx]))
    ptr=np.cumsum([0]+[len(b) for b,c,o in rows])
    b,c,o=[np.concatenate(a,axis=0) for a in zip(*rows)]
    tmp=out.with_suffix('.part.npz')
    np.savez_compressed(tmp,stamp=digest.hexdigest(),boxes=b,colors=c,ok=o,ptr=ptr,t=idx/rate,frames=idx+1,
                        dims=[seq.getint('imWidth'),seq.getint('imHeight')])
    tmp.replace(out)
    print(directory.name,len(idx),'samples',len(b),'boxes',int(o.sum()),'usable',round(time.perf_counter()-start,1),'sec',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('sequences',type=Path,nargs='+')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    cv2.setNumThreads(1)
    start=time.perf_counter()
    args.out.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for seq in args.sequences:extract(seq,pool,args)
