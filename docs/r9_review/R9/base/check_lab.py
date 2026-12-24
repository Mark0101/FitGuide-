"""Local smoke test for the R4 research kit. No videos, camera or network needed."""
from pathlib import Path
import sys,json,hashlib,tempfile,csv
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from dual_live import Pair,Dual,load,np
from gap_policy import ConfirmGap
from review_queue import write_queue

def read(path):
    return json.loads((ROOT/path).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def event(t,p):
    return dict(bottom_s=t-.2,emitted_s=t,results={'shallow_depth':dict(confidence='中',score=p,threshold=.5,hit=p>=.5)})

def check():
    manifest=ROOT/'SHA256SUMS.txt'
    assert manifest.is_file()
    for item in manifest.read_text(encoding='utf8').splitlines():
        digest,path=item.split('  ',1)
        assert sha(path)==digest,path
    for f,k in [('stability.json','frozen_files'),('paired.json','sha256')]:
        for p,digest in read(f)[k].items():assert sha(p)==digest,p
    for file in ['paired.json','independent.json','stability.json']:
        data=read(file)
        for split,n in [('val',192),('test',241)]:
            for k in ['shallow_depth','forward_lean']:
                sets=data[split][k]
                if file=='stability.json':
                    rows=[z[mode] for z in sets.values() for mode in ['r3','confirm']]
                else:rows=list(sets.values())
                for r in rows:
                    assert r['n']==n and r['tp']+r['fn']==r['positives']
                    assert r['fp']+r['extra']==r['false_alerts']
                    assert abs(2*r['tp']/(r['tp']+r['positives']+r['false_alerts'])-r['strict_f1'])<1e-9
    assert np.count_nonzero(read('quality_weights.json')['coef'][33:66])==0
    a=Pair()
    assert not a.step(1.,0,[event(1.,.2)])
    v=a.step(1.1,1,[event(1.1,.7)])[0]
    assert v['support']=='split' and not v['results']['shallow_depth']['hit']
    assert v['results']['shallow_depth']['confidence']=='低'
    b=Pair('any')
    b.step(1.,0,[event(1.,.2)])
    assert b.step(1.1,1,[event(1.1,.7)])[0]['results']['shallow_depth']['hit']
    a.step(2.,0,[event(2.,.8)])
    w=a.step(2.5,1,[])[0]
    assert w['support']=='single' and not a.flush(2.6)
    blank=np.zeros((17,3))
    model=Dual('side')
    model.step(0,blank,1)
    model.rules['mean'].step(.1,0,[event(.1,.7)])
    assert not model.step(.15,blank,2)['mean']
    assert not model.finish()['mean']
    net=load(ROOT/'models')
    assert not len(net.detect_persons(np.zeros((400,300,3),np.uint8)))
    q=ConfirmGap()
    p=blank.copy()
    for j in (0,1):
        p[[5+j,11+j,13+j,15+j],:2]=[[60,30],[60,110],[60,180],[60,240]]
    p[:,2]=.9
    assert not q.skip(0.,p,1) and q.skip(.133,blank,1) and not q.skip(.266,blank,1)
    assert not q.skip(.4,blank,2)
    with tempfile.TemporaryDirectory() as d:
        f=Path(d)/'test.csv'
        assert write_queue(f,[v,w],4)==2
        with f.open(encoding='utf-8-sig') as stream:
            assert all(not r['shallow_depth'] and not r['forward_lean'] for r in csv.DictReader(stream))
    print('PASS hashes, metrics, fusion, uncertainty, identity reset, dropout, detector and review CSV')
if __name__=='__main__':check()
