"""Localize the causes of missed frames after an automatic initialization."""
import sys,json,argparse
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate import np,annotate,Lock

def run(cache,sequence):
    gt=np.loadtxt(sequence/'gt/gt.txt',delimiter=',',ndmin=2)
    gt=gt[gt[:,6]==1]
    with np.load(cache/(sequence.name+'.npz'),allow_pickle=False) as z:
        t,frames,ptr,boxes,col,ok=[z[k] for k in ('t','frames','ptr','boxes','colors','ok')]
    samples=[]
    for i,fid in enumerate(frames):
        sl=slice(ptr[i],ptr[i+1])
        b=boxes[sl]
        active,person,crowd=annotate(b,gt[gt[:,0]==fid],.50)
        samples.append((b,col[sl],ok[sl],active,person,crowd))
    report=Counter()
    for pid in set.union(*(s[3] for s in samples)):
        good=[i for i,s in enumerate(samples) if ((s[4]==pid)&s[2]).any()]
        if not good:continue
        a=good[0]
        tr=Lock()
        tr.start(t[a],*samples[a][:2],int(np.flatnonzero(samples[a][4]==pid)[0]))
        run=[]
        for i in range(a+1,len(t)):
            b,c,v,active,person,crowd=samples[i]
            j=tr.step(t[i],b,c,lambda k:bool(v[k]))
            if pid not in active:continue
            possible=bool(((person==pid)&v).any())
            mode=('present_' if possible else 'missing_')
            if j<0:
                report[mode+tr.state]+=1
                run.append(mode+tr.state)
            else:
                report[mode+('correct' if person[j]==pid else 'different' if person[j]>0 else 'unmatched')]+=1
                run=[]
        if run:report['final_streak_began_'+run[0]]+=1
    return dict(report)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cache',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('sequences',nargs='+',type=Path)
    a=ap.parse_args()
    results={d.name:run(a.cache,d) for d in a.sequences}
    a.output.write_text(json.dumps(results,indent=2),encoding='utf8')
    print(results)
