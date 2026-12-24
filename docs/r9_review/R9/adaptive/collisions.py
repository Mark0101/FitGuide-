"""How often does the overlap-only duplicate heuristic suppress a separately matched pedestrian?"""
import sys,argparse,json
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from engine import same_box,np,ROOT
sys.path.insert(0,str(ROOT/'lock'))
from evaluate import annotate,ADDED,HELD
from target import overlap

def compare(truth,cache):
    gt=np.loadtxt(truth/'gt/gt.txt',delimiter=',',ndmin=2)
    gt=gt[gt[:,6]==1]
    counts=Counter()
    with np.load(cache,allow_pickle=False) as z:
        t,ptr,boxes=[z[k] for k in ('frames','ptr','boxes')]
    for i,fid in enumerate(t):
        b=boxes[ptr[i]:ptr[i+1]]
        rows=gt[gt[:,0]==fid]
        _,before,_=annotate(b,rows,.50)
        kept=[]
        lost=0
        for k,box in enumerate(b):
            j=next((j for j in kept if same_box(box,b[j])),None)
            if j is None:
                kept.append(k)
                continue
            if min(before[k],before[j])>=0 and before[k]!=before[j]:lost+=1
        _,after,_=annotate(b[kept],rows,.50)
        first=set(before)-{-1}
        second=set(after)-{-1}
        counts.update(frames=1,boxes=len(b),removed=len(b)-len(kept),different_matches=lost,
                      frames_with_collision=int(lost>0),matched_before=len(first),matched_after=len(second),
                      lost=len(first-second),gained=len(second-first))
    return counts
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('train','cache','output'):ap.add_argument(name,type=Path)
    a=ap.parse_args()
    results={n:compare(a.train/n,a.cache/(n+'.npz')) for n in ADDED+HELD}
    results['all']=sum(results.values(),Counter())
    print(results['all'])
    a.output.write_text(json.dumps(results,indent=2),encoding='utf8')
