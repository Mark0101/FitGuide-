"""Fit view guidance on real single-camera label views, grouped by person."""
import sys,csv,json,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from view_routing import VIEWS,NAMES,frame_features,classify,np
from build import split
from train import fit,probability,save,write_csv

def get_rows(data):
    rows=[]
    for path in sorted([*(data/'safe12').glob('*.npz'),*(data/'frontal/events').glob('*.npz')]):
        view=path.stem.split('_')[-1];assert view in VIEWS
        with np.load(path,allow_pickle=False) as z:
            time=z['t'];pose=z['pose'];ok=z['strong'] if 'strong' in z else z['ok'];token=z['ids'] if 'ids' in z else z['token'];bins=collections.defaultdict(list)
            for t,p,good,tok in zip(time,pose,ok,token):
                if not good:continue
                x=frame_features(p)
                if x is not None:bins[int(t),int(tok)].append((t,x))
            for (second,_),b in bins.items():
                if len(b)<4 or b[-1][0]-b[0][0]<.30:continue
                rows.append(dict(clip=path.stem,person=path.stem[:11],split=split(path.stem),view=view,second=second,features=np.median([x for _,x in b],axis=0).tolist()))
    return rows

def main(data,out):
    rows=get_rows(data);train=[r for r in rows if r['split']=='train'];X=np.array([r['features'] for r in train]);g=np.array([r['person'] for r in train]);y=np.array([r['view'] for r in train]);m={v:fit(X,(y==v).astype(int),g) for v in VIEWS}
    # One fixed rejection rule; no validation labels used for selection.
    w=dict(features=list(NAMES),views=list(VIEWS),models=m,min_score=.45,min_margin=.10,train_samples=len(train),train_people=sorted(set(g)),nominal_view_only=True)
    save(out/'phone_view_weights.json',w);pred=[];report=[]
    for group in ('val','test'):
        for view in VIEWS:
            subset=[r for r in rows if r['split']==group and r['view']==view];counts=collections.Counter()
            for r in subset:
                assert r['person'] not in w['train_people'];res=classify(r['features'],w);counts[res['view']]+=1;pred.append(dict(clip=r['clip'],person=r['person'],split=group,second=r['second'],actual=view,predicted=res['view']))
            stat=dict(split=group,actual=view,n=len(subset),**{v:counts[v] for v in (*VIEWS,'unknown')});report.append(stat);print(stat,flush=True)
    write_csv(out/'phone_view_metrics.csv',report);write_csv(out/'phone_view_predictions.csv',pred)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
