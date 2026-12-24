"""Offline feature audit using annotated time intervals. No model fitting or threshold selection."""
import csv,json,sys,argparse
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
from squat_live import frame

def trajectory(t,angles,ident,r):
    left=float(r['descent_start_s'])
    right=float(r['ascent_end_s'])
    bottom=.5*(float(r['bottom_start_s'])+float(r['bottom_end_s']))
    ids=np.flatnonzero((t>=left-.006)&(t<=right+.006))
    if len(ids)<4 or len(set(ident[ids]))!=1:return
    x=np.array([[t[i],180.-angles[i][3],angles[i][1]] for i in ids if angles[i] is not None])
    if len(x)<4:return
    out={}
    for angle in [40.,55.,70.]:
        down=[];up=[]
        for a,b in zip(x,x[1:]):
            if b[0]-a[0]>.16 or abs(b[1]-a[1])<1e-6:continue
            h=(angle-a[1])/(b[1]-a[1])
            if not 0<=h<=1:continue
            ts,_,tilt=a+h*(b-a)
            if b[1]>a[1] and ts<=bottom:down.append(tilt)
            if b[1]<a[1] and ts>=bottom:up.append(tilt)
        if down and up:out[angle]=np.array([down[-1],up[0]])
    if len(out)>=2:return out,float(x[:,2].max())

def auc(rows,metric):
    pos=[r[metric] for r in rows if r['y']]
    neg=[r[metric] for r in rows if not r['y']]
    if not pos or not neg:return None
    delta=np.subtract.outer(pos,neg)
    return float((delta>0).mean()+.5*(delta==0).mean())
def stats(items):
    v=[x for x in items if x['ok']]
    persons=set(r['subject'] for r in v)
    out=dict(n=len(items),positive=sum(r['y'] for r in items),covered=len(v),covered_positive=sum(r['y'] for r in v),
             covered_people=len(persons),covered_positive_people=len(set(r['subject'] for r in v if r['y'])))
    for key in ['max_tilt','same_flexion_tilt','ascent_minus_descent','absolute_phase_gap','personal_residual']:
        if key=='personal_residual' and (not v or key not in v[0]):continue
        by_person=[auc([r for r in v if r['subject']==p],key) for p in sorted(persons)]
        a=[b for b in by_person if b is not None]
        out[key]=dict(auc=auc(v,key),people_with_both_classes=len(a),within_person_auc=float(np.mean(a)) if a else None)
    return out

def main(args):
    labels=defaultdict(list)
    with open(args.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['descent_start_s'] and r['unclear']=='0' and all(r[k] in ('0','1') for k in ('shallow_depth','forward_lean')):
                labels[r['clip_id']].append(r)
    weights=json.loads((ROOT/'quality_weights.json').read_text())
    result={'history_features':33,'nonzero_history_weights':int(np.count_nonzero(weights['coef'][33:66]))}
    assert len(weights['coef'])==67
    for split in ('train','val','test'):
        keys=json.loads((args.calib/'public_labels'/'splits'/f'{split}_keys.json').read_text())
        ref=defaultdict(list)
        tests=[]
        for key in keys:
            if not labels[key]:continue
            with np.load(args.cache/(key+'.npz'),allow_pickle=False) as z:
                t,poses,ids=z['t'],z['pose'],z['ids']
            angles=[frame(p) for p in poses]
            for r in labels[key]:
                owner=(r['subject_id'],r['view'])
                traj=trajectory(t,angles,ids,r)
                if r['quality']=='good':
                    if traj is not None:
                        for a,pair in traj[0].items():ref[owner,a].append(pair)
                elif r['quality']=='bad':tests.append((owner,traj,int(r['forward_lean'])))
        rows=[]
        unpaired=[]
        for owner,traj,y in tests:
            r=dict(subject=owner[0],view=owner[1],y=y,ok=False)
            rows.append(r)
            plain=r.copy()
            unpaired.append(plain)
            if traj is None:continue
            full=np.stack(list(traj[0].values()))
            plain.update(ok=True,max_tilt=traj[1],same_flexion_tilt=float(full.mean()),
                         ascent_minus_descent=float((full[:,1]-full[:,0]).mean()),
                         absolute_phase_gap=float(np.abs(full[:,1]-full[:,0]).mean()))
            angles=[a for a in traj[0] if len(ref[owner,a])>=3]
            if len(angles)<2:continue
            x=np.stack([traj[0][a] for a in angles])
            delta=np.stack([traj[0][a]-np.median(ref[owner,a],axis=0) for a in angles])
            r.update(ok=True,max_tilt=traj[1],same_flexion_tilt=float(x.mean()),
                     ascent_minus_descent=float((x[:,1]-x[:,0]).mean()),
                     absolute_phase_gap=float(np.abs(x[:,1]-x[:,0]).mean()),personal_residual=float(delta.mean()))
        result[split]=dict(without_reference=stats(unpaired),all=stats(rows),side=stats([r for r in rows if r['view']=='side']),
                            diagonal=stats([r for r in rows if r['view']=='diagonal']))
        print(split,result[split]['all'])
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('calib','cache','out'):ap.add_argument(k,type=Path)
    main(ap.parse_args())
