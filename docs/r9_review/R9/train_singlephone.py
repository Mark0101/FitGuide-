"""Project dual-camera reconstructed skeletons to single-camera yaw angles.
All views from one subject stay in the same split. Offline reference intervals
and ideal orthographic projections cannot measure actual camera detection rates.
"""
import sys,json,csv,collections,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from singlephone import offline_clip,predict,FEATURES,TASKS,np
from prepare_public import project,part
from sheet_data import sheet
from train import fit,probability,save,write_csv
from transfer_features import LABELS

ANGLES=(0,15,30,45,60,75,90)
def supported(task,angle):
    return task=='shallow_depth' or task=='forward_lean' and angle<=60 or task=='knee_valgus' and angle>=30

def data_rows(root):
    key=list(sheet(root/'KEY_INFO.xlsx'))[1:];labels={r['A']:r['B'].strip('" ') for r in list(sheet(root/'final mapping.xlsx'))[1:]}
    rows=[]
    for item in key:
        name=item['A'];person=item['B'].split('_')[0];cls=labels[name];d=root/'preprocessed_data'/name
        if cls not in ('correct',*LABELS.values()) or not (d/'reps.csv').exists():continue
        with (d/'reps.csv').open() as f:reps=list(csv.DictReader(f))
        if not reps:continue
        assert json.loads((d/'meta.json').read_bytes())['error_performed'].strip('" ')==cls
        side,front=project(d/'points3d.trc')
        for rep in reps:
            a,b=map(int,(rep['start_frame'],rep['end_frame']));assert 0<=a<b<len(side)
            sv,fv=side[a:b+1:3],front[a:b+1:3]
            for theta in ANGLES:
                angle=np.deg2rad(theta)
                for direction in ((1,) if theta in (0,90) else (1,-1)):
                    pose=sv.copy();pose[:,:,0]=np.cos(angle)*sv[:,:,0]+direction*np.sin(angle)*fv[:,:,0];pose[:,:,2]=np.minimum(sv[:,:,2],fv[:,:,2])
                    f,status=offline_clip(pose)
                    rows.append(dict(person=person,split=part('z3',person),clip=name,rep=int(rep['rep_no']),label=cls,angle=theta,sign=direction,fields=f,status=status))
    return rows

def select(rows,task,split):
    return [r for r in rows if r['split']==split and r['label'] in ('correct',LABELS[task]) and supported(task,r['angle'])]

def train(rows,task):
    sample=[r for r in select(rows,task,'train') if task in r['fields']]
    X=np.array([r['fields'][task] for r in sample]);y=np.array([int(r['label']==LABELS[task]) for r in sample]);g=np.array([r['person'] for r in sample]);m=fit(X,y,g)
    cv=np.full(len(y),np.nan)
    for p in sorted(set(g)):
        ok=g!=p;cv[~ok]=probability(fit(X[ok],y[ok],g[ok]),X[~ok])
    assert np.isfinite(cv).all()
    # Calibrate on participant-disjoint predictions, treating projected angles
    # as correlated augmentations. Permit up to 15% FP in train folds.
    def objective(t):
        fp=float(np.mean(cv[y==0]>=t));rec=float(np.mean(cv[y==1]>=t))
        return fp<=.15,rec-fp,-fp,-abs(t-.5)
    threshold=float(max(np.arange(.30,.96,.01),key=objective));m.update(task=task,features=FEATURES[task],threshold=threshold,
        projections=len(sample),unique_train_reps=len({(x['clip'],x['rep']) for x in sample}),positive_reps=len({(x['clip'],x['rep']) for x in sample if x['label']==LABELS[task]}),people=sorted(set(g)),positive_people=sorted(set(g[y==1])),cv_fp=int((cv[y==0]>=threshold).sum()),cv_tp=int((cv[y==1]>=threshold).sum()),production_enabled=False)
    return m

def report(rows):
    tp=sum(r['label']==1 and r['hit'] for r in rows);fp=sum(r['label']==0 and r['hit'] for r in rows);pos=sum(r['label']==1 for r in rows);n=len(rows)
    return dict(n=n,positives=pos,scored=sum(r['score'] is not None for r in rows),tp=tp,fp=fp,fn=pos-tp,f1=2*tp/max(1,pos+tp+fp),recall=tp/max(1,pos),precision=tp/max(1,tp+fp))

def main(data,out):
    rows=data_rows(data/'24918574/records');print('projection records',len(rows),len({(r['clip'],r['rep']) for r in rows}),flush=True)
    models={t:train(rows,t) for t in TASKS};save(out/'singlephone_weights.json',dict(scope='shadow_only',production_enabled=False,accepted=False,angles=list(ANGLES),models=models,source='doi:10.5281/zenodo.24918574',split='same as R8 public z3'))
    print('FROZEN',[(k,v['unique_train_reps'],v['positive_reps'],v['projections'],v['threshold']) for k,v in models.items()],flush=True)
    detail=[];metrics=[]
    for task in TASKS:
        for split in ('val','test'):
            for angle in ANGLES:
                group=[r for r in select(rows,task,split) if r['angle']==angle]
                if not group:continue
                pred=[];m=models[task]
                for r in group:
                    assert r['person'] not in m['people']
                    z=float(probability(m,r['fields'][task])) if task in r['fields'] else None
                    pred.append(dict(task=task,split=split,angle=angle,sign=r['sign'],person=r['person'],clip=r['clip'],rep=r['rep'],label=int(r['label']==LABELS[task]),score=z,hit=z is not None and z>=m['threshold']))
                detail+=pred;res=dict(task=task,split=split,angle=angle,unique_reps=len({(r['clip'],r['rep']) for r in pred}),**report(pred));metrics.append(res)
                if angle in (0,45,90):print(res,flush=True)
    write_csv(out/'singlephone_projection_metrics.csv',metrics);write_csv(out/'singlephone_projection_predictions.csv',detail)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
