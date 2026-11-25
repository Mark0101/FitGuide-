"""KIE/Elbow train/validation ablations, without reading test media or predictions."""
import json,hashlib,warnings
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from .improve_pose import sequence,summary,windows
from .pose_features import cache_name
from .diagnose_failures import error_mask
from .train_baseline import metrics,choose_threshold,positive_probability
OUT=Path('reports/rf_v2');MODELS=Path('models/rf_v2')

def best_threshold(y,p):
    choices=[]
    for t in np.linspace(.05,1,96):
        pred=p>=t;tp=np.sum(pred&(y==1));fp=np.sum(pred&(y==0));fn=np.sum(~pred&(y==1))
        choices.append((2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,t))
    return float(max(choices)[1])


def prepare(code,manifest):
    datasets={s:[] for s in 'ABCD'};reject=[]
    label_path='Squat/Labeled_Dataset/Labels/error_knees_inward.json' if code=='KIE' else 'OHP/Labeled_Dataset/Labels/error_elbows.json'
    labels=json.loads((Path('data/raw/fitness_aqa/labeled')/label_path).read_text())
    exercise='squat' if code=='KIE' else 'overhead_press'
    old_predictions=pd.read_csv(f'models/rf_v1/{exercise}_{code.lower()}_predictions.csv')
    old_ids=set(old_predictions[old_predictions.split.isin(['train','valid'])].sample_id)
    for r in manifest[manifest.error_code==code].itertuples():
        if r.sample_id in old_ids:
            with np.load(Path('data/processed/pose_v2')/cache_name(r.sample_id)) as z:x=z['summary']
            datasets['A'].append((r.sample_id,r.split,r.label,x))
        path=Path('data/processed/pose_v3')/cache_name(r.sample_id)
        if not path.exists():reject.append(dict(sample_id=r.sample_id,reason='extraction_failed'));continue
        with np.load(path) as z:raw={k:z[k] for k in ['positions','pixels','visibility','times','duration']}
        with np.errstate(invalid='ignore',divide='ignore'):
            b,good=sequence(raw,code,False);c,_=sequence(raw,code,True)
        if good.mean()<.45 or good.sum()<4:
            reject.append(dict(sample_id=r.sample_id,reason='required_joints_or_anchor'));continue
        datasets['B'].append((r.sample_id,r.split,r.label,summary(b)))
        datasets['C'].append((r.sample_id,r.split,r.label,summary(c)))
        error=error_mask(raw['times'],labels[r.sample_id.split(':')[1]])
        count=0
        for start,end in windows(float(raw['duration'])):
            mask=(raw['times']>=start)&(raw['times']<=end)
            if mask.sum()<4 or good[mask].mean()<.45 or good[mask].sum()<4:continue
            label=r.label
            if r.split=='train' and label and np.sum(mask&error&good)<2:continue
            datasets['D'].append((r.sample_id,r.split,label,summary(c[mask])));count+=1
        if not count:reject.append(dict(sample_id=r.sample_id,reason='no_usable_windows'))
    pd.DataFrame(reject).to_csv(OUT/f'{code}_rejected.csv',index=False,encoding='utf-8-sig')
    return datasets,old_predictions


def fit_predict(data,depth,leaf,seed):
    train=[r for r in data if r[1]=='train'];valid=[r for r in data if r[1]=='valid']
    y=np.array([r[2] for r in train]);assert len(set(y))==2
    x=np.array([r[3] for r in train]);v=np.array([r[3] for r in valid])
    model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
        RandomForestClassifier(n_estimators=300,max_depth=depth,min_samples_leaf=leaf,class_weight='balanced',random_state=seed,n_jobs=6))
    # Each clip carries equal total weight even when it contributes many overlapping windows.
    counts=pd.Series([r[0] for r in train]).value_counts()
    weight=np.array([1/counts[r[0]] for r in train])
    model.fit(x,y,randomforestclassifier__sample_weight=weight)
    p=positive_probability(model,v)
    result=pd.DataFrame({'sample_id':[r[0] for r in valid],'label':[r[2] for r in valid],'probability':p})
    result=result.groupby('sample_id',as_index=False).agg(label=('label','first'),probability=('probability','max'))
    return model,result


def run():
    manifest=pd.read_csv('data/processed/fitness_aqa_manifest.csv');manifest=manifest[manifest.error_code.isin(['KIE','Elbow'])&manifest.split.isin(['train','valid'])]
    assert set(manifest.split)=={'train','valid'}
    records=[];config=[];verification=[];training_counts=[]
    for code in ['KIE','Elbow']:
        datasets,old=prepare(code,manifest)
        for stage,rows in datasets.items():
            train={r[0]:r[2] for r in rows if r[1]=='train'}
            training_counts.append(dict(error_code=code,stage=stage,training_rows=sum(r[1]=='train' for r in rows),training_videos=len(train),training_positive_videos=sum(train.values())))
        pd.DataFrame(training_counts).to_csv(OUT/'training_cohorts.csv',index=False,encoding='utf-8-sig')
        sets=[{r[0] for r in rows if r[1]=='valid'} for rows in datasets.values()]
        common=set.intersection(*sets)
        if not common:raise ValueError('No common validation cohort')
        print(code,'cohorts', {s:len(v) for s,v in zip('ABCD',sets)},'common',len(common),flush=True)
        old=old[old.split=='valid'][['sample_id','label','probability']]
        for stage in 'ABCD':
            chosen=None
            grid=[(None,2)]
            if stage in 'BCD':grid=[(d,l) for d in [6,12,None] for l in [2,8]]
            for depth,leaf in grid:
                if stage=='A':model=None;pred=old.copy()
                else:model,pred=fit_predict(datasets[stage],depth,leaf,42)
                cohort=pred[pred.sample_id.isin(common)];y=cohort.label.to_numpy();p=cohort.probability.to_numpy()
                threshold=best_threshold(y,p);score=metrics(y,p,threshold)['f1']
                config.append(dict(error_code=code,stage=stage,depth=depth,leaf=leaf,threshold=threshold,**metrics(y,p,threshold)))
                print(code,stage,depth,leaf,'validation F1',round(score,3),flush=True)
                # Ties prefer larger leaves and shallower trees.
                rank=(score,leaf,-(depth if depth is not None else 10000))
                if chosen is None or rank>chosen[0]:chosen=(rank,depth,leaf,model,pred)
            _,depth,leaf,first_model,first_pred=chosen
            for seed in [42,43,44]:
                if seed==42:model,pred=first_model,first_pred
                else:model,pred=fit_predict(datasets[stage],depth,leaf,seed)
                cohort=pred[pred.sample_id.isin(common)];y=cohort.label.to_numpy();p=cohort.probability.to_numpy()
                threshold=best_threshold(y,p);cautious=choose_threshold(y,p)
                pred['error_code']=code;pred['stage']=stage;pred['seed']=seed
                pred.to_csv(OUT/f'{code}_{stage}_{seed}_predictions.csv',index=False,encoding='utf-8-sig')
                if model is not None:
                    tr=[r for r in datasets[stage] if r[1]=='train']
                    tp=positive_probability(model,np.array([r[3] for r in tr]))
                    train_fit=pd.DataFrame({'sample_id':[r[0] for r in tr],'label':[r[2] for r in tr],'probability':tp}).groupby('sample_id',as_index=False).agg(label=('label','first'),probability=('probability','max'))
                    records.append(dict(error_code=code,stage=stage,seed=seed,scope='training_supervised_only',policy='max_f1',threshold=threshold,accepted=len(train_fit),requested=int(((manifest.error_code==code)&(manifest.split=='train')).sum()),**metrics(train_fit.label.to_numpy(),train_fit.probability.to_numpy(),threshold)))
                for scope,rows in [('common',cohort),('all_accepted',pred)]:
                    y=rows.label.to_numpy();p=rows.probability.to_numpy()
                    for policy,cut in [('fixed',.5),('max_f1',threshold),('cautious',cautious)]:
                        result=metrics(y,p,cut)
                        records.append(dict(error_code=code,stage=stage,seed=seed,scope=scope,policy=policy,
                            threshold=cut,accepted=len(rows),requested=int(((manifest.error_code==code)&(manifest.split=='valid')).sum()),**result))
                if model is not None:
                    artifact=dict(model=model,error_code=code,stage=stage,seed=seed,max_depth=depth,min_samples_leaf=leaf,
                        threshold=cautious,research_threshold=threshold,format_version=3,manual_roi=False,
                        processing=dict(visibility=.5,quality_min=.45,max_gap_seconds=.2,window_seconds=1,stride_seconds=.25,
                                        pooling='max',velocity_units='per_second',normalization='hip/shoulder anchors'),
                        input_cache_version=2 if stage=='A' else 3,
                        threshold_scope='common_validation',input_feature_count=len(datasets[stage][0][3]))
                    if stage=='A':artifact['processing']={'pipeline':'rf_v1','velocity_units':'per_normalized_clip_phase','input_cache_version':2}
                    path=MODELS/f'{code}_{stage}_{seed}.joblib';joblib.dump(artifact,path)
                    loaded=joblib.load(path)['model']
                    example=np.array([r[3] for r in datasets[stage] if r[1]=='valid'][:5])
                    np.testing.assert_allclose(positive_probability(model,example),positive_probability(loaded,example))
                    verification.append(str(path))
            pd.DataFrame(records).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(config).to_csv(OUT/'parameter_search.csv',index=False,encoding='utf-8-sig')
    manifest.to_csv(OUT/'split_manifest.csv',index=False,encoding='utf-8-sig')
    (OUT/'verification.json').write_text(json.dumps(dict(reloaded_models=verification,test_media_used=False,manual_roi_in_models=False),indent=2),encoding='utf-8')

if __name__=='__main__':run()
