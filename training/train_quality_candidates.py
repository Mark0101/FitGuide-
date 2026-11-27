"""Seven error classifiers: train-only group calibration, then fixed validation."""
import json,html,hashlib,warnings
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from .fitness_aqa import EXERCISE_ERRORS
from .pose_features import cache_name
from .improve_pose import sequence,summary,bounded_fill
from .single_arm_baseline import features as single_arm
from .improve_baseline import best_threshold
from .train_baseline import metrics,choose_threshold

OUT=Path('reports/quality_models');MODELS=Path('models/quality_models')

def elbow_features(raw):
 original,good=single_arm(raw);xy=raw['pixels'];parts=[]
 for k,(shoulder,elbow,wrist,hip) in enumerate([(11,13,15,23),(12,14,16,24)]):
  scale=np.linalg.norm(xy[:,shoulder]-xy[:,hip],axis=1);scale=np.where(good[k],scale,np.nan)
  axis=(xy[:,shoulder]-xy[:,hip])/scale[:,None];normal=np.column_stack([-axis[:,1],axis[:,0]])
  delta=(xy[:,wrist]-xy[:,elbow])/scale[:,None];upper=(xy[:,elbow]-xy[:,shoulder])/scale[:,None]
  local=np.column_stack([np.abs((delta*normal).sum(1)),(delta*axis).sum(1),np.linalg.norm(delta,axis=1),np.abs((upper*normal).sum(1)),(upper*axis).sum(1)])
  local[~good[k]]=np.nan;parts.append(bounded_fill(local,raw['times']))
 stack=np.stack(parts)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  pooled=np.column_stack([np.nanmean(stack,axis=0),np.nanmax(stack,axis=0),np.abs(stack[0]-stack[1])])
 return np.r_[original,summary(pooled)].astype('float32'),good

def data_for(exercise,code,manifest):
 rows=[];values=[]
 old=pd.read_csv(f'models/rf_v1/{exercise}_{code.lower()}_predictions.csv',usecols=['sample_id','split']);accepted=set(old[old.split.isin(['train','valid'])].sample_id)
 for r in manifest[(manifest.exercise==exercise)&(manifest.error_code==code)].sort_values('sample_id').itertuples():
  if code in ['KIE','Elbow']:
   with np.load(Path('data/processed/pose_v3')/cache_name(r.sample_id)) as z:raw={k:z[k] for k in ['positions','pixels','visibility','times','width','height']}
   with np.errstate(divide='ignore',invalid='ignore'):
    if code=='KIE':seq,good=sequence(raw,code,True);x=summary(seq);ok=good.mean()>=.45 and good.sum()>=4
    else:x,good=elbow_features(raw);ok=bool(((good.mean(1)>=.45)&(good.sum(1)>=4)).any())
   if not ok:continue
  else:
   if r.sample_id not in accepted:continue
   with np.load(Path('data/processed/pose_v2')/cache_name(r.sample_id)) as z:x=z['summary']
  rows.append(dict(sample_id=r.sample_id,split=r.split,label=r.label,group_id=r.group_id,source_type=r.source_type));values.append(x)
 df=pd.DataFrame(rows);x=np.array(values,dtype='float32');x[~np.isfinite(x)]=np.nan
 return df,x

def partitions(df):
 train=np.flatnonzero((df.split=='train').to_numpy());valid=np.flatnonzero((df.split=='valid').to_numpy())
 a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(train,groups=df.iloc[train].group_id))
 fit,cal=train[a],train[b]
 for left,right in [(fit,cal),(fit,valid),(cal,valid)]:
  if set(df.iloc[left].group_id)&set(df.iloc[right].group_id):raise ValueError('Group leakage')
 for ids in [fit,cal,valid]:
  if len(set(df.iloc[ids].label))!=2:raise ValueError('Both classes required in every partition')
 return fit,cal,valid

def estimator(name,seed):
 if name=='extra_trees':return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),ExtraTreesClassifier(n_estimators=300,max_depth=12,min_samples_leaf=4,max_features=.7,class_weight='balanced',random_state=seed,n_jobs=4))
 return HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=15,min_samples_leaf=15,l2_regularization=5.,class_weight='balanced',early_stopping=False,random_state=seed)

def run():
 OUT.mkdir(parents=True,exist_ok=True);MODELS.mkdir(parents=True,exist_ok=True)
 m=pd.read_csv('data/processed/fitness_aqa_manifest.csv');m=m[m.split.isin(['train','valid'])]
 all_metrics=[];selection=[];catalog=[]
 with threadpool_limits(limits=4):
  for exercise,codes in EXERCISE_ERRORS.items():
   for code in codes:
    df,x=data_for(exercise,code,m);fit,cal,valid=partitions(df);y=df.label.to_numpy();df['partition']=''
    for name,ids in [('fit',fit),('calibration',cal),('validation',valid)]:df.loc[ids,'partition']=name
    df.to_csv(OUT/f'{code}_cohort.csv',index=False,encoding='utf-8-sig')
    best=None
    for name in ['extra_trees','hist_gradient_boosting']:
     model=estimator(name,42);model.fit(x[fit],y[fit]);p=model.predict_proba(x[cal])[:,1];ap=average_precision_score(y[cal],p)
     selection.append(dict(task=code,model=name,calibration_ap=ap,fit=len(fit),calibration=len(cal),validation=len(valid)))
     if best is None or ap>best[0]:best=(ap,name,model)
    records=[]
    for seed in [42,43,44]:
     model=best[2] if seed==42 else estimator(best[1],seed)
     if seed!=42:model.fit(x[fit],y[fit])
     cp=model.predict_proba(x[cal])[:,1];vp=model.predict_proba(x[valid])[:,1]
     cut=best_threshold(y[cal],cp);cautious=choose_threshold(y[cal],cp);calap=float(average_precision_score(y[cal],cp))
     safe=metrics(y[valid],vp,cautious);predicted=int((vp>=cautious).sum());qualified=bool(cautious<=1 and safe['precision']>=.8 and predicted>=5)
     recipe='kie_v3_C' if code=='KIE' else 'elbow_local_body_axis_v1' if code=='Elbow' else 'pose_v2_summary'
     path=MODELS/f'{code}_{seed}.joblib'
     artifact=dict(model=model,exercise=exercise,error_code=code,feature_recipe=recipe,input_features=x.shape[1],input_types=sorted(df.source_type.unique().tolist()),seed=seed,model_type=best[1],research_threshold=cut,cautious_threshold=cautious,advice_enabled=False,validation_qualified=qualified,calibration_ap=calap,threshold_source='train_group_holdout_20_percent',test_used=False)
     joblib.dump(artifact,path);np.testing.assert_allclose(joblib.load(path)['model'].predict_proba(x[valid]),model.predict_proba(x[valid]))
     pd.DataFrame(dict(sample_id=df.iloc[valid].sample_id,label=y[valid],probability=vp)).to_csv(OUT/f'{code}_{seed}_predictions.csv',index=False,encoding='utf-8-sig')
     for policy,t in [('fixed',.5),('calibrated_f1',cut),('cautious',cautious)]:all_metrics.append(dict(exercise=exercise,task=code,seed=seed,model=best[1],policy=policy,threshold=t,**metrics(y[valid],vp,t)))
     records.append(dict(path=str(path),qualified=qualified,calibration_ap=calap,seed=seed))
     print(code,best[1],seed,'valF1',round(metrics(y[valid],vp,cut)['f1'],3),'cautious_precision',round(safe['precision'],3),'hints',predicted,flush=True)
    stable=sum(r['qualified'] for r in records)>=2
    # Candidate choice remains calibration-only; validation is an opening gate.
    chosen=max(records,key=lambda r:r['calibration_ap']);artifact=joblib.load(chosen['path']);enabled=bool(stable and chosen['qualified']);artifact['advice_enabled']=enabled;joblib.dump(artifact,chosen['path'])
    catalog.append(dict(exercise=exercise,error_code=code,path=chosen['path'],input_types=artifact['input_types'],feature_recipe=artifact['feature_recipe'],qualified_seeds=sum(r['qualified'] for r in records),advice_enabled=enabled,model_sha256=hashlib.sha256(Path(chosen['path']).read_bytes()).hexdigest()))
    pd.DataFrame(all_metrics).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(selection).to_csv(OUT/'selection.csv',index=False,encoding='utf-8-sig');(MODELS/'catalog.json').write_text(json.dumps(catalog,indent=2),encoding='utf-8')
 report()

def report():
 df=pd.read_csv(OUT/'metrics.csv');catalog=json.loads((MODELS/'catalog.json').read_text())
 table=df.groupby(['exercise','task','policy']).agg(f1=('f1','mean'),precision=('precision','mean'),recall=('recall','mean'),videos=('samples','first')).reset_index()
 text='动作错误分类模型新一轮训练\n七任务分别建模，未合并成任意总分。两个候选仅按训练内分组校准集AP选择，三种随机种子复核。阈值从校准集选择，官方验证集不用于网格挑模型或阈值；历史验证集已反复使用，仍不是独立测试。未读取测试媒体，用户4段视频未参与训练或选阈值。\n\n'+table.to_string(index=False)+'\n\n提示候选目录：\n'+pd.DataFrame(catalog)[['exercise','error_code','input_types','qualified_seeds','advice_enabled']].to_string(index=False)+'\n\n开启提示候选要求：校准集能找到精确率>=80%且至少5次正向预测的阈值，并在验证集上至少2/3种子仍满足。候选不等于已上线或独立手机验证通过。图片任务不直接用于整段视频评价。\nHistGradientBoosting在固定配置、样本下不同随机种子可能得到相同结果，不是三份独立验证。新一轮只使用约80%原训练样本拟合，余下用于校准；与旧模型训练量、阈值来源不同，不能把分数直接当同协议提升。各类别比较还需看多数类基线、精确率、召回率及拒评范围。\n'
 (OUT/'results.txt').write_text(text,encoding='utf-8-sig');(OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px/1.7 system-ui;max-width:1200px;margin:30px auto}pre{white-space:pre-wrap}</style><h1>动作错误模型训练</h1><pre>'+html.escape(text)+'</pre>',encoding='utf-8')

if __name__=='__main__':run()
