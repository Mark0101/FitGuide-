"""Video-level Elbow ablation using visible-side 2D features; no side labels."""
import json,html,hashlib
from pathlib import Path
import joblib,numpy as np,pandas as pd
from .improve_pose import bounded_fill,summary
from .improve_baseline import fit_predict,best_threshold
from .pose_features import cache_name
from .train_baseline import metrics,choose_threshold

OUT=Path('reports/single_arm');MODELS=Path('models/single_arm')

def features(raw):
 xy=np.asarray(raw['pixels'],dtype=float);v=raw['visibility'];t=raw['times']
 if len(t)<2 or not np.all(np.diff(t)>0):raise ValueError('Non-increasing frame times')
 finite=np.isfinite(xy).all(axis=2)&(v>=.5)
 if 'width' in raw:finite &= (xy[:,:,0]>=0)&(xy[:,:,0]<raw['width'])&(xy[:,:,1]>=0)&(xy[:,:,1]<raw['height'])
 parts=[];goods=[]
 for shoulder,elbow,wrist,hip in [(11,13,15,23),(12,14,16,24)]:
  scale=np.linalg.norm(xy[:,shoulder]-xy[:,hip],axis=1)
  good=finite[:,[shoulder,elbow,wrist,hip]].all(axis=1)&(scale>1e-6);goods.append(good)
  scale=np.where(good,scale,np.nan)
  e=(xy[:,elbow]-xy[:,shoulder])/scale[:,None];w=(xy[:,wrist]-xy[:,shoulder])/scale[:,None]
  u=-e;z=w-e;den=np.linalg.norm(u,axis=1)*np.linalg.norm(z,axis=1)
  angle=np.degrees(np.arccos(np.clip(np.sum(u*z,axis=1)/np.where(den>1e-8,den,np.nan),-1,1)))
  base=np.column_stack([e,w,angle,w-e]);base[~good]=np.nan;base=bounded_fill(base,t)
  velocity=np.full_like(base,np.nan);velocity[1:]=np.diff(base,axis=0)/np.diff(t)[:,None];velocity[0]=velocity[1]
  parts.extend([base,velocity])
 good=np.array(goods)
 return np.r_[summary(np.column_stack(parts)),good.mean(axis=1)].astype('float32'),good

def run():
 OUT.mkdir(parents=True,exist_ok=True);MODELS.mkdir(parents=True,exist_ok=True)
 m=pd.read_csv('data/processed/fitness_aqa_manifest.csv');m=m[(m.error_code=='Elbow')&m.split.isin(['train','valid'])].sort_values('sample_id')
 assert not set(m[m.split=='train'].group_id)&set(m[m.split=='valid'].group_id)
 old=pd.read_csv('reports/next_stage/Elbow_cohort.csv');oldtrain=set(old[old.split=='train'].sample_id);fixed=set(old[old.split=='valid'].sample_id)
 data=[];cohort=[]
 for r in m.itertuples():
  with np.load(Path('data/processed/pose_v3')/cache_name(r.sample_id)) as z:
   raw={k:z[k] for k in ['pixels','visibility','times','width','height']}
  with np.errstate(divide='ignore',invalid='ignore'):x,good=features(raw)
  # A single consistent side must pass, rather than alternating unrelated arms.
  accepted=bool(((good.mean(axis=1)>=.45)&(good.sum(axis=1)>=4)).any())
  cohort.append(dict(sample_id=r.sample_id,split=r.split,label=r.label,group_id=r.group_id,accepted=accepted,left_quality=float(good[0].mean()),right_quality=float(good[1].mean())))
  if accepted:data.append((r.sample_id,r.split,r.label,x))
 pd.DataFrame(cohort).to_csv(OUT/'cohort.csv',index=False,encoding='utf-8-sig')
 results=[];decisions=[]
 for variant in ['matched_train','expanded_train']:
  rows=[r for r in data if r[1]=='valid' or variant=='expanded_train' or r[0] in oldtrain]
  common=fixed&{r[0] for r in rows if r[1]=='valid'}
  gains=[];models=[]
  for seed in [42,43,44]:
   model,pred=fit_predict(rows,12,8,seed);pred.to_csv(OUT/f'{variant}_{seed}_predictions.csv',index=False,encoding='utf-8-sig')
   common_pred=pred[pred.sample_id.isin(common)]
   if common_pred.empty:raise ValueError('No common validation samples')
   threshold=best_threshold(common_pred.label.to_numpy(),common_pred.probability.to_numpy());cautious=choose_threshold(common_pred.label.to_numpy(),common_pred.probability.to_numpy())
   baseline=pd.read_csv(f'reports/rf_v2/Elbow_C_{seed}_predictions.csv');baseline=baseline[baseline.sample_id.isin(common)]
   oldcut=best_threshold(baseline.label.to_numpy(),baseline.probability.to_numpy());bf1=metrics(baseline.label,baseline.probability,oldcut)['f1']
   cf1=metrics(common_pred.label,common_pred.probability,threshold)['f1'];gains.append(cf1-bf1)
   for scope,p in [('common',common_pred),('all_accepted',pred)]:
    for policy,cut in [('max_f1',threshold),('fixed',.5),('cautious',cautious)]:
     results.append(dict(variant=variant,seed=seed,scope=scope,policy=policy,threshold=cut,requested=int((m.split=='valid').sum()),training_videos=sum(r[1]=='train' for r in rows),**metrics(p.label,p.probability,cut)))
   artifact=dict(model=model,variant=variant,seed=seed,format_version=1,features='same_side_shoulder_hip_2d',research_threshold=threshold,cautious_threshold=cautious,test_used=False,side_labels=False)
   path=MODELS/f'{variant}_{seed}.joblib';joblib.dump(artifact,path)
   vx=np.array([r[3] for r in rows if r[1]=='valid']);np.testing.assert_allclose(joblib.load(path)['model'].predict_proba(vx),model.predict_proba(vx))
   models.append(str(path));print(variant,seed,'F1',cf1,'gain',cf1-bf1,flush=True)
  decision=dict(variant=variant,mean_gain=float(np.mean(gains)),improved_seeds=int(sum(g>0 for g in gains)),common_videos=len(common),fixed_videos=len(fixed),lost_fixed_ids=sorted(fixed-common),passed=bool(np.mean(gains)>=.03 and sum(g>0 for g in gains)>=2 and common==fixed),models=models)
  decisions.append(decision)
 pd.DataFrame(results).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
 (OUT/'decision.json').write_text(json.dumps(decisions,indent=2),encoding='utf-8')
 lines=['Elbow 单侧特征对照（开发验证，不是独立测试）','同侧肩肘腕髋在原始采样帧中可用至少45%且至少4帧；不把不同侧拼成一条手臂。','matched_train控制原训练视频清单；expanded_train加入新增可评价训练视频。','每段视频只使用一个官方标签；不能判断被遮挡的一侧或据此证明整套动作正确。','深度12、叶节点至少8样本、300棵树，沿用RF_v2_C配置；阈值仅在共同验证视频上选取。',pd.DataFrame(decisions).drop(columns='models').to_string(index=False),'全部验证视频包含拒评，应与all_accepted成绩及cohort.csv一起看；不能把拒评当阴性。','既有验证集已经多次调参，结果有选择偏差；本轮不接入小程序。']
 (OUT/'results.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
 report()

def report():
 m=pd.read_csv(OUT/'metrics.csv');table=m[m.policy=='max_f1'].groupby(['variant','scope']).agg(mean_f1=('f1','mean'),std_f1=('f1','std'),videos=('samples','first'),training_videos=('training_videos','first')).reset_index()
 c=pd.read_csv(OUT/'cohort.csv');counts=c.groupby(['split','accepted']).agg(videos=('sample_id','size'),positives=('label','sum'))
 cautious=m[(m.policy=='cautious')&(m.scope=='common')].groupby('variant').threshold.apply(lambda s:int((s<=1).sum()))
 source=(OUT/'results.txt').read_text(encoding='utf-8-sig')
 text=source+'\n\n'+table.to_string(index=False)+'\n\n关键点门槛（不等于人工验证可靠性）：\n'+counts.to_string()+'\n\n共同验证集上达到80%精确率且至少5次提示的种子数量：\n'+cautious.to_string()+'\n'
 (OUT/'summary.txt').write_text(text,encoding='utf-8-sig')
 page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>单侧特征实验与复核入口</title><style>body{font:16px/1.7 system-ui;max-width:1050px;margin:30px auto;padding:0 16px}pre{white-space:pre-wrap}a{display:block;margin:12px 0}</style><h1>单侧特征实验与复核入口</h1><p>先补齐1帧，再做16帧空白盲审。三帧疑难核查单独导出；人体裁剪比较尚未完成。</p><a href="../reference_calibration/repair.html">补齐第58帧（已载入你们提交的71帧）</a><a href="../reference_calibration/blind.html">16帧盲审（最好由另一位组员完成）</a><a href="../reference_calibration/cases.html">3帧疑难核查（与盲审统计分开）</a><pre>'+html.escape(text)+'</pre></html>'
 (OUT/'report.html').write_text(page,encoding='utf-8')
 hashes={}
 for r in json.loads(Path('reports/rf_v1/verification.json').read_text())['models']:
  p=Path('models/rf_v1')/(r['task'].replace('/','_').lower()+'_rf.joblib');digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==r['model_sha256'];hashes[str(p)]=digest
 artifacts={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in MODELS.glob('*.joblib')}
 (OUT/'verification.json').write_text(json.dumps(dict(original_models_unchanged=hashes,new_models_sha256=artifacts,test_media_used=False,train_valid_groups_disjoint=not bool(set(c[c.split=='train'].group_id)&set(c[c.split=='valid'].group_id)),pending=['missing_frame','blind_review','case_review','manual_roi_identity_review','independent_test']),indent=2),encoding='utf-8')

if __name__=='__main__':run()
