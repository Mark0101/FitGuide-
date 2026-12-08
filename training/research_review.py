"""Research-only task results from inspected local pose caches, no app integration."""
import json,hashlib,html
from pathlib import Path
import numpy as np,pandas as pd,joblib
from .fitness_aqa import EXERCISE_ERRORS
from .improve_pose import sequence,summary

OUT=Path('reports/controlled_review');PHONE=Path('reports/phone_validation/2026-11-25')

def task_statuses(exercise,variant,view,pose_ok):
 if exercise not in EXERCISE_ERRORS:raise ValueError('Unknown exercise')
 result={code:dict(status='not_validated',reason='此任务尚未完成独立视频验证。',finding=None) for code in EXERCISE_ERRORS[exercise]}
 if not pose_ok:
  return {code:dict(status='insufficient_pose',reason='关键点未通过数值门槛，不生成动作对错结论。',finding=None) for code in result}
 if exercise=='squat':
  result['KIE']=dict(status='research_only' if view in ['front','rear','rear_oblique'] else 'unsupported_view',reason='双侧下肢可做研究推理；现有模型未达到可靠提示要求。' if view in ['front','rear','rear_oblique'] else '纯侧面不用于双侧膝内扣评价。',finding=None)
  if view!='side':
   for code in ['KFE','SS']:result[code]=dict(status='unsupported_view',reason='本轮未验证从该机位评价此标签。',finding=None)
 elif exercise=='barbell_row':
  result['Lumbar']['reason']='肩髋骨架不能直接量出腰椎曲率，未开放该项。'
  result['TorsoAngle']=dict(status='not_validated' if view=='side' else 'unsupported_view',reason='现有划船权重主要来自图片，且本批视角未完成视频标签验证。',finding=None)
 elif variant!='barbell_overhead_press':
  for code in result:result[code]=dict(status='variant_unvalidated',reason='当前为坐姿哑铃或其他未核实变式，不直接套用现有任务结论。',finding=None)
 else:
  result['Elbow']=dict(status='research_only',reason='仅研究可见侧肘腕关系；不能据此判断另一侧或整套动作合格。',finding=None)
 return result

def run(manifest):
 entries=json.loads(Path(manifest).read_text(encoding='utf-8-sig'));metrics=pd.read_csv(PHONE/'metrics.csv');OUT.mkdir(parents=True,exist_ok=True);outputs=[];research=[];hashes={}
 for entry in entries:
  sid=entry['id'];rows=metrics[(metrics.id==sid)&(metrics.model=='full')]
  if len(rows)!=1:raise ValueError('Expected exactly one Full result: '+sid)
  m=rows.iloc[0];source=Path(entry['path']);source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
  if source_hash!=m.source_sha256:raise ValueError('Source no longer matches pose cache')
  with np.load(PHONE/(sid+'_full.npz')) as z:raw={k:z[k] for k in ['positions','pixels','visibility','times','width','height']}
  # Match the original RF v2 extractor's 1% image-border policy before features.
  xy=raw['pixels'];vis=raw['visibility'].copy();w=float(raw['width']);h=float(raw['height'])
  vis[(xy[:,:,0]<=.01*w)|(xy[:,:,0]>=.99*w)|(xy[:,:,1]<=.01*h)|(xy[:,:,1]>=.99*h)]=0;raw['visibility']=vis
  observable=float(m.task_observable);pose_ok=bool(m.numerical_gate)
  if entry['exercise']=='squat':
   with np.errstate(divide='ignore',invalid='ignore'):seq,good=sequence(raw,'KIE',True)
   observable=float(good.mean());pose_ok=bool(good.mean()>=.45 and good.sum()>=4)
  tasks=task_statuses(entry['exercise'],entry['variant'],entry['view'],pose_ok)
  if tasks.get('KIE',{}).get('status')=='research_only':
   x=summary(seq)[None,:]
   for seed in [42,43,44]:
    path=Path(f'models/rf_v2/KIE_C_{seed}.joblib');artifact=joblib.load(path)
    if artifact['input_cache_version']!=3 or artifact['input_feature_count']!=x.shape[1]:raise ValueError('Feature version mismatch')
    p=float(artifact['model'].predict_proba(x)[0,1]);hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    research.append(dict(id=sid,task='KIE',seed=seed,raw_probability=p,research_threshold=artifact['research_threshold'],cautious_threshold=artifact['threshold'],automatic_hint_enabled=bool(artifact['threshold']<=1),classification_ground_truth=None))
  outputs.append(dict(id=sid,exercise=entry['exercise'],view=entry['view'],variant=entry['variant'],source_sha256=source_hash,input_pose_model='MediaPipe Full 0.10.21',feature_format='RF v2 C compatible border policy for KIE',numerical_gate_passed=pose_ok,task_quality_fraction=observable,identity_review='sampled_visual_check_only',notes=entry.get('notes',''),task_results=tasks,overall_action_correct=None))
 pd.DataFrame(research).to_csv(OUT/'research_probabilities.csv',index=False,encoding='utf-8-sig')
 (OUT/'results.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'verification.json').write_text(json.dumps(dict(model_hashes=hashes,test_labels_used=False,retrained=False,phone_videos_used_for_threshold_selection=False,production_model_changed=False),indent=2),encoding='utf-8')
 page='<!doctype html><meta charset="utf-8"><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:0 16px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #ddd}img{max-width:100%}</style><h1>受控输入研究检查</h1><p>这是研究入口，不是小程序正式评价。比例是数值门槛，不是准确率；没有给任何视频判定动作合格或不合格。后方和后斜方可作为输入，但每类错误分别判断是否可观察。</p><p><a href="../quality_gate/report.html">门槛对照</a> · <a href="../elbow_observability/report.html">Elbow诊断</a> · <a href="../phone_validation/2026-11-25/report.html">姿态叠加图</a></p>'
 for r in outputs:
  page+='<h2>'+html.escape(r['id'])+'</h2><p>'+html.escape(r['notes'])+'</p><p>配套门槛通过帧：'+f"{r['task_quality_fraction']:.1%}"+'；整段动作对错：未判定。</p>'
  page+=pd.DataFrame([dict(task=k,**v) for k,v in r['task_results'].items()]).to_html(index=False,escape=True)
 (OUT/'report.html').write_text(page,encoding='utf-8')
 print(json.dumps({r['id']:{k:v['status'] for k,v in r['task_results'].items()} for r in outputs},ensure_ascii=False))

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();run(a.manifest)
