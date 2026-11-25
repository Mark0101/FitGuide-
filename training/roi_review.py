"""Archive reviewed inputs and report calibration separately from model accuracy."""
import json,hashlib,shutil,html,argparse
from pathlib import Path
import numpy as np,pandas as pd
from . import reference_pose as pose
from . import compare_pose_review as comparison

OUT=Path('reports/roi_review')

def prepare():
 OUT.mkdir(parents=True,exist_ok=True);inputs=OUT/'inputs';inputs.mkdir(exist_ok=True)
 sources={}
 for name,subset in [('repair',None),('blind','blind_frames.json'),('cases','case_frames.json')]:
  source=Path('C:/Users/18928/Downloads')/(name+'_annotations.json')
  frame_list=Path('reports/reference_calibration')/subset if subset else None
  pose.validate_annotations(source,frame_list)
  digest=hashlib.sha256(source.read_bytes()).hexdigest();dest=inputs/(name+'_'+digest[:12]+'.json')
  if not dest.exists():shutil.copyfile(source,dest)
  sources[name]={'path':str(dest),'sha256':digest}
 sources['identity']=json.loads(Path('reports/reference_calibration/sources.json').read_text())['submitted_identity']
 (OUT/'sources.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
 full=OUT/'full_image';full.mkdir(exist_ok=True);pose.OUT=full
 pose.evaluate(sources['repair']['path'],sources['identity']['path'],models=['1_full','2_full'])
 pose.evaluate(sources['blind']['path'],sources['identity']['path'],'reports/reference_calibration/blind_frames.json','blind',models=['1_full','2_full'])
 comparison.OUT=full;comparison.compare()
 cases_dir=OUT/'cases';cases_dir.mkdir(exist_ok=True);pose.OUT=cases_dir
 pose.evaluate(sources['cases']['path'],sources['identity']['path'],'reports/reference_calibration/case_frames.json',models=['1_full','2_full'])
 repair=json.loads(Path(sources['repair']['path']).read_text())['annotations'];blind=json.loads(Path(sources['blind']['path']).read_text())['annotations']
 manifest={i['id']:i for i in json.loads((pose.REF/'manifest.json').read_text())['items']}
 rows=[]
 for key,b in blind.items():
  a=repair[key];height=a['bbox'][3]-a['bbox'][1]
  for joint,p in b['points'].items():
   old=a['points'][joint];both=p['status']==old['status']=='visible'
   err=float(np.linalg.norm([p['x']-old['x'],p['y']-old['y']])/height) if both else None
   rows.append(dict(frame=key,code=manifest[key]['code'],joint=int(joint),assisted_status=old['status'],blind_status=p['status'],same_status=p['status']==old['status'],both_visible=both,normalized_disagreement=err,over_005=bool(both and err>.05)))
 pd.DataFrame(rows).to_csv(OUT/'annotation_agreement.csv',index=False,encoding='utf-8-sig')
 pose.OUT=Path('reports/next_stage');report()

def report():
 sources=json.loads((OUT/'sources.json').read_text());full=OUT/'full_image'
 summary=pd.read_csv(full/'pose_accuracy_blind_subset.csv');task=pd.read_csv(full/'blind_pose_comparison.csv');agreement=pd.read_csv(OUT/'annotation_agreement.csv')
 lines=['人体裁剪对照：阶段报告','完成：72帧补标、16帧盲审及3帧疑难核查的格式检查；原始文件按SHA256归档。','全图成绩使用此前的人物身份复核；裁剪模型身份尚待人工确认，不能据此宣布裁剪准确率提升。','盲审全部可见点（包括归一化锚点）：',summary.to_string(index=False),'盲审任务关节（KIE髋膝踝、Elbow肩肘腕），按视频配对5000次抽样：',task.to_string(index=False),'初标辅助与盲审的状态和位置差异：',agreement.groupby('code').agg(points=('same_status','size'),same_status=('same_status','mean'),both_visible=('both_visible','sum'),large_disagreement=('over_005','sum')).to_string(),'二次盲审仍可能存在人体左右、标点误差；16帧不能代表全部数据集。','下一步：打开选人复核页，保留全图结果，补充1_roi和2_roi各72帧；导出reference_identity.json。']
 lines.append('现有姿态缓存目录：'+', '.join(sorted(p.name for p in pose.CACHE.iterdir() if p.is_dir())))
 cases=pd.read_csv(OUT/'cases/point_errors_assisted_subset.csv')
 lines.extend(['三帧疑难核查（定向挑选，仅用于解释失败，不混入盲审成绩）：',cases.groupby(['frame','model']).agg(visible_points=('hit','size'),hits=('hit','sum'),located=('detected','mean')).to_string(),'runtime.csv是各次缓存提取的解码、缩放和推理耗时，不含模型加载，且不是同时同条件的严格性能测试。'])
 text='\n\n'.join(lines);(OUT/'results.txt').write_text(text,encoding='utf-8-sig')
 (OUT/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>人体裁剪阶段报告</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:0 16px}pre{white-space:pre-wrap}</style><h1>人体裁剪阶段报告</h1><p><a href="../next_stage/reference/identity_review.html">继续选人复核</a></p><pre>'+html.escape(text)+'</pre></html>',encoding='utf-8')
 (OUT/'pending_review.json').write_text(json.dumps({'crop_identity':'waiting_for_human_review','roi_accuracy':'not_computed_without_identity','test_media_used':False,'input_hashes':sources},indent=2),encoding='utf-8')

def finalize():
 from .pose_features import cache_name
 sources=json.loads((OUT/'sources.json').read_text());items=json.loads((pose.REF/'manifest.json').read_text())['items'];clips=pd.read_csv(pose.REF/'clips.csv')
 for value in sources.values():assert hashlib.sha256(Path(value['path']).read_bytes()).hexdigest()==value['sha256']
 annotations=json.loads(Path(sources['repair']['path']).read_text())['annotations'];expected_roi={}
 for sid,g in pd.DataFrame(items).groupby('sample_id'):
  boxes=np.array([annotations[key]['bbox'] for key in g.id]);x0,y0=boxes[:,:2].min(axis=0);x1,y1=boxes[:,2:].max(axis=0);dx=(x1-x0)*.1;dy=(y1-y0)*.1;w=g.width.iloc[0];h=g.height.iloc[0]
  expected_roi[sid]=[max(0,(x0-dx)/w),max(0,(y0-dy)/h),min(1,(x1+dx)/w),min(1,(y1+dy)/h)]
 outputs=[]
 for model in ['1_full','2_full','1_roi','2_roi']:
  for r in clips.itertuples():
   path=pose.CACHE/model/cache_name(r.sample_id)
   with np.load(path) as z:
    sig=json.loads(str(z['signature']));assert sig['complexity']==int(model[0]);assert (sig['roi'] is not None)==model.endswith('roi')
    if model.endswith('roi'):np.testing.assert_allclose(sig['roi'],expected_roi[r.sample_id])
    indices=z['frame_indices'];assert set(i['frame_index'] for i in items if i['sample_id']==r.sample_id)<=set(indices.tolist())
    outputs.append(dict(model=model,code=r.error_code,sample_id=r.sample_id,frames=len(indices),seconds=float(z['seconds']),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  for i in items:assert (pose.REF/(model+'_'+i['id']+'.jpg')).is_file()
 pd.DataFrame(outputs).to_csv(OUT/'probe_verification.csv',index=False,encoding='utf-8-sig')
 runtime=pd.DataFrame(outputs).groupby(['code','model']).agg(clips=('seconds','size'),frames=('frames','sum'),seconds=('seconds','sum'));runtime['seconds_per_sampled_frame']=runtime.seconds/runtime.frames
 runtime.to_csv(OUT/'runtime.csv',encoding='utf-8-sig')
 original=[]
 for r in json.loads(Path('reports/rf_v1/verification.json').read_text())['models']:
  path=Path('models/rf_v1')/(r['task'].replace('/','_').lower()+'_rf.joblib');assert hashlib.sha256(path.read_bytes()).hexdigest()==r['model_sha256'];original.append(str(path))
 (OUT/'verification.json').write_text(json.dumps(dict(probe_outputs=len(outputs),overlays=4*len(items),reviewed_frames=72,blind_frames=16,cases=3,original_models_unchanged=original,pending_crop_identity_decisions=144,test_media_used=False),indent=2),encoding='utf-8')
 report()

def complete(identity_path):
 data=json.loads(Path(identity_path).read_text(encoding='utf-8-sig'))
 items=json.loads((pose.REF/'manifest.json').read_text())['items'];models=['1_full','2_full','1_roi','2_roi']
 if data.get('version')!=1 or set(data.get('identity',{}))!={i['id'] for i in items}:raise ValueError('Identity frame IDs mismatch')
 for i in items:
  for name in models:
   if data['identity'][i['id']].get(name) not in ['same','different','undetected','uncertain']:raise ValueError('Incomplete identity: '+i['id']+'/'+name)
 sources=json.loads((OUT/'sources.json').read_text());digest=hashlib.sha256(Path(identity_path).read_bytes()).hexdigest();dest=OUT/'inputs'/('identity_'+digest[:12]+'.json')
 if not dest.exists():shutil.copyfile(identity_path,dest)
 sources['final_identity']={'path':str(dest),'sha256':digest}
 final=OUT/'final';final.mkdir(exist_ok=True)
 (final/'sources.json').write_text(json.dumps(sources,indent=2),encoding='utf-8')
 pose.OUT=final
 pose.evaluate(sources['repair']['path'],dest,models=models)
 pose.evaluate(sources['blind']['path'],dest,'reports/reference_calibration/blind_frames.json','blind',models=models)
 comparison.OUT=final;comparison.compare()
 cases=final/'cases';cases.mkdir(exist_ok=True);pose.OUT=cases
 pose.evaluate(sources['cases']['path'],dest,'reports/reference_calibration/case_frames.json',models=models)
 identities=[]
 for code in ['KIE','Elbow']:
  for name in models:
   values=[data['identity'][i['id']][name] for i in items if i['code']==code]
   identities.append(dict(code=code,model=name,frames=len(values),**{s:values.count(s) for s in ['same','different','undetected','uncertain']}))
 idf=pd.DataFrame(identities);idf.to_csv(final/'identity_accuracy.csv',index=False,encoding='utf-8-sig')
 old=json.loads(Path(sources['identity']['path']).read_text(encoding='utf-8-sig'))['identity']
 changes=[dict(frame=i['id'],model=m,old=old[i['id']][m],new=data['identity'][i['id']][m]) for i in items for m in ['1_full','2_full'] if old[i['id']][m]!=data['identity'][i['id']][m]]
 from .pose_features import cache_name
 from .improve_pose import sequence
 quality=[]
 clips=pd.read_csv(pose.REF/'clips.csv')
 for r in clips.itertuples():
  for name in models:
   with np.load(pose.CACHE/name/cache_name(r.sample_id)) as z:raw={k:z[k] for k in ['positions','pixels','visibility','times']}
   with np.errstate(divide='ignore',invalid='ignore'):_,good=sequence(raw,r.error_code,True)
   quality.append(dict(code=r.error_code,model=name,sample_id=r.sample_id,coverage=float(good.mean()),accepted=bool(good.mean()>=.45 and good.sum()>=4)))
 quality=pd.DataFrame(quality);quality.to_csv(final/'bilateral_quality.csv',index=False,encoding='utf-8-sig')
 summary=pd.read_csv(final/'blind_pose_comparison.csv');assisted=pd.read_csv(final/'pose_accuracy.csv')
 selected=summary[summary.candidate_passed]
 decision={'identity_frames':len(items),'identity_decisions':len(items)*len(models),'old_full_identity_changes':changes,'passed_candidates':selected[['code','model']].to_dict('records'),'automatic_person_selection_implemented':False,'test_used':False,'requires_independent_test':True}
 decision['whole_video_quality_checks']=[dict(code=r.code,model=r.model,baseline_accepted=int(quality[(quality.code==r.code)&(quality.model=='1_full')].accepted.sum()),candidate_accepted=int(quality[(quality.code==r.code)&(quality.model==r.model)].accepted.sum())) for r in selected.itertuples()]
 decision['production_model_replaced']=False
 (final/'decision.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
 lines=['人体裁剪对照：完整复核结果','72帧×4种输出的288项身份判断已齐全；原始JSON已按SHA256备份。','盲审16帧的任务关节点命中率（误差不超过人体框高5%，跟错人/漏检算失败）：',summary.to_string(index=False),'研究筛选条件：较Full全图至少增加5个百分点；视频配对抽样95%区间下界大于0；跟错人不增加。', '通过筛选的候选：'+str(decision['passed_candidates']),'全部72帧的人物身份判断：',idf.to_string(index=False),'沿用旧双侧关键点及归一化锚点门槛的24视频统计（不是人工准确率）：',quality.groupby(['code','model']).agg(videos=('accepted','size'),accepted=('accepted','sum'),mean_coverage=('coverage','mean')).to_string(),'带初标辅助的72帧点位结果（不能替代盲审比较）：',assisted.to_string(index=False),'旧全图身份判断发生变化的数量：'+str(len(changes)), '结论：未通过筛选的方案不扩大提取或替换现有模型；通过者也仅是后续研究候选，人工框收益不能当作自动选人收益。','后续：KIE优先研究主体定位后再用Heavy；Elbow继续Full与单侧随机森林。其他数据还没有人工人体框，不能把这24段的框复制到全量视频，也不能用这点样本重新训练后宣称提升。','下一次提取实验应先对这24段验证自动主体定位/持续跟踪是否接近人工框结果，再扩大未见视频验证。当前不新增人工标注任务。','16帧来自已有训练/验证集，且比较了多个候选，成绩仅用于开发筛选；独立测试、真实手机视频和产品上线条件尚未完成。']
 text='\n\n'.join(lines);(final/'results.txt').write_text(text,encoding='utf-8-sig')
 text+='\n\n关键限制：点位筛选通过不等于整段视频可评价。候选与Full的旧双侧门槛对照：\n'+json.dumps(decision['whole_video_quality_checks'],ensure_ascii=False)+'\n当前KIE Heavy+裁剪只通过2/12段，Full全图5/12段。下一步先分析低置信度、遮挡与身体锚点导致的拒评；在验证真实误差前不直接降低可见度门槛。通过这一步后，再验证自动主体定位是否能复现人工框收益。\n'
 (final/'results.txt').write_text(text,encoding='utf-8-sig')
 page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>完整裁剪对照结果</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:0 16px}pre{white-space:pre-wrap}</style><h1>完整裁剪对照结果</h1><pre>'+html.escape(text)+'</pre></html>'
 (final/'report.html').write_text(page,encoding='utf-8')
 (OUT/'report.html').write_text(page,encoding='utf-8')
 (OUT/'pending_review.json').write_text(json.dumps(dict(crop_identity='complete',roi_accuracy='computed',independent_test='pending',input_hashes=sources),indent=2),encoding='utf-8')
 verification=json.loads((OUT/'verification.json').read_text());verification.update(pending_crop_identity_decisions=0,completed_identity_decisions=288,final_identity_sha256=digest)
 (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
 print(idf.to_string(index=False))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--identity');a=p.parse_args()
 if a.identity:complete(a.identity)
 else:prepare()
