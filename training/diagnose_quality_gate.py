"""KIE numerical gate versus reviewed identity, observability and point error."""
import json,html
from pathlib import Path
import numpy as np,pandas as pd
from .pose_features import cache_name

OUT=Path('reports/quality_gate');REQ=[23,24,25,26,27,28];ANCHOR=[11,12,23,24];CRITICAL=sorted(set(REQ+ANCHOR))

def gate(raw,leg_threshold=.5):
 if leg_threshold not in [.5,.3]:raise ValueError('Only preregistered thresholds are supported')
 xy=raw['pixels'];p=raw['positions'];v=raw['visibility']
 finite=np.isfinite(xy).all(axis=2)&np.isfinite(p).all(axis=2)
 inside=raw['crop_inside']&(xy[:,:,0]>=0)&(xy[:,:,0]<raw['width'])&(xy[:,:,1]>=0)&(xy[:,:,1]<raw['height'])
 visible=v>=.5;visible=visible.copy();visible[:,[25,26,27,28]]=v[:,[25,26,27,28]]>=leg_threshold
 observed=finite&inside&visible
 task=observed[:,REQ].all(axis=1);anchor=observed[:,ANCHOR].all(axis=1)
 scale=np.linalg.norm((p[:,11]+p[:,12]-p[:,23]-p[:,24])/2,axis=1)
 good=task&anchor&np.isfinite(scale)&(scale>1e-6)
 return good,dict(detected=np.isfinite(xy).any(axis=(1,2)),finite=finite[:,CRITICAL].all(axis=1),inside=inside[:,CRITICAL].all(axis=1),task=task,anchor_only_failure=task&~anchor,bad_scale=task&anchor&(~np.isfinite(scale)|(scale<=1e-6)))

def reference_state(points,box,xy,person):
 if person!='same':return 'identity_'+person
 states=[points[str(j)]['status'] for j in REQ]
 if any(s in ['occluded','outside'] for s in states):return 'unobservable'
 if any(s!='visible' for s in states):return 'unknown_reference'
 h=box[3]-box[1]
 hit=all(np.isfinite(xy[j]).all() and np.linalg.norm(xy[j]-[points[str(j)]['x'],points[str(j)]['y']])<=.05*h for j in REQ)
 return 'verified_good' if hit else 'localization_error'

def compare_release(base,shadow):
 if base.frame.tolist()!=shadow.frame.tolist():raise ValueError('Frame sets differ')
 extra=shadow.passed.to_numpy()&~base.passed.to_numpy()
 state=shadow.state.to_numpy()
 return dict(extra_frames=int(extra.sum()),extra_verified_good=int((extra&(state=='verified_good')).sum()),extra_unknown=int((extra&(state=='unknown_reference')).sum()),extra_unsafe=int((extra&~np.isin(state,['verified_good','unknown_reference'])).sum()))

def run():
 OUT.mkdir(parents=True,exist_ok=True)
 sources=json.loads(Path('reports/roi_review/final/sources.json').read_text())
 identity=json.loads(Path(sources['final_identity']['path']).read_text())['identity']
 items=json.loads(Path('reports/next_stage/reference/manifest.json').read_text())['items'];items=[i for i in items if i['code']=='KIE']
 clips=pd.read_csv('reports/next_stage/reference/clips.csv');clips=clips[clips.error_code=='KIE'];rows=[];review=[]
 refs={kind:json.loads(Path(sources[kind]['path']).read_text())['annotations'] for kind in ['repair','blind']}
 for model in ['1_full','1_roi','2_full','2_roi']:
  for clip in clips.itertuples():
   with np.load(Path('data/processed/pose_v4_probe')/model/cache_name(clip.sample_id)) as z:raw={k:z[k] for k in z.files}
   for threshold in ([.5,.3] if model=='2_roi' else [.5]):
    good,why=gate(raw,threshold)
    rows.append(dict(sample_id=clip.sample_id,model=model,threshold=threshold,frames=len(good),coverage=float(good.mean()),accepted=bool(good.mean()>=.45 and good.sum()>=4),**{k:int(v.sum()) for k,v in why.items()}))
    for kind,annotations in refs.items():
     for item in items:
      if item['sample_id']!=clip.sample_id or item['id'] not in annotations:continue
      a=annotations[item['id']]
      if a.get('reviewed') is not True:raise ValueError('Unreviewed reference')
      k=int(np.flatnonzero(raw['frame_indices']==item['frame_index'])[0]);person=identity[item['id']][model]
      state=reference_state(a['points'],a['bbox'],raw['pixels'][k],person)
      review.append(dict(reference='blind' if kind=='blind' else 'assisted',frame=item['id'],sample_id=clip.sample_id,model=model,threshold=threshold,passed=bool(good[k]),state=state))
 data=pd.DataFrame(rows);r=pd.DataFrame(review);data.to_csv(OUT/'clip_breakdown.csv',index=False,encoding='utf-8-sig');r.to_csv(OUT/'reviewed_frames.csv',index=False,encoding='utf-8-sig')
 blind=r[(r.reference=='blind')&(r.model=='2_roi')].sort_values('frame');base=blind[blind.threshold==.5];shadow=blind[blind.threshold==.3]
 delta=compare_release(base,shadow)
 decision=dict(shadow=delta,recommendation='keep_0.5',production_model_changed=False,reason='新增放行画面含参考不可观察或定位错误，或参考不足；门槛变化不作为已可靠的模型提升。',sample_scope='16帧盲审中的8帧KIE；其余辅助标注分开报告',test_used=False)
 (OUT/'decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
 summary=data.groupby(['model','threshold']).agg(clips=('accepted','size'),accepted=('accepted','sum'),sampled_frames=('frames','sum'),task_joint_frames=('task','sum'),anchor_only_failures=('anchor_only_failure','sum'),bad_scale=('bad_scale','sum'))
 counts=r[r.passed].groupby(['reference','model','threshold','state']).size()
 text='KIE门槛诊断\n通过数值门槛不代表人物跟对或点位正确。人工无法观察的关节没有坐标真值，不宣称其模型坐标必错，但不将该帧当作可可靠评价。\n'+summary.to_string()+'\n\n获准帧的人工参考状态：\n'+counts.to_string()+'\n\n0.3影子配置相对0.5：\n'+json.dumps(delta,ensure_ascii=False,indent=2)+'\n\n决定：保持0.5，不把0.3作为默认配置，不重写没有额外拦截帧的肩部锚点。下一步优先固定Full，按任务与视角提供可观察状态；需要可靠错误标签后才开放纠错。\n本结果没有使用新手机素材作为带标签真值，也未用测试集选阈值。'
 (OUT/'results.txt').write_text(text,encoding='utf-8-sig');(OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px/1.7 system-ui;margin:30px}pre{white-space:pre-wrap}</style><h1>关键点门槛诊断</h1><pre>'+html.escape(text)+'</pre>',encoding='utf-8');print(json.dumps(decision,ensure_ascii=False))

if __name__=='__main__':run()
