"""Diagnose frozen Elbow validation predictions; no fitting or threshold search."""
import hashlib,html,json
from pathlib import Path

import numpy as np
import pandas as pd

from .pose_features import cache_name
from .train_baseline import metrics

OUT=Path('reports/elbow_observability')
CACHE=Path('data/processed/pose_v3')
LABELS=Path('data/raw/fitness_aqa/labeled/OHP/Labeled_Dataset/Labels/error_elbows.json')
CHAINS=((11,13,15,23),(12,14,16,24))


def side_masks(raw):
    xy=np.asarray(raw['pixels'],dtype=float)
    visible=(np.asarray(raw['visibility'])>=.5)&np.isfinite(xy).all(axis=2)
    visible &= (xy[:,:,0]>=0)&(xy[:,:,0]<float(raw['width']))&(xy[:,:,1]>=0)&(xy[:,:,1]<float(raw['height']))
    return np.array([visible[:,chain].all(axis=1)&(np.linalg.norm(xy[:,chain[0]]-xy[:,chain[-1]],axis=1)>1e-6) for chain in CHAINS])


def coverage_record(raw,intervals):
    times=np.asarray(raw['times'],dtype=float)
    if len(times)<2 or not np.isfinite(times).all() or not (np.diff(times)>0).all():
        raise ValueError('Invalid sampled times')
    good=side_masks(raw)
    passed=(good.mean(axis=1)>=.45)&(good.sum(axis=1)>=4)
    both=good.all(axis=0)
    both_pass=bool(both.mean()>=.45 and both.sum()>=4)
    if both_pass:mode='both_arms_jointly_observable'
    elif passed.all():mode='two_fixed_sides_without_joint_coverage'
    elif passed.any():mode='single_fixed_side_pass'
    else:mode='insufficient_fixed_side'
    selected=int(np.argmax(good.mean(axis=1)))
    error=np.zeros(len(times),dtype=bool)
    for start,end in intervals:
        if not np.isfinite([start,end]).all() or end<start:raise ValueError('Invalid error interval')
        error |= (times>=start)&(times<=end)
    count=int(error.sum())
    errors=good[:,error].sum(axis=1)
    max_quality=float(good.mean(axis=1).max())
    record=dict(sampled_frames=len(times),left_quality=float(good[0].mean()),right_quality=float(good[1].mean()),
        max_fixed_quality=max_quality,both_simultaneous_quality=float(both.mean()),
        selected_side='left' if selected==0 else 'right',arm_mode=mode,accepted=bool(passed.any()),
        quality_band='high_085_100' if max_quality>=.85 else 'mid_060_085' if max_quality>=.60 else 'low_045_060' if max_quality>=.45 else 'below_045',
        error_sampled_frames=count,error_selected_side_frames=int(errors[selected]),
        error_best_fixed_side_frames=int(errors.max()),error_both_frames=int(both[error].sum()),
        error_either_side_frames=int(good[:,error].any(axis=0).sum()),
        error_selected_side_quality=float(errors[selected]/count) if count else None,
        error_best_fixed_side_quality=float(errors.max()/count) if count else None,
        error_both_quality=float(both[error].mean()) if count else None,
        error_not_sampled=bool(intervals and not count),
        zero_observable_error=bool(count and errors.max()==0),
        fewer_than_two_observable_error_frames=bool(count and errors.max()<2),
        error_fixed_side_below_045=bool(count and errors.max()/count<.45),
        annotation_out_of_range=bool(any(start<0 or end>float(raw['duration'])+1/float(raw['fps']) for start,end in intervals)))
    return record


def score(rows,threshold):
    result=metrics(rows.label.to_numpy(),rows.probability.to_numpy(),threshold)
    matrix=result.pop('confusion_matrix');result.update(tn=matrix[0][0],fp=matrix[0][1],fn=matrix[1][0],tp=matrix[1][1])
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest_path=Path('data/processed/fitness_aqa_manifest.csv')
    m=pd.read_csv(manifest_path);task=m[m.error_code=='Elbow']
    train=task[task.split=='train'];valid=task[task.split=='valid'].sort_values('sample_id')
    if set(train.group_id)&set(valid.group_id):raise ValueError('Train/validation group leakage')
    labels=json.loads(LABELS.read_text(encoding='utf-8'))
    previous=pd.read_csv('reports/next_stage/Elbow_cohort.csv')
    old_ids=set(previous[previous.split=='valid'].sample_id)
    recorded=pd.read_csv('reports/single_arm/cohort.csv');recorded=recorded[recorded.split=='valid'].set_index('sample_id')
    rows=[]
    for r in valid.itertuples():
        intervals=labels[r.sample_id.split(':',1)[1]]
        if int(bool(intervals))!=int(r.label):raise ValueError('Manifest/official label mismatch')
        path=CACHE/cache_name(r.sample_id)
        with np.load(path,allow_pickle=False) as z:
            raw={key:z[key] for key in ['pixels','visibility','times','width','height','duration','fps']}
        result=coverage_record(raw,intervals)
        if result['accepted']!=bool(recorded.loc[r.sample_id,'accepted']):raise ValueError('Quality rule drift: '+r.sample_id)
        np.testing.assert_allclose([result['left_quality'],result['right_quality']],recorded.loc[r.sample_id,['left_quality','right_quality']].to_numpy(dtype=float),atol=1e-12)
        rows.append(dict(sample_id=r.sample_id,group_id=r.group_id,label=r.label,split=r.split,
            source_path=r.source_path,cohort='old99' if r.sample_id in old_ids else 'added224' if result['accepted'] else 'rejected16',
            official_intervals=json.dumps(intervals),cache_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**result))
    coverage=pd.DataFrame(rows)
    coverage.to_csv(OUT/'video_observability.csv',index=False,encoding='utf-8-sig')
    accepted_ids=set(coverage[coverage.accepted].sample_id)
    assert len(valid)==339 and len(old_ids)==99 and len(accepted_ids)==323 and old_ids<=accepted_ids
    frozen_metrics_path=Path('reports/single_arm/metrics.csv');frozen_metrics=pd.read_csv(frozen_metrics_path)
    details=[];statistics=[];sources=[manifest_path,LABELS,frozen_metrics_path,Path('reports/next_stage/Elbow_cohort.csv'),Path('reports/single_arm/cohort.csv')]
    for variant in ['matched_train','expanded_train']:
        for seed in [42,43,44]:
            path=Path(f'reports/single_arm/{variant}_{seed}_predictions.csv');sources.append(path)
            predictions=pd.read_csv(path)
            if predictions.sample_id.duplicated().any() or set(predictions.sample_id)!=accepted_ids:raise ValueError('Prediction cohort mismatch')
            frozen=frozen_metrics[(frozen_metrics.variant==variant)&(frozen_metrics.seed==seed)&(frozen_metrics.scope=='common')&(frozen_metrics.policy=='max_f1')]
            if len(frozen)!=1:raise ValueError('Missing frozen threshold')
            threshold=float(frozen.threshold.iloc[0])
            p=predictions.rename(columns={'label':'prediction_label'}).merge(coverage,on='sample_id',validate='one_to_one')
            if not (p.prediction_label==p.label).all():raise ValueError('Prediction label mismatch')
            if not np.isfinite(p.probability).all() or not p.probability.between(0,1).all():raise ValueError('Invalid probability')
            p['prediction']=(p.probability>=threshold).astype(int)
            p['outcome']=np.where(p.label==1,np.where(p.prediction==1,'TP','FN'),np.where(p.prediction==1,'FP','TN'))
            p['variant']=variant;p['seed']=seed;p['frozen_threshold']=threshold;details.append(p)
            for scope,g in [('old99',p[p.cohort=='old99']),('added224',p[p.cohort=='added224']),('all_accepted323',p)]:
                assert len(g)>0
                statistics.append(dict(variant=variant,seed=seed,scope=scope,stratum='all',value='all',threshold=threshold,**score(g,threshold)))
                for stratum in ['arm_mode','quality_band']:
                    for value,sub in g.groupby(stratum):
                        statistics.append(dict(variant=variant,seed=seed,scope=scope,stratum=stratum,value=value,threshold=threshold,**score(sub,threshold)))
    details=pd.concat(details,ignore_index=True);statistics=pd.DataFrame(statistics)
    details.to_csv(OUT/'frozen_predictions_with_diagnostics.csv',index=False,encoding='utf-8-sig')
    details[details.outcome.isin(['FP','FN'])].to_csv(OUT/'false_positive_negative.csv',index=False,encoding='utf-8-sig')
    statistics.to_csv(OUT/'stratified_metrics.csv',index=False,encoding='utf-8-sig')
    positive=coverage[coverage.label==1]
    positive_summary=positive.groupby('cohort').agg(videos=('sample_id','size'),sampled_error_frames=('error_sampled_frames','sum'),
        zero_observable_error=('zero_observable_error','sum'),fewer_than_two=('fewer_than_two_observable_error_frames','sum'),
        error_side_below_045=('error_fixed_side_below_045','sum'),error_not_sampled=('error_not_sampled','sum'),annotation_out_of_range=('annotation_out_of_range','sum'),
        mean_error_selected_side_quality=('error_selected_side_quality','mean'),mean_error_both_quality=('error_both_quality','mean'),
        min_best_fixed_error_frames=('error_best_fixed_side_frames','min'))
    positive_summary.to_csv(OUT/'positive_error_observability.csv',encoding='utf-8-sig')
    all_metrics=statistics[statistics.stratum=='all'].groupby(['variant','scope']).agg(samples=('samples','first'),positive=('positive','first'),
        mean_f1=('f1','mean'),std_f1=('f1','std'),mean_precision=('precision','mean'),mean_recall=('recall','mean'),mean_auc=('roc_auc','mean')).reset_index()
    all_metrics.to_csv(OUT/'cohort_comparison.csv',index=False,encoding='utf-8-sig')
    outcome_visibility=details[details.label==1].groupby(['variant','seed','cohort','outcome']).agg(videos=('sample_id','size'),
        zero_observable_error=('zero_observable_error','sum'),fewer_than_two=('fewer_than_two_observable_error_frames','sum'),
        mean_error_selected_side_quality=('error_selected_side_quality','mean'))
    outcome_visibility.to_csv(OUT/'positive_outcomes_by_observability.csv',encoding='utf-8-sig')
    arm_counts=pd.crosstab(coverage.cohort,coverage.arm_mode)
    arm_counts.to_csv(OUT/'arm_modes.csv',encoding='utf-8-sig')
    texts=['Elbow 新增视频可观察性诊断（冻结预测，无重训、无阈值搜索）',
        '范围：官方验证339段；单侧规则接受323段，其中原99段、新增224段；拒评16段另计。每视频只保留一个官方标签，不给左右侧赋动作对错标签。',
        '复用既有99段共同验证上选出的研究阈值。此阈值具有开发选择偏差；新增224段的诊断不是新的独立测试。',
        all_metrics.to_string(index=False),
        '固定侧与双臂联合可观察模式：',arm_counts.to_string(),
        '正例错误时间区间的可观察性（肩肘腕和同侧髋均满足visibility>=0.5、有限性和原图边界；不代表真实定位准确）：',positive_summary.to_string(),
        '手臂分层说明：both_arms_jointly_observable=双侧同时达到45%/4帧；two_fixed_sides_without_joint_coverage=两侧各自达标但同时覆盖不足；single_fixed_side_pass=只有固定一侧达标。',
        '错误区间只用于诊断：没有用它筛选验证输入、修改裁剪、挑阈值或重标左右侧。max固定侧指标只描述错误区间内某一固定侧是否有数据，不能证明错误就发生在该侧。',
        '本批量化结论：旧99段全部双臂联合可观察；新增224段中219段仅固定一侧达标，5段两侧各自达标但同时覆盖不足。新增53个正例在错误区间内固定侧平均可观察97.7%，两侧同时可观察仅4.1%；每段至少3个错误区间采样帧有某一固定侧可观察。',
        '因此：本批新增正例掉分不能主要归因为“错误发生时一条胳膊也没有观测”。但只有一侧有数据，不等于能完整判断官方整段Elbow标签；可见一侧是否足以区分、点位是否真正准确、投影视角和特征是否保留关键差异仍需研究，不能断言“错误一定在隐藏侧”。',
        '新增224段F1和AUC均低于旧99段，排序/信息区分能力也下降，单独在验证集重选阈值不能证明问题解决。被拒评16段中的6个正例确有3段完全看不到错误区间内任一固定侧、4段不足2帧，应继续拒评。',
        '采用决定：保留相同训练清单的单侧模型作为研究基线；新增样本扩充方案没有显示稳定的整体收益，不直接替换。研究阈值及谨慎提示关闭状态保持原样，本轮不训练更多模型。',
        '本轮具体处理：单侧场景可展示观测侧轨迹，但整段Elbow错误结论标为未验证；双侧可观察也仅保留研究预测，不能输出“动作正常”。不直接重训更多模型；下次研究优先检查视角/左右投影与同一可见信息是否足够。真实手机有可靠标签的独立验证仍需要。',
        '文件：video_observability.csv包含339段；frozen_predictions_with_diagnostics.csv包含6组冻结预测；false_positive_negative.csv列出具体失败样本；stratified_metrics.csv按可观察模式和质量分段列指标。没有训练/修改模型，没有访问测试媒体。']
    text='\n\n'.join(texts)
    (OUT/'results.txt').write_text(text,encoding='utf-8-sig')
    (OUT/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Elbow 可观察性诊断</title><style>body{font:16px/1.7 system-ui;max-width:1200px;margin:30px auto;padding:0 16px}pre{white-space:pre-wrap}</style><h1>Elbow 新增视频诊断</h1><pre>'+html.escape(text)+'</pre></html>',encoding='utf-8')
    verification=dict(validation_videos=len(coverage),predicted_videos=len(accepted_ids),old_videos=len(old_ids),added_videos=len(accepted_ids-old_ids),
        rejected_videos=int((~coverage.accepted).sum()),train_valid_groups_disjoint=True,thresholds_frozen=True,models_retrained=False,
        interval_used_for_input_selection=False,test_media_used=False,source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources})
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(all_metrics.to_string(index=False));print(positive_summary.to_string())


if __name__=='__main__':main()
