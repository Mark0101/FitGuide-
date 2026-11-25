"""Readable summary of the two-label RF improvement experiment."""
from pathlib import Path
import json,html
import pandas as pd
from .train_baseline import metrics

OUT=Path('reports/rf_v2')

def main():
 m=pd.read_csv(OUT/'metrics.csv')
 common=m[(m.scope=='common')&(m.policy=='max_f1')]
 table=common.groupby(['error_code','stage']).agg(mean_f1=('f1','mean'),std_f1=('f1','std'),accepted=('accepted','first')).reset_index()
 table.to_csv(OUT/'comparison.csv',index=False,encoding='utf-8-sig')
 added=[]
 for code in ['KIE','Elbow']:
  old=pd.read_csv(OUT/f'{code}_A_42_predictions.csv');old_ids=set(old.sample_id)
  for stage in 'BCD':
   pred=pd.read_csv(OUT/f'{code}_{stage}_42_predictions.csv')
   new=pred[~pred.sample_id.isin(old_ids)]
   if len(new):
    cut=float(m[(m.error_code==code)&(m.stage==stage)&(m.seed==42)&(m.policy=='max_f1')].threshold.iloc[0])
    added.append(dict(error_code=code,stage=stage,**metrics(new.label.to_numpy(),new.probability.to_numpy(),cut)))
 pd.DataFrame(added,columns=['error_code','stage','samples','positive','precision','recall','f1']).to_csv(OUT/'newly_accepted.csv',index=False,encoding='utf-8-sig')
 search=pd.read_csv(OUT/'parameter_search.csv')
 fixed=search[search.depth.isna() & (search.leaf==2)][['error_code','stage','samples','precision','recall','f1']]
 fixed.to_csv(OUT/'fixed_parameter_ablation.csv',index=False,encoding='utf-8-sig')
 review=pd.read_csv('reports/kie_elbow_diagnosis/reviewed_40.csv')
 for code in ['KIE','Elbow']:
  for stage in 'ABCD':
   pred=pd.read_csv(OUT/f'{code}_{stage}_42_predictions.csv').set_index('sample_id')
   mask=review.error_code==code
   review.loc[mask,stage+'_score']=review.loc[mask,'sample_id'].map(pred.probability)
   review.loc[mask,stage+'_status']=review.loc[mask,'sample_id'].map(lambda sid:'accepted' if sid in pred.index else 'insufficient_pose')
 review.to_csv(OUT/'reviewed_40_v2.csv',index=False,encoding='utf-8-sig')
 lines=['KIE／Elbow 随机森林改善实验（仅训练／验证集）',
 'A：原基线；B：缺失及归一化处理修正（速度按实际秒计算）；C：B加任务特征；D：C加1秒局部窗口。',
 '固定参数步骤对照（种子42，树深不限、最小叶节点2，同一阈值流程）：',fixed.to_string(index=False),'',
 '以下多种子成绩包含参数选择，不能单独归因于某项特征改动。',
 '主对比使用四个方案共同可评价的验证视频。所有方案采用同样的验证集阈值选择网格，F1阈值在共同验证集上选择；不与旧阈值0.5分数直接比较。',
 'B/C/D先以种子42选择树深度与叶节点参数，再固定配置复验42/43/44；A的42直接复用原预测，43/44按原RF参数重训。',
 '这是已使用的验证集上的开发实验，包含参数及阈值选择，分数有乐观偏差；三个随机种子不是三个独立数据集，不能视为独立泛化证明。',
 '本轮没有新增可评价视频：KIE接受数从134降至133，Elbow从104降至99；更严格的基准检查没有解决覆盖率问题。',
 '主模型没有使用人工裁剪。窗口训练每个视频的总样本权重相等，避免长视频的重复窗口支配训练；原有视频划分继承到全部窗口。',
 '窗口只有训练时才读取错误区间；验证完整滑窗，不使用区间选输入或过滤。缺失统计在训练集拟合填补器；视频分数取可用窗口最大值。',
 '保留原来双腿/双臂的要求，不开放Elbow单侧模式。无可靠窗口时拒评，未检出错误不表示动作正确。','',table.to_string(index=False),'']
 for code in ['KIE','Elbow']:
  g=table[table.error_code==code];base=float(g[g.stage=='A'].mean_f1.iloc[0]);best=g[g.stage!='A'].sort_values('mean_f1',ascending=False).iloc[0]
  new=common[(common.error_code==code)&(common.stage==best.stage)].set_index('seed').f1
  old=common[(common.error_code==code)&(common.stage=='A')].set_index('seed').f1
  wins=int((new-old>0).sum());delta=float(best.mean_f1-base)
  lines.append(f'{code}：最佳步骤{best.stage}，平均F1变化{delta:+.3f}，三个种子中{wins}次提升；研究筛选线（平均至少+0.03且至少2次提升）'+('通过。' if delta>=.03 and wins>=2 else '未通过。'))
  c=m[(m.error_code==code)&(m.stage==best.stage)&(m.scope=='common')&(m.policy=='cautious')]
  for r in c.itertuples():
   lines.append(f'  种子{r.seed} 谨慎阈值{r.threshold:.2f}：precision={r.precision:.3f}, recall={r.recall:.3f}；'+('未找到满足目标的阈值，自动提示关闭。' if r.threshold>1 else '仅在验证集满足目标，尚不能上线。'))
 lines+=['','人工ROI受控实验（未进入任何模型成绩）：',
 'squat:47808_1：96张采样图均跟随中央运动者，腿部可见帧比例0.688，原先跟到右侧保护者。',
 'squat:33028_2：骨架回到前景运动者，但仍有遮挡，腿部质量0.427，未达到0.45的分类要求；不能算作可评价成功。',
 'squat:48046_2：仍有遮挡与漏检，检出帧比例0.75，双腿质量0，验收失败，继续标记不可靠。',
 '这些是全段均匀采样骨架审阅结果，提供完整采样视频供复核；尚未完成真实用户自动选人。',
 '', '样本保留情况（seed42，all_accepted；requested为所有验证视频）：',
 m[(m.seed==42)&(m.scope=='all_accepted')&(m.policy=='max_f1')][['error_code','stage','accepted','requested','positive','precision','recall','f1']].to_string(index=False),
 '', '训练样本保留情况（D中一个视频可有多个窗口）：',pd.read_csv(OUT/'training_cohorts.csv').to_string(index=False),
 '', '训练拟合分数见metrics.csv的training_supervised_only。D仅包含有监督的训练窗口，与完整视频的验证分数不直接等价。',
 '', '下一步：只有通过研究筛选线的步骤才作为后续模型候选；未通过的步骤保留失败记录。首先复核新增拒评及误报，再决定时序对比。',
 '本轮未访问测试视频、未修改官方标签、未接入小程序，也未使用付费算力。原rf_v1模型和报告保留。']
 text='\n'.join(lines);(OUT/'results.txt').write_text(text,encoding='utf-8-sig')
 page=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>RF改善报告</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:0 16px}pre{white-space:pre-wrap}video,img{max-width:100%;max-height:720px}</style><pre>'+html.escape(text)+'</pre>']
 for sid in ['squat_47808_1','squat_33028_2','squat_48046_2']:
  page.append(f'<h2>{sid}</h2><video controls preload="none" src="roi/{sid}.mp4"></video><p><a href="roi/{sid}.jpg">查看全段采样骨架图</a></p>')
 page.append('</html>');(OUT/'report.html').write_text('\n'.join(page),encoding='utf-8')
 print(text)

if __name__=='__main__':main()
