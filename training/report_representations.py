"""Summarize matched development experiments and explicitly pending human evaluation."""
from pathlib import Path
import json,html
import numpy as np,pandas as pd

OUT=Path('reports/next_stage')

def main():
 frames=[]
 old=pd.read_csv('reports/rf_v2/metrics.csv');old=old[(old.stage=='C')&(old.scope=='common')].copy();old.rename(columns={'error_code':'code'},inplace=True);old['method']='RF_v2_C';frames.append(old)
 for name in ['lstm','rgb']:frames.append(pd.read_csv(OUT/f'{name}_metrics.csv'))
 metrics=pd.concat(frames,ignore_index=True);metrics.to_csv(OUT/'matched_metrics.csv',index=False,encoding='utf-8-sig')
 table=metrics[metrics.policy=='max_f1'].groupby(['code','method']).agg(f1_mean=('f1','mean'),f1_std=('f1','std'),videos=('samples','first')).reset_index()
 table.to_csv(OUT/'comparison.csv',index=False,encoding='utf-8-sig')
 pending={'coordinate_accuracy':'waiting_for_human_reference_annotations','identity_accuracy':'waiting_for_human_identity_review','manual_roi_experiment':'waiting_for_reviewed_subject_boxes','full_image_outputs':'Full and Heavy each 24 clips completed'}
 (OUT/'pending_review.json').write_text(json.dumps(pending,indent=2),encoding='utf-8')
 lines=['下一轮对照：关键点可靠性、骨架时序与原始图像信息',
 '完成：24段/72帧原图复核页面；Full和Heavy各24段全图输出；六次LSTM训练；六次冻结ResNet18+逻辑回归训练；官方Elbow判据核实。',
 '待你们复核：人工坐标、人体框和模型是否跟对人。人工复核前，不计算也不宣称关键点准确率；人工ROI对照也尚未执行。',
 '', '同一批视频、同一验证阈值流程的对照：',table.to_string(index=False),
 '', '这些是已多次使用的验证集上的开发结果：早停、参数和阈值都使用验证集，分数有乐观偏差；不是独立测试成绩。',
 '对照训练视频为KIE 554段(100正例)、Elbow 430段(130正例)；验证视频分别133段、99段，各24正例。没有让RGB使用更多可读视频来改变比较范围。',
 'RF为上一轮最佳C方案。LSTM使用相同姿态序列与缺失掩码，标准化仅拟合训练集；RGB冻结ImageNet ResNet18，32帧均匀抽样，等比例补边到224，mean+max汇总后训练线性分类器。',
 'RGB线性求解器的三个种子可能得到相同结果，这不代表三份独立验证；本次没有微调整个CNN。',
 '', '谨慎提示（验证精确率至少80%且至少5次正向预测）：']
 for code in ['KIE','Elbow']:
  for method in ['RF_v2_C','lstm','rgb']:
   g=metrics[(metrics.code==code)&(metrics.method==method)&(metrics.policy=='cautious')]
   enabled=int((g.threshold<=1).sum());lines.append(f'{code}/{method}：{enabled}/3个种子找到满足条件的阈值。')
 lines+=['', '如何理解：',
 '更换LSTM没有自动补回关键点误差或丢失的外观信息；如果其成绩较差，只能说明这次小模型与配置没有带来收益。',
 '冻结通用ImageNet特征表现也不等于RGB路线没有潜力；主体过小、视角、背景依赖和缺少针对任务的训练仍可能限制它。不能据此排除任务微调或更合适的局部图像特征。',
 '现阶段先完成参考点与身份复核，检查Full/Heavy的实际坐标误差；再决定是否扩大提取或做针对性的图像微调，暂停盲目全量调参。',
 '', '新核实的官方定义：',
 '作者补充材料第2页Table 1：Elbow关注肘相对手腕的排列，错误示例为肘外偏或内收；不是只看肘是否伸直或左右是否同步。',
 '官方材料：references/supplementary_material_0.pdf；来源和ZIP校验信息见references/source.json。',
 '', '人工操作：',
 '1. 打开 reference/review.html，逐帧画运动者范围，并复核8个关节；不可见点标遮挡/出画/无法确定，不能猜坐标。可加载旧模型初标，但初标可能跟错人。',
 '2. 每帧确认后勾选“我已逐点复核”，可分批导出保存进度；最终将reference_annotations.json放进reference目录。',
 '3. 打开 reference/identity_review.html，判断Full/Heavy是否跟对运动者，导出reference_identity.json。',
 '4. 复核文件齐全后，按run_commands.txt继续ROI对照和准确率计算。参考集只检查抽帧的二维位置，不证明整段视频或三维深度可靠。',
 '', '本轮使用本机CPU和官方预训练权重，没有购买算力；未访问测试视频，未修改原RF模型或小程序接口。']
 text='\n'.join(lines);(OUT/'results.txt').write_text(text,encoding='utf-8-sig')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for ax,code in zip(axes,['KIE','Elbow']):
  g=table[table.code==code].set_index('method').loc[['RF_v2_C','lstm','rgb']]
  ax.bar(['RF v2','Pose LSTM','Frozen RGB'],g.f1_mean,yerr=g.f1_std,capsize=4);ax.set(title=code,ylabel='Validation F1, selected thresholds',ylim=(0,1))
 fig.suptitle('Matched development comparison; not an independent test');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
 page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>下一轮实验报告</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;padding:0 16px}pre{white-space:pre-wrap}img{max-width:100%}a{margin-right:16px}</style><h1>对照实验与待复核事项</h1><p><a href="reference/review.html">开始点位复核</a><a href="reference/identity_review.html">开始选人复核</a><a href="references/supplementary_material_0.pdf">作者补充材料</a></p><img src="comparison.png"><pre>'+html.escape(text)+'</pre></html>'
 (OUT/'report.html').write_text(page,encoding='utf-8');print(table.to_string(index=False))

if __name__=='__main__':main()
