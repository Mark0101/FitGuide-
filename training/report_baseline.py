"""Render the locked random-forest results as CSV and a readable Chinese report."""
import argparse
import json
from pathlib import Path
import pandas as pd


def render(model_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = json.loads((Path(model_dir)/'report.json').read_text(encoding='utf-8'))
    rows = []
    for task in report['tasks']:
        for split in ('train','valid','test'):
            metrics = task['metrics'].get(split, {})
            if 'random_forest' not in metrics:
                continue
            baseline, cautious = metrics['random_forest'], metrics['cautious_feedback']
            total = task['samples_requested'][split]
            rows.append(dict(exercise=task['exercise'], error_code=task['error_code'],
                source_type='/'.join(task['source_type']), split=split, requested=total,
                accepted=baseline['samples'], rejected=total-baseline['samples'],
                acceptance_rate=baseline['samples']/total if total else 0,
                positive=baseline['positive'], precision=baseline['precision'], recall=baseline['recall'],
                f1=baseline['f1'], majority_f1=metrics['majority_baseline']['f1'],
                balanced_accuracy=baseline['balanced_accuracy'],
                threshold=task['threshold'], cautious_precision=cautious['precision'],
                cautious_recall=cautious['recall'], cautious_f1=cautious['f1'],
                cautious_enabled=task['cautious_feedback_enabled']))
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir/'metrics.csv', index=False, encoding='utf-8-sig')
    manifest = pd.read_csv(Path(model_dir)/'split_manifest.csv')
    review = []
    for task in report['tasks']:
        stem = task['exercise']+'_'+task['error_code'].lower()
        predictions = pd.read_csv(Path(model_dir)/(stem+'_predictions.csv'))
        source = manifest[(manifest.exercise == task['exercise']) &
                          (manifest.error_code == task['error_code'])][['sample_id','source_path','source_type']]
        for label, prediction, kind in [(0,1,'false_positive'), (1,0,'false_negative')]:
            examples = predictions[(predictions.split == 'test') & (predictions.label == label) &
                                   (predictions.prediction == prediction)].head(10).copy()
            examples['error_code'], examples['review_reason'] = task['error_code'], kind
            review.append(examples.merge(source, on='sample_id', validate='one_to_one'))
    if review:
        pd.concat(review).to_csv(output_dir/'review_samples.csv', index=False, encoding='utf-8-sig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    test_rows = frame[frame['split'] == 'test']
    if len(test_rows):
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        labels = test_rows['exercise'] + '/' + test_rows['error_code']
        axes[0].bar(labels, test_rows['f1'], label='RF F1 (threshold 0.5)')
        axes[0].plot(labels, test_rows['majority_f1'], 'o', color='black', label='Majority baseline F1')
        axes[0].set(ylabel='F1 on accepted samples', ylim=(0, 1))
        axes[0].legend()
        axes[1].bar(labels, test_rows['acceptance_rate'], color='#28a085')
        axes[1].set(ylabel='Fraction accepted for assessment', ylim=(0, 1))
        axes[1].tick_params(axis='x', labelrotation=30)
        fig.suptitle('Fitness-AQA: first locked test evaluation')
        fig.tight_layout()
        fig.savefig(output_dir/'test_results.png', dpi=160)
        plt.close(fig)
    lines = ['FitGuide / Fitness-AQA 第一轮真实随机森林基线',
        '使用官方划分；每类独立训练300棵树。测试集未用于阈值选择。',
        '默认阈值0.5用于基线比较；谨慎阈值只由验证集选择，目标精确率至少80%、至少5次正向预测，再最大化F0.5。',
        '目标无法满足时关闭该类自动错误提示。验证目标不保证测试集或真实用户达到同样水平。',
        '关节可见帧比例低于45%及提取失败的样本拒评。下面的分类分数只对接受评价的样本计算，必须同时看接受率。',
        '精确率：提示有错时实际有错的比例；召回率：有错样本中检出的比例；F1：二者的折中。',
        '图片任务 Lumbar/TorsoAngle/SS 的成绩不能当作上传视频评价成绩。',
        '视频任务是整段是否出现该错误，不定位错误时刻，不是全面动作评分。',
        '未证实跨受试者独立；单目估计没有腰椎关节，Lumbar等细微错误可能受姿态特征限制。', '']
    names = {'KIE':'膝内扣','KFE':'膝前移标签','SS':'浅蹲', 'Lumbar':'下背姿态标签',
             'TorsoAngle':'躯干角度标签','Elbow':'肘部标签','Knees':'屈膝标签'}
    for task in report['tasks']:
        lines.append(task['exercise_name']+' / '+task['error_code']+'（'+names[task['error_code']]+'）')
        test = task['metrics'].get('test',{})
        if 'random_forest' not in test:
            lines.append('测试集没有可评价样本。'); continue
        m, c = test['random_forest'], test['cautious_feedback']
        total = task['samples_requested']['test']
        lines.append(f"输入类型：{task['source_type']}；测试接受 {m['samples']}/{total}（{m['samples']/total:.1%}）；接受的有错样本 {m['positive']}。")
        lines.append(f"阈值0.5：精确率 {m['precision']:.3f}，召回率 {m['recall']:.3f}，F1 {m['f1']:.3f}；多数类基线F1 {test['majority_baseline']['f1']:.3f}。")
        if m['f1'] <= test['majority_baseline']['f1']+.03:
            lines.append('当前F1相对多数类基线提升不超过0.03，尚不能据此证明模型具有实用区分能力。')
        lines.append(f"混淆矩阵 [[TN,FP],[FN,TP]]：{m['confusion_matrix']}")
        if task['cautious_feedback_enabled']:
            lines.append(f"谨慎阈值 {task['threshold']:.2f}：测试精确率 {c['precision']:.3f}，召回率 {c['recall']:.3f}；仍需独立手机视频验证后才接入。")
            if c['precision'] < .8:
                lines.append('验证集选出的阈值在测试集未达到80%精确率目标；该类提示暂不建议用于演示。')
        else:
            lines.append('验证集未找到满足条件的谨慎阈值：暂不开放自动错误提示。')
        lines.append('')
    lines += ['下一步：检查每类误报/漏报与拒评样本；只在验证集开展改进，保留本轮测试记录。',
              '优先比较四个视频任务的时序模型。划船和浅蹲需独立视频标注验证，才可做视频级反馈。',
              '模型、每样本预测、拒评名单与完整混淆矩阵见 models/rf_v1。']
    (output_dir/'results.txt').write_text('\n'.join(lines), encoding='utf-8-sig')
    return frame

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model-dir',required=True)
    p.add_argument('--output-dir',required=True)
    a=p.parse_args()
    print(render(a.model_dir,a.output_dir).query("split == 'test'").to_string(index=False))
