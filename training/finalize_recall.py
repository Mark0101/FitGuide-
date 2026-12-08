"""Summarize completed experiments and prepare blinded existing-data review."""
import html
import json
from pathlib import Path

import pandas as pd

from .improve_recall import OUT, MODELS, old, write_json, digest


def main():
    reports = json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    catalog = json.loads((MODELS/'catalog.json').read_text(encoding='utf-8'))
    if len(catalog) != 3:
        raise ValueError('All three tasks must finish before finalizing')
    assert all(not r['smoke'] and not r['test_used'] for r in reports)
    partitions = pd.read_csv(OUT/'partitions.csv')
    lookup = partitions.set_index('sample_id')
    lines = ['召回率改进 v2：训练与复核结果', '开发门槛：精确率≥85%、召回率≥70%。配置仅按开发集选，阈值仅按校准集选。', '图片任务不代表整段视频；拒绝样本仍计入全量召回分母。所有新候选未启用小程序提示，最终测试和独立视频验收尚未执行。', '']
    frozen = [dict(**item,sha256=digest(Path(item['model'])),final_test_used=False) for item in catalog]
    write_json(OUT/'frozen_candidates.json',frozen)
    for item in catalog:
        lines.append(f"开发集选定候选：{item['code']} {item['recipe']} seed42；双指标通过{item['qualified_seeds']}/{item['evaluated_seeds']}次。")
    lines.extend(['','以下保留全部对照与复核结果：'])
    for r in reports:
        v = r['validation']; lines.append(f"{r['code']} {r['recipe']} seed{r['seed']}：P={v['precision']:.1%} R={v['recall']:.1%} AP={v['ap']:.3f}，全量门槛通过={r['target_met']}，N={v['samples']}，拒绝={v['rejected_samples']}"+('；校准集没有合格阈值，提示关闭，此处P/R=0不等于模型全错。' if r['threshold_score'] is None else ''))
        if 'supported_only' in v:
            s = v['supported_only']; passed = r['threshold_score'] is not None and s['precision'] >= .85 and s['recall'] >= .7
            lines.append(f"  可分析子集：N={s['samples']} P={s['precision']:.1%} R={s['recall']:.1%} 子集双指标通过={passed}。请与全量覆盖一并解读。")
    blind, keys = [], []
    for item in catalog:
        task_reports = [r for r in reports if r['code'] == item['code']]
        if any(r['target_met'] for r in task_reports):
            continue
        key = f"{item['code']}_{item['recipe']}_42"
        rows = pd.read_csv(OUT/f'{key}_development.csv')
        if item['code'] == 'Knees':
            rows = rows[rows.input_supported]
        # Development only; class information is kept in a separate private key.
        chosen = pd.concat([rows[rows.outcome == kind].drop_duplicates('source_group').head(4) for kind in ['false_negative','false_positive']]).drop_duplicates('source_group')
        rest = rows[~rows.source_group.isin(chosen.source_group)].drop_duplicates('source_group')
        chosen = pd.concat([chosen,rest.sample(min(10-len(chosen),len(rest)),random_state=42)]).sample(frac=1,random_state=42)
        for r in chosen.itertuples():
            assert lookup.loc[r.sample_id,'partition'] == 'development'
            assert lookup.loc[r.sample_id,'split'] != 'test'
            case = dict(case_id=f'recall_v2_{len(blind)+1:02}',error_code=item['code'],sample_id=r.sample_id,source_path=r.source_path,review_label=None,notes='')
            blind.append(case); keys.append(dict(case_id=case['case_id'],label=int(r.label),prediction=int(r.prediction),outcome=r.outcome))
    write_json(OUT/'blind_action_review.json',blind)
    write_json(OUT/'review_key_private.json',keys)
    cards = []
    for c in blind:
        source = (old.ROOT/c['source_path']).resolve().as_uri()
        media = f'<video controls preload="metadata" src="{html.escape(source)}"></video>' if c['error_code'] == 'Knees' else f'<img alt="{c["error_code"]}待复核样本" loading="lazy" src="{html.escape(source)}">'
        cards.append(f'<section><h3>{c["case_id"]} · {c["error_code"]}</h3>{media}<p>只评价此类错误，不能判断则选“不确定”。</p><select aria-label="{c["case_id"]}的错误标签" data-id="{c["case_id"]}"><option value="">未复核</option><option value="0">没有此错误</option><option value="1">有此错误</option><option value="uncertain">不确定</option></select><input aria-label="{c["case_id"]}的复核理由" data-notes="{c["case_id"]}" placeholder="判定理由／错误大致时间"></section>')
    script = '''<script>const rows=DATA;function save(){for(const r of rows){const v=document.querySelector('[data-id="'+r.case_id+'"]').value;r.review_label=v===''?null:v==='uncertain'?v:Number(v);r.notes=document.querySelector('[data-notes="'+r.case_id+'"]').value;}const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(rows,null,2)],{type:'application/json'}));a.download='recall_v2_action_review.json';a.click();}</script>'''.replace('DATA',json.dumps(blind).replace('<','\\u003c'))
    (OUT/'blind_action_review.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px/1.6 system-ui;max-width:1000px;margin:auto}section{border:1px solid #ccc;margin:20px 0;padding:12px}img,video{max-width:600px;max-height:480px}input{width:55%;margin:10px}</style><h1>现有动作标签盲审</h1><p>不含测试媒体，不展示原标签和模型预测，不标关键点。SS为浅蹲，TorsoAngle为划船躯干角度，Knees为推举屈膝借力；不确定时保留不确定，不能仅凭与模型不一致修改标签。页面只在本机读取原始媒体。</p><p>本页是误报、漏报的定向抽样，不能据此估计整个数据集的错标率。</p><button onclick="save()">导出复核JSON</button>'+''.join(cards)+script,encoding='utf-8')
    lines.extend(['',f'已准备{len(blind)}条现有开发样本供动作标签盲审，不需新增视频或标关键点。原标签与模型预测在单独的review_key_private.json，请盲审时不要打开。', '尚未获得人工复核，不自动修改任何原标签。'])
    text = '\n'.join(lines)
    (OUT/'results.txt').write_text(text,encoding='utf-8-sig')
    (OUT/'report.html').write_text('<meta charset="utf-8"><style>body{max-width:1150px;margin:30px auto;font:16px/1.8 system-ui}pre{white-space:pre-wrap}</style><pre>'+html.escape(text)+'</pre>',encoding='utf-8')
    print(text)


if __name__ == '__main__': main()
