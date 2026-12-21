"""Build one additional temporal-supervision run, reusing the completed 160 control."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import torch

from . import train_md_m2 as m2
from .prepare_md_resolution import notebook as resolution_notebook
from .train_md_temporal import PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
FILES = ('train_md_temporal.py','train_md_resolution.py','train_md_m2.py','train_md.py','md_data.py','train_kfe_video.py')


def notebook(code_sha, reference_sha):
    book = resolution_notebook(code_sha, reference_sha)
    cells = book['cells']
    codes = [c for c in cells if c['cell_type'] == 'code']
    texts = [c for c in cells if c['cell_type'] == 'markdown']
    def set_text(cell, source): cell['source'] = source.splitlines(keepends=True)
    set_text(texts[0], '''# M4：整段视频＋短片段辅助监督

新上传 `KFE_MD_Temporal_Code.zip` 和本Notebook。只新训练一组，复用上一轮160组作为整段视频对照。新组从同一份M1第16轮编码器重新开始，保持160像素、32帧、batch 5、20轮和原训练设置。

损失固定为整段视频损失＋0.5×短片段损失。短片段仅从fit读取错误时间标注；校准和验证仍用完整视频。辅助前向不额外更新BN统计，每批只更新一次优化器。正式test不参与。
''')
    set_text(texts[1], '## 1. 查找上传文件并复用旧数据\n本节实时显示查找、校验和解压进度。优先读取已有目录，缺少文件时才恢复旧包。')
    original = ''.join(codes[0]['source'])
    helpers = original.split("print('[1/4]")[0].replace("PROJECT=BASE/'fitguide_md_resolution'", "PROJECT=BASE/'fitguide_md_temporal'")
    boot = '''print('[1/4] 准备辅助监督代码',flush=True)
unpack('KFE_MD_Temporal_Code.zip',PROJECT,'CODE_HASH')
assert digest(PROJECT/'experiment.json')=='REFERENCE_HASH','实验配置版本不同'
reference=json.loads((PROJECT/'experiment.json').read_text())
for name,expected in reference['code_sha256'].items():assert digest(PROJECT/name)==expected,'代码版本不同：'+name
print('[2/4] 核对原KFE数据：',DATA,flush=True)
if not (DATA/'dataset.json').is_file():unpack('KFE_PAI_v2.zip',DATA,reference['labeled_bundle_sha256'])
assert digest(DATA/'dataset.json')==reference['labeled_dataset_sha256'],'数据版本不同'
print('[3/4] 校验M1初始编码器',flush=True)
info=reference['initializations']['md'];INITIAL=None
for folder in (BASE/'fitguide_md_m1/runs/md_seed42',BASE/'fitguide_md_m2/restored_m1/md_seed42',BASE/'fitguide_md_resolution/restored_m1/md_seed42',PROJECT/'restored_m1/md_seed42'):
    if (folder/info['file']).is_file() and digest(folder/info['file'])==info['sha256']:INITIAL=folder;break
if INITIAL is None:
    unpack('md_seed42_epoch20_weights.zip',PROJECT/'restored_m1',reference['m1_weights_bundle_sha256'])
    INITIAL=PROJECT/'restored_m1/md_seed42'
print('[4/4] 校验上一轮160组对照模型',flush=True)
BASELINE=None
for path in (BASE/'fitguide_md_resolution/runs/resolution_seed42/size160/best_epoch12.pt',PROJECT/'restored_resolution/resolution_seed42/size160/best.pt'):
    if path.is_file() and digest(path)==reference['baseline']['checkpoint_sha256']:BASELINE=path;break
if BASELINE is None:
    unpack('resolution_seed42_weights.zip',PROJECT/'restored_resolution',reference['resolution_weights_bundle_sha256'])
    BASELINE=PROJECT/'restored_resolution/resolution_seed42/size160/best.pt'
assert digest(BASELINE)==reference['baseline']['checkpoint_sha256']
print('第一节完成：',PROJECT,'数据：',DATA,'编码器：',INITIAL,'对照模型：',BASELINE,flush=True)
'''.replace('CODE_HASH',code_sha).replace('REFERENCE_HASH',reference_sha)
    set_text(codes[0], helpers+boot)
    set_text(codes[1], ''.join(codes[1]['source']).replace('train_md_resolution.py','train_md_temporal.py'))
    set_text(texts[3], '## 3. 核对原片、错误时段采样及做小检查\n应为794段fit原片；开发、校准、valid不进行错误时段裁剪。小检查分数不代表效果。')
    set_text(codes[2], '''from datetime import datetime
SMOKE=PROJECT/'runs'/('smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
run('audit','--data',DATA,'--output',SMOKE)
SMOKE_ARGS=['--data',DATA,'--output',SMOKE,'--initial-dir',INITIAL,'--baseline-checkpoint',BASELINE,
    '--smoke','--epochs',1,'--frames',4,'--size',32,'--batch-size',2,'--workers',0]
run('preflight',*SMOKE_ARGS)
run('run',*SMOKE_ARGS)
print('辅助监督程序检查完成；此分数不代表正式效果。')
''')
    set_text(texts[4], '## 4. 正式显存检查\n用真实MD编码器执行两次“整段＋短片段”的完整更新后丢弃模型。固定batch 5；显存不足时会停止，不自动改变对照条件。')
    set_text(codes[3], '''RUN=PROJECT/'runs/temporal_seed42'
MAX_HOURS_PER_RUN=6.0
COMMON=['--data',DATA,'--output',RUN,'--initial-dir',INITIAL,'--baseline-checkpoint',BASELINE,
        '--max-hours',MAX_HOURS_PER_RUN]
run('preflight',*COMMON)
plan=json.loads((RUN/'plan.json').read_text())
print('本轮新训练组数：',plan['new_training_runs'])
print('正式设置：32帧、160像素、batch 5、20轮、辅助损失权重0.5')
print('显存检查：',plan['memory_probe'])
print('训练采样核对：',json.loads((RUN/'sampling_audit.json').read_text()))
''')
    set_text(texts[5], '## 5. 后台启动／恢复\n后台依次训练、校准、比较和打包；保持云端实例运行，本地断网不取消独立后台任务。预算到达后保留完整轮次断点；提高第4节预算再运行本节可恢复。')
    set_text(texts[7], '## 7. 下载结果\n下载reports和weights两个ZIP。reports含两个模型的比较、逐视频误报／漏报清单和训练采样审计。weights包含对照和新组所选模型；完整续训还需另备份last_state.pt。确认下载成功后停止实例。')
    return book


def build(reports, weights, output):
    output = Path(output)
    if output.exists(): raise ValueError('Use a new temporal kit directory')
    with zipfile.ZipFile(reports) as archive:
        if archive.testzip() is not None: raise ValueError('Resolution reports CRC failed')
        source = json.loads(archive.read('resolution_seed42/experiment.json'))
        comparison = json.loads(archive.read('resolution_seed42/comparison.json'))
        summary = json.loads(archive.read('resolution_seed42/size160/training_summary.json'))
        config = json.loads(archive.read('resolution_seed42/size160/config.json'))
        predictions = {p:json.loads(archive.read('resolution_seed42/size160/'+p+'_predictions.json'))
                       for p in ('calibration','external_validation')}
    if comparison['smoke'] or summary['status'] != 'complete' or summary['completed_epochs'] != 20:
        raise ValueError('Require completed formal 160 control')
    if (config['size'],config['frames'],config['batch_size']) != (160,32,5): raise ValueError('Wrong control recipe')
    for name,expected in config['implementation_sha256'].items():
        if m2.sha256(ROOT/'training'/name) != expected: raise ValueError('Frozen control helper changed: '+name)
    with zipfile.ZipFile(weights) as archive:
        if archive.testzip() is not None: raise ValueError('Resolution weights CRC failed')
        raw = archive.read('resolution_seed42/size160/best.pt')
    weight_sha = hashlib.sha256(raw).hexdigest()
    if weight_sha != comparison['checkpoints']['160']['sha256']: raise ValueError('Wrong 160 control weight')
    checkpoint = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    if checkpoint['config'] != config: raise ValueError('Control checkpoint configuration differs')
    if summary['selected_checkpoint'] != f"best_epoch{checkpoint['epoch']}.pt":
        raise ValueError('Control selected epoch differs')
    evaluation = comparison['results']['160']
    cutoff = m2.base.select_threshold(predictions['calibration'])
    if cutoff != evaluation['threshold']: raise ValueError('Control threshold mismatch')
    for part,rows in predictions.items():
        if m2.targeted_metrics(rows,cutoff) != evaluation[part]: raise ValueError('Saved control metrics differ')
    reference = dict(source, protocol=PROTOCOL, source_resolution_protocol=source['protocol'],
        baseline=dict(config=config,evaluation=evaluation,predictions=predictions,checkpoint_sha256=weight_sha,selected_epoch=checkpoint['epoch']),
        resolution_weights_bundle_sha256=m2.sha256(weights),source_resolution_reports_sha256=m2.sha256(reports),
        code_sha256={name:m2.sha256(ROOT/'training'/name) for name in FILES})
    output.mkdir(parents=True);m2.write_json(output/'experiment.json',reference)
    package = output/'KFE_MD_Temporal_Code.zip'
    with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:archive.write(ROOT/'training'/name,name)
        archive.write(output/'experiment.json','experiment.json')
        archive.write(ROOT/'docs/MD短片段辅助监督实验.md','README.md')
        archive.writestr('requirements.txt','numpy==1.26.4\nopencv-python-headless==4.11.0.86\nscikit-learn==1.5.2\n')
    with zipfile.ZipFile(package) as archive:
        if archive.testzip() is not None:raise ValueError('Code ZIP CRC failed')
    book = notebook(m2.sha256(package),m2.sha256(output/'experiment.json'))
    for cell in book['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'Temporal.ipynb','exec')
    m2.write_json(output/'KFE_MD_Temporal.ipynb',book)
    result = dict(package=str(package),bytes=package.stat().st_size,sha256=m2.sha256(package),
                  notebook=str(output/'KFE_MD_Temporal.ipynb'),historical_160_control_verified=True,
                  new_training_runs=1,trained=False,uploaded=False)
    m2.write_json(output/'kit_audit.json',result);print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reports',type=Path,default=Path('C:/Users/18928/Downloads/resolution_seed42_reports.zip'))
    p.add_argument('--weights',type=Path,default=Path('C:/Users/18928/Downloads/resolution_seed42_weights.zip'))
    p.add_argument('--output',type=Path,default=ROOT/'data/exports/kfe_md_temporal')
    a=p.parse_args();build(a.reports,a.weights,a.output)
