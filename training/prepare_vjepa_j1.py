"""Package the ten-epoch J1 treatment and an audited J0 ten-epoch prefix control."""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import zipfile

import torch

from . import prepare_vjepa_j0 as previous
from . import train_vjepa_j1 as j1

ROOT=previous.ROOT
FILES=('train_vjepa_j1.py',*previous.FILES)


def j0_control(reports,weights,reference):
    with zipfile.ZipFile(reports) as z,zipfile.ZipFile(weights) as w:
        if z.testzip() is not None or w.testzip() is not None:raise ValueError('J0 archive CRC failure')
        read=lambda name:json.loads(z.read('j0_seed42/'+name))
        cfg=read('config.json');evaluation=read('evaluation.json');history=read('history.json')
        if read('experiment.json')!=reference:raise ValueError('J0 release reference differs')
        if cfg['smoke'] or cfg['arm']!='J0' or cfg['md_adaptation'] or cfg['downstream_augmentation']!='none':
            raise ValueError('Expected formal unaugmented J0')
        if any(cfg[k]!=v for k,v in reference['common_recipe'].items()):raise ValueError('J0 recipe differs')
        summary=read('training_summary.json')
        if summary['status']!='complete' or summary['completed_epochs']!=20 or len(history)!=20:
            raise ValueError('Original J0 is incomplete')
        if [h['epoch'] for h in history]!=list(range(1,21)) or any(h['optimizer_steps']!=199 for h in history):
            raise ValueError('J0 epoch/update history differs')
        prefix=history[:10];best=max(prefix,key=lambda h:h['development']['average_precision'])
        if evaluation['selected_epoch']!=best['epoch'] or summary['selected_epoch']!=best['epoch']:
            raise ValueError('Available J0 checkpoint is not the ten-epoch prefix best')
        raw=w.read('j0_seed42/best.pt');state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        if hashlib.sha256(raw).hexdigest()!=evaluation['best_delta_sha256'] or state['config']!=cfg or state['epoch']!=best['epoch']:
            raise ValueError('J0 checkpoint identity differs')
        if json.loads(w.read('j0_seed42/evaluation.json'))!=evaluation or json.loads(w.read('j0_seed42/config.json'))!=cfg:
            raise ValueError('J0 reports and weights differ')
        files={}
        for part in ('calibration','external_validation'):
            name=part+'_predictions.json';raw=z.read('j0_seed42/'+name);rows=json.loads(raw)
            if j1.shared.targeted_metrics(rows,evaluation['threshold'])!=evaluation[part]:raise ValueError('J0 metrics differ')
            files['j0_reference/'+name]=raw
        if j1.shared.base.select_threshold(json.loads(files['j0_reference/calibration_predictions.json']))!=evaluation['threshold']:
            raise ValueError('J0 threshold was not selected by the shared rule')
        metadata=dict(comparison_epochs=10,observed_training_epochs=20,selected_epoch=best['epoch'],
            selected_by='maximum development AP in epochs 1..10; earliest tie',prefix_history=prefix,
            config=cfg,evaluation=evaluation,source_reports_sha256=j1.shared.sha256(reports),
            source_weights_sha256=j1.shared.sha256(weights),checkpoint_sha256=evaluation['best_delta_sha256'],
            original_config_preserved=True,comparison_is_blind=False)
    return metadata,files


def notebook(code_sha,ref_sha):
    book=previous.notebook(code_sha,ref_sha)
    for cell in book['cells']:
        text=''.join(cell['source']).replace('J0','J1').replace('j0-','j1-').replace('vjepa_j0','vjepa_j1').replace('j0_','j1_')
        text=text.replace('固定20轮','固定10轮').replace('累计训练预算4小时','累计训练预算2小时').replace('MAX_HOURS=4.0','MAX_HOURS=2.0')
        cell['id']=cell['id'].replace('j0-','j1-')
        cell['source']=text.splitlines(keepends=True)
    book['cells'][0]['source']=('''# J1：10轮弱增强对照，目标约2小时

上传 `VJEPA_J1_Code.zip` 和本Notebook；复用原来的V-JEPA官方资源及KFE视频，不上传新视频。
只训练一次J1：794段原片，每轮199次更新，10轮；保留正类损失权重259/535，不叠加均衡采样。
25%保持原输入；其余使用整段一致的水平翻转与轻微亮度、对比度、饱和度变化。验证输入不增强。
从官方编码器重新初始化，不从J0继续训练。J0前10轮最佳恰为已保存的第10轮，代码包已携带其对照记录，无需重训。
保持原来的A10 / torch 2.3.1+cu121 / BF16环境；正式检查会核对分类头初始化及共同配方。
目标约2小时不是严格耗时保证。累计训练预算2小时，超时暂停，不自动增大预算，不会停止实例计费。
开发集选轮次、校准集选阈值；valid是已有开发比较，不能当作盲测。后续J2/J3共同预算也改为10轮。
''').splitlines(keepends=True)
    codes=[c for c in book['cells'] if c['cell_type']=='code']
    text=''.join(codes[0]['source'])
    text+= "\nfor name,expected in reference['baseline_files'].items():assert digest(PROJECT/name)==expected,'J0对照版本不符：'+name\n"
    codes[0]['source']=text.splitlines(keepends=True)
    for cell in book['cells']:
        text=''.join(cell['source'])
        text=text.replace('794段训练原片，不加入额外增强、不做MD。','794段训练原片，加入弱增强、不做MD。')
        text=text.replace('增大第4节MAX_HOURS（累计预算）后再执行4、5节。','本次预算不会自动增加。先保留日志和目录，分析后再决定是否手动调整累计预算；不要反复直接重启。')
        text=text.replace('J1不是冻结编码器只训练分类头，也不包含MD学习；这里只训练KFE。完成后再比较J1、J2、J3。','J1只改变下游增强；不做MD。与J0前10轮比较后再决定J2/J3。')
        cell['source']=text.splitlines(keepends=True)
    return book


def package(output,reports,weights):
    if output.exists():raise ValueError('Preserve existing releases; choose a new output directory')
    original=j1.probe.read_json(ROOT/'data/exports/vjepa_j0_release/experiment.json')
    for name,digest in original['code_sha256'].items():
        if j1.shared.sha256(ROOT/'training'/name)!=digest:raise ValueError('Frozen J0 source changed: '+name)
    j1.probe.verify_assets(ROOT/'work/vjepa_probe_assets')
    baseline,files=j0_control(reports,weights,original)
    ref=copy.deepcopy(original);ref.update(protocol=j1.PROTOCOL,augmentation=j1.AUGMENTATION,
        j0_baseline=baseline,baseline_files={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()},
        code_sha256={name:j1.shared.sha256(ROOT/'training'/name) for name in FILES},
        default_max_hours=2.,budget_note='10 epochs for J0 prefix/J1 and future J2/J3; retain original J0 20-epoch record')
    ref['common_recipe']['epochs']=10
    output.mkdir(parents=True)
    for name,raw in files.items():
        path=output/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    j1.shared.save_json(output/'experiment.json',ref)
    archive=output/'VJEPA_J1_Code.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in FILES:z.write(ROOT/'training'/name,name)
        for name in files:z.write(output/name,name)
        z.write(output/'experiment.json','experiment.json')
        z.write(ROOT/'docs/VJEPA_J1增强对照.md','README.md')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('J1 code CRC failure')
    book=notebook(j1.shared.sha256(archive),j1.shared.sha256(output/'experiment.json'))
    for c in book['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),'VJEPA_J1.ipynb','exec')
    j1.shared.save_json(output/'VJEPA_J1.ipynb',book)
    result=dict(package=str(archive),bytes=archive.stat().st_size,sha256=j1.shared.sha256(archive),
        notebook=str(output/'VJEPA_J1.ipynb'),comparison_epochs=10,j0_prefix_best_verified=True,
        reuses_existing_probe_assets=True,a10_j1_batch4_verified=False,formal_j1_training_started=False)
    j1.shared.save_json(output/'kit_audit.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/exports/vjepa_j1_release')
    parser.add_argument('--j0-reports',type=Path,default=Path('C:/Users/18928/Downloads/j0_seed42_reports.zip'))
    parser.add_argument('--j0-weights',type=Path,default=Path('C:/Users/18928/Downloads/j0_seed42_weights.zip'))
    args=parser.parse_args();torch.set_num_threads(4);package(args.output,args.j0_reports,args.j0_weights)
