"""Package one complete MD -> KFE V-JEPA experiment, reusing frozen resources."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import zipfile

import torch

from . import prepare_vjepa_j0 as original
from .prepare_vjepa_j1 import j0_control
from . import train_vjepa_j2 as j2

ROOT=original.ROOT
FILES=('train_vjepa_j2.py','train_vjepa_md.py',*original.FILES)


def notebook(code_sha,ref_sha):
    book=original.notebook(code_sha,ref_sha)
    for c in book['cells']:
        text=''.join(c['source']).replace('J0','J2').replace('vjepa_j0','vjepa_j2').replace('j0_','j2_')
        c['id']=c['id'].replace('j0-','j2-');c['source']=text.splitlines(keepends=True)
    codes=[c for c in book['cells'] if c['cell_type']=='code']
    codes[0]['source']=(''.join(codes[0]['source'])+'''
MD_DATA=BASE/'fitguide_md_m0'
print('核对已审核的M0运动视频：',MD_DATA,flush=True)
if not (MD_DATA/'dataset.json').is_file():unpack('KFE_MD_M0_Data.zip',MD_DATA,reference['md_bundle_sha256'])
assert digest(MD_DATA/'dataset.json')==reference['md_dataset_sha256'],'M0数据版本不符'
for name,expected in reference['baseline_files'].items():assert digest(PROJECT/name)==expected,'历史参照版本不符：'+name
''').splitlines(keepends=True)
    codes[2]['source']='''SMOKE=PROJECT/'runs/j2_program_smoke'
SMOKE_ARGS=['--assets',ASSETS,'--data',DATA,'--md-data',MD_DATA,'--output',SMOKE,'--smoke','--workers',0]
run('audit','--assets',ASSETS,'--data',DATA,'--md-data',MD_DATA,'--output',SMOKE)
run('preflight',*SMOKE_ARGS)
run('run',*SMOKE_ARGS)
print('小检查完成；smoke结果不代表MD改善了KFE。',flush=True)
'''.splitlines(keepends=True)
    codes[3]['source']='''RUN=PROJECT/'runs/j2_seed42'
MAX_MD_HOURS=12.0
MAX_KFE_HOURS=6.0
COMMON=['--assets',ASSETS,'--data',DATA,'--md-data',MD_DATA,'--output',RUN,'--workers',2,
        '--max-md-hours',MAX_MD_HOURS,'--max-kfe-hours',MAX_KFE_HOURS]
run('preflight',*COMMON)
print('只训练一套模型：20轮MD适配 -> 按SSL监控损失选权重 -> 10轮KFE。')
print('12/6小时是各阶段累计安全预算，不是承诺耗时；未完成会保留断点，不自动增加预算。')
'''.splitlines(keepends=True)
    codes[4]['source']=''.join(codes[4]['source']).replace("str(SCRIPT),'train'","str(SCRIPT),'run'").splitlines(keepends=True)
    codes[5]['source']=''.join(codes[5]['source']).replace("RUN/'evaluation.json'","RUN/'kfe/evaluation.json'").splitlines(keepends=True)
    book['cells'][0]['source']='''# J2：V-JEPA MD适配 + KFE分类（只训练一套模型）

本次效果优先，不再以2小时为完成目标，也不重训RGB对照。
从官方V-JEPA 2.1-Base开始，先在已有M0数据上做20轮MD适配，仅微调末2层和最终归一化；按固定SSL监控损失选MD权重。
之后重新初始化与J0相同的分类头，完成10轮KFE；训练只用原片，无额外下游增强。J2不是在J1上继续训练。
MD三路内部增强属于MD学习目标，不能理解为J1的下游增强；不引入RTMW或骨架融合。
只上传 `VJEPA_J2_Code.zip` 和本Notebook；复用fitguide_md_m0、fitguide_kfe_v2及fitguide_vjepa_probe。
如果M0目录已丢失，才补上传旧KFE_MD_M0_Data.zip。旧R(2+1)D MD权重不能复用到V-JEPA。
保持原A10/torch 2.3.1+cu121环境，不升级torch。全部结束后下载reports和weights两个ZIP并停止实例。
历史J0结果只用于报告参照，不额外训练；valid已用于开发，不是独立验收。正式test不读取。
'''.splitlines(keepends=True)
    for c in book['cells']:
        if c['cell_type']!='markdown':continue
        s=''.join(c['source'])
        if s.startswith('## 3.'):
            s='## 3. 校验数据并检查完整流程\n应有1378段KFE原片和3422段无错误标签的M0视频。小检查使用真实官方权重、极少样本，执行2轮MD和2轮KFE，分数没有效果意义。'
        elif s.startswith('## 4.'):
            s='## 4. 正式资源检查及预算\nbatch4分类和MD各做2次真实更新，检查模型全部丢弃。实际训练保持32帧、384输入、batch4；不自动降低设置。MD单进程解码以避免大三元组批量耗尽共享内存。'
        elif s.startswith('## 5.'):
            s='## 5. 后台运行／恢复\n依次执行MD与KFE。MD未完成20轮时不会进入KFE，也不会发布不完整结果。MD每50个更新及正常暂停时保存批内进度；恢复从下一批继续。KFE按完整轮保存，中断未完成轮次会重跑。阶段预算耗尽时退出，手动决定续跑；不会停止实例计费。'
        elif s.startswith('## 7.'):
            s='## 7. 下载最终结果\n只有complete=true且runner_active=false才下载。weights含所选MD差量、KFE差量及分类头，仍需官方encoder.pt和冻结源码恢复；完整续训另需md/last_md_state.pt与kfe/last_state.pt。下载确认后停止实例。'
        elif s.startswith('## 暂停'):
            s='''## 暂停与恢复

新代码单元格执行 `run('pause','--output',RUN)`，第6节确认runner_active=false后再停止实例，保留磁盘和目录。
恢复执行1、2、4、5节。MD恢复到下一批；KFE恢复到上个完整轮次。已经完成的阶段直接复用，不重复训练或重调阈值。
如预算耗尽，先看第6节确定阶段，只手动增加对应的MAX_MD_HOURS或MAX_KFE_HOURS再恢复；预算不是账单，也不会自动停止PAI实例。
骨架融合计划已保留，当前不实施。J3若以后运行，应复用本次选定的同一份MD编码器。
'''
        c['source']=s.splitlines(keepends=True)
    return book


def package(output,reports,weights):
    if output.exists():raise ValueError('Preserve existing releases; choose a new directory')
    old=j2.probe.read_json(ROOT/'data/exports/vjepa_j0_release/experiment.json')
    for name,h in old['code_sha256'].items():
        if j2.shared.sha256(ROOT/'training'/name)!=h:raise ValueError('Frozen dependency changed: '+name)
    j2.probe.verify_assets(ROOT/'work/vjepa_probe_assets')
    m0=j2.probe.read_json(ROOT/'data/exports/kfe_md_m1/experiment.json')
    if j2.shared.sha256(ROOT/'data/processed/md_m0/dataset.json')!=m0['dataset_sha256']:raise ValueError('M0 manifest changed')
    baseline,files=j0_control(reports,weights,old)
    ref=copy.deepcopy(old);ref.update(protocol=j2.PROTOCOL,j0_baseline=baseline,
        baseline_files={n:hashlib.sha256(b).hexdigest() for n,b in files.items()},
        md_dataset_sha256=m0['dataset_sha256'],md_bundle_sha256=m0['data_bundle_sha256'],
        md_recipe=dict(seed=42,epochs=20,frames=32,size=384,batch_size=4,scope='last2 blocks and final output norm',
            optimizer='AdamW',lr=1e-5,weight_decay=1e-4,gradient_checkpointing=True,loader_workers=0),
        code_sha256={n:j2.shared.sha256(ROOT/'training'/n) for n in FILES},
        default_max_md_hours=12.,default_max_kfe_hours=6.,only_formal_training_arm='J2',
        MD_selection='minimum fixed SSL validation loss; earliest tie; epoch>=1',
        budget_note='Effects first: 20 MD epochs followed by 10 KFE epochs; safety budgets pause without automatic extension')
    ref['common_recipe']['epochs']=10
    j2.adaptation.load_data(ROOT/'data/processed/md_m0',ref)
    output.mkdir(parents=True)
    for name,raw in files.items():p=output/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    j2.shared.save_json(output/'experiment.json',ref)
    archive=output/'VJEPA_J2_Code.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in FILES:z.write(ROOT/'training'/name,name)
        for name in files:z.write(output/name,name)
        z.write(output/'experiment.json','experiment.json');z.write(ROOT/'docs/VJEPA_J2_MD训练.md','README.md')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('J2 archive CRC failure')
    book=notebook(j2.shared.sha256(archive),j2.shared.sha256(output/'experiment.json'))
    for c in book['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),'VJEPA_J2.ipynb','exec')
    j2.shared.save_json(output/'VJEPA_J2.ipynb',book)
    result=dict(package=str(archive),bytes=archive.stat().st_size,sha256=j2.shared.sha256(archive),
        notebook=str(output/'VJEPA_J2.ipynb'),MD_epochs=20,KFE_epochs=10,RGB_control_retraining=False,
        a10_j2_verified=False,formal_j2_training_started=False)
    j2.shared.save_json(output/'kit_audit.json',result);print(json.dumps(result,ensure_ascii=False),flush=True);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'data/exports/vjepa_j2_release')
    p.add_argument('--j0-reports',type=Path,default=Path('C:/Users/18928/Downloads/j0_seed42_reports.zip'))
    p.add_argument('--j0-weights',type=Path,default=Path('C:/Users/18928/Downloads/j0_seed42_weights.zip'))
    a=p.parse_args();torch.set_num_threads(4);package(a.output,a.j0_reports,a.j0_weights)
