"""Build CVCSPC triplet previews first, then freeze the PAI training kit."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import zipfile

from . import cvcspc_data as poses
from .md_data import sha256,write_json
from .prepare_md_resolution import notebook as bootstrap_notebook

ROOT=Path(__file__).resolve().parents[1]
FILES=('train_cvcspc.py','cvcspc_data.py','train_md_m2.py','train_md.py','md_data.py','train_kfe_video.py')


def prepare(root,output):
    if output.exists():raise ValueError('Use a new CVCSPC preparation directory')
    print('核对M0视频与轨迹哈希，构造相位清单。',flush=True)
    manifest=poses.make_manifest(root);output.mkdir(parents=True)
    write_json(output/'pose_manifest.json',manifest)
    audit={};pairs=[]
    for partition in ('ssl_train','ssl_validation'):
        rows=[r for r in manifest['samples'] if r['partition']==partition]
        checked=[poses.triplet(rows,i,42+i) for i in range(len(rows))]
        audit[partition]=dict(videos=len(rows),pairs_checked=len(checked),
            maximum_positive_gap=max(p['positive_distance'] for p in checked),
            minimum_negative_gap=min(p['negative_distance'] for p in checked))
        if partition=='ssl_train':
            indices=list(range(len(rows)));random.Random(42).shuffle(indices)
            preview=output/'preview';preview.mkdir()
            for number,index in enumerate(indices[:18]):
                pair=checked[index];pairs.append(pair)
                poses.preview(root,rows,pair,preview/f'pair_{number+1:02}.jpg')
                print('配对预览',number+1,'/18',flush=True)
    write_json(output/'pair_audit.json',dict(partitions=audit,pairs=pairs,
        visual_review=dict(approved=False),identity_and_view_independence_certified=False))
    pictures=''.join(f'<img src="pair_{i:02}.jpg" style="max-width:100%;display:block;margin:20px 0">' for i in range(1,19))
    (output/'preview/index.html').write_text('<!doctype html><meta charset="utf-8"><title>CVCSPC配对</title><h1>A锚点／P相近高度／N不同高度</h1><p>不同来源不是已认证的不同人物；请检查相近高度是否对应合理的动作阶段。</p>'+pictures,encoding='utf-8')
    print(json.dumps(audit));return manifest


def notebook(code_sha,ref_sha):
    template=bootstrap_notebook(code_sha,ref_sha)
    old=[''.join(c['source']) for c in template['cells'] if c['cell_type']=='code']
    cells=[]
    def add(kind,text):
        cell=dict(cell_type=kind,id=f'cvcspc-{len(cells):02}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    def md(text):add('markdown',text)
    def code(text):add('code',text)
    md('''# KFE：CVCSPC姿态学习核心对照

新上传 `KFE_CVCSPC_Code.zip`（含ImageNet初始权重、代码和配对预览）及本Notebook。复用M0原视频和KFE数据，不需要重新上传一整套数据。保持旧实验文件。

先学习跨视频近似姿态，再冻结图像骨干，为ImageNet和CVCSPC两组训练完全相同的时序头。仅用原片，阈值只在校准集选择，不叠加MD、离线增强或M4辅助损失。当前源码是论文核心机制的兼容实现，不是完整官方复现，不能承诺论文成绩。

默认100轮姿态预训练、两组各30轮时序头。100轮是训练预算，不要求一次跑完；累计8小时计算预算到达后保存断点。需暂停时见末尾说明。所有训练在云端独立后台运行。
''')
    md('## 1. 校验上传包并复用旧数据\n显示查找、哈希和解压进度。缺少旧数据时才需要原M0/KFE压缩包。')
    helpers=old[0].split("print('[1/4]")[0].replace("PROJECT=BASE/'fitguide_md_resolution'","PROJECT=BASE/'fitguide_cvcspc'")
    code(helpers+'''print('准备CVCSPC代码和ImageNet权重',flush=True)
unpack('KFE_CVCSPC_Code.zip',PROJECT,'CODE_HASH')
assert digest(PROJECT/'experiment.json')=='REF_HASH','实验配置版本不同'
reference=json.loads((PROJECT/'experiment.json').read_text(encoding='utf-8'))
for name,expected in reference['code_sha256'].items():assert digest(PROJECT/name)==expected,'代码不同：'+name
assert digest(PROJECT/reference['initialization']['file'])==reference['initialization']['sha256']
M0=BASE/'fitguide_md_m0'
if not (M0/'dataset.json').is_file():unpack('KFE_MD_M0_Data.zip',M0,reference['m0_bundle_sha256'])
if not (DATA/'dataset.json').is_file():unpack('KFE_PAI_v2.zip',DATA,reference['labeled_bundle_sha256'])
assert digest(M0/'dataset.json')==reference['m0_dataset_sha256']
assert digest(DATA/'dataset.json')==reference['labeled_dataset_sha256']
print('第一节完成：',PROJECT,'；M0：',M0,'；KFE：',DATA,flush=True)
'''.replace('CODE_HASH',code_sha).replace('REF_HASH',ref_sha))
    md('## 2. 复用已验证环境\n不替换GPU版torch/torchvision。')
    env=old[1].replace('train_md_resolution.py','train_cvcspc.py')
    code(env)
    md('## 3. 核对来源隔离与配对\n预期3422段SSL视频；1378段KFE原片，其中794段fit。不同来源不等于已认证的不同人物，预览只作代表性检查。')
    code("AUDIT=PROJECT/'audit'\nrun('audit','--m0',M0,'--data',DATA,'--output',AUDIT)\n")
    md('## 4. 浏览姿态三元组\nA=锚点；P=另一来源中杠铃高度相近的帧；N=该来源的不同高度帧。这是近似动作阶段，不是人工骨架坐标。')
    code('''from IPython.display import Image,display
for number in (1,5,9,11,15,18):display(Image(filename=str(PROJECT/'preview'/f'pair_{number:02}.jpg')))
''')
    md('## 5. 小规模程序检查\n随机权重和少量视频，仅检查完整管线；这些成绩不代表训练效果。')
    code('''from datetime import datetime
SMOKE=PROJECT/'runs'/('smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
SMALL=['--m0',M0,'--data',DATA,'--output',SMOKE,'--smoke','--workers',0]
run('preflight',*SMALL)
run('run',*SMALL)
print('小规模程序检查完成。')
''')
    md('## 6. 正式显存检查及预算\n随机张量执行两次真实优化更新后丢弃，不计入正式训练。默认224像素、SSL batch25。预算到达后可增加MAX_HOURS再恢复；其余配方保持冻结。')
    code('''RUN=PROJECT/'runs/cvcspc_seed42'
MAX_HOURS=8.0
COMMON=['--m0',M0,'--data',DATA,'--output',RUN,'--max-hours',MAX_HOURS]
run('preflight',*COMMON)
print(json.dumps(json.loads((RUN/'plan.json').read_text(encoding='utf-8')),ensure_ascii=False,indent=2))
''')
    md('## 7. 后台启动／恢复\n依次建立小图缓存、姿态预训练、冻结特征提取、两组时序头训练、校准比较及打包。中断后复用已完成视频和完整轮次；不重复启动新实验。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout)
if state['runner_active']:print('后台仍运行，请看第8节。')
elif state['complete']:print('实验完成，请下载结果。')
else:
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'console.log').open('a') as log:
        process=subprocess.Popen([str(VENV_PY),'-u',str(SCRIPT),'run',*map(str,COMMON)],cwd=PROJECT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('后台PID：',process.pid,'；日志：',RUN/'console.log')
''')
    md('## 8. 查看进度\n可以重复运行。只有complete=true且runner_active=false才代表整项对照及打包结束。100轮SSL之后还有特征提取与两组时序头。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout);print(json.dumps(state,ensure_ascii=False,indent=2))
if (RUN/'console.log').is_file():
    with (RUN/'console.log').open() as stream:lines=stream.readlines()
    print(''.join(lines[-8:]))
if state['complete']:print(json.dumps(json.loads((RUN/'comparison.json').read_text(encoding='utf-8')),ensure_ascii=False,indent=2))
''')
    md('## 9. 下载两份结果\nreports用于分析，weights用于保存候选模型。下载成功后可停止实例；完整续训还需要保留各阶段last_state.pt。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout)
assert state['complete'] and not state['runner_active'],'实验尚未全部结束，请看第8节'
run('export','--output',RUN)
print('请下载：',*sorted(RUN.parent.glob(RUN.name+'_*.zip')),sep='\\n')
''')
    md('''## 如需暂停

在新代码单元格执行 `run('pause','--output',RUN)`。再运行第8节，确认 `runner_active=false` 后停止实例。当前未完成轮次会丢弃，已完成轮次和特征缓存保留。下次启动实例后按1、2、6、7节恢复；增加累计预算只改MAX_HOURS，不改训练配方。

正样本配对是杠铃高度近似，并不保证关节角完全相同；来源ID也不保证不同人物。SSL三元组排序率不能当作KFE识别准确率。243段valid已用于开发比较，项目历史也曾接触正式test，最终成绩需要另行独立验收。
''')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=template['metadata'])


def package(output):
    audit=json.loads((output/'pair_audit.json').read_text(encoding='utf-8'))
    if not audit['visual_review']['approved']:raise ValueError('Review the pose triplets before packaging')
    manifest=output/'pose_manifest.json';pose=json.loads(manifest.read_text(encoding='utf-8'))
    sampling=json.loads((output/'planned_sampling_audit.json').read_text(encoding='utf-8'))
    if sampling['failed_matches'] or sampling['pose_manifest_sha256']!=sha256(manifest):raise ValueError('Planned sampler audit failed or stale')
    m0=json.loads((ROOT/'data/processed/md_m0/dataset.json').read_text(encoding='utf-8'))
    old=json.loads((ROOT/'data/exports/kfe_md_temporal_ready/experiment.json').read_text(encoding='utf-8'))
    historical=[]
    for bundle,filename,label in (
        ('kfe_video_20261207_175633.zip','kfe_video_20261207_175633/external_validation.json','first_rgb'),
        ('aug_only_20261208_083133.zip','aug_only_20261208_083133/original/external_validation.json','rgb_continued_original')):
        with zipfile.ZipFile(Path('C:/Users/18928/Downloads')/bundle) as z:metrics=json.loads(z.read(filename))
        historical.append(dict(name=label,metrics={k:metrics[k] for k in ('precision','recall','f1','average_precision','confusion_matrix')},
            comparison_is_blind=False))
    weight=ROOT/'models/pretrained/resnet18-f37072fd.pth'
    reference=dict(protocol=poses.PROTOCOL,pose_manifest_sha256=sha256(manifest),m0_dataset_sha256=pose['m0_dataset_sha256'],
        m0_bundle_sha256=json.loads((ROOT/'data/exports/kfe_md_m0/bundle_audit.json').read_text(encoding='utf-8'))['sha256'],
        labeled_dataset_sha256=old['labeled_dataset_sha256'],labeled_bundle_sha256=old['labeled_bundle_sha256'],
        original_ids=old['original_ids'],protected_source_components=m0['protected_source_components'],
        initialization=dict(file=weight.name,sha256=sha256(weight)),visual_review=audit['visual_review'],
        planned_sampling_audit_sha256=sha256(output/'planned_sampling_audit.json'),
        historical_rgb_candidates=historical,code_sha256={name:sha256(ROOT/'training'/name) for name in FILES},
        sources=dict(paper='https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136980104.pdf',
            released_loader='https://github.com/ParitoshParmar/Fitness-AQA/blob/main/Code_Release/pose_contrastive_learning/self_supervised_learning/dataloader.py'),
        scope='paper-core adaptation; not the incomplete released training script or official trained weights')
    write_json(output/'experiment.json',reference)
    path=output/'KFE_CVCSPC_Code.zip'
    if path.exists():raise ValueError('Preserve the existing frozen kit')
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in FILES:z.write(ROOT/'training'/name,name)
        for name in ('experiment.json','pose_manifest.json','pair_audit.json','planned_sampling_audit.json'):z.write(output/name,name)
        z.write(weight,weight.name);z.write(ROOT/'docs/CVCSPC核心对照.md','README.md')
        for image in (output/'preview').glob('pair_*.jpg'):z.write(image,'preview/'+image.name)
        z.writestr('requirements.txt','numpy==1.26.4\nopencv-python-headless==4.11.0.86\nscikit-learn==1.5.2\n')
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('CVCSPC code bundle CRC failure')
    book=notebook(sha256(path),sha256(output/'experiment.json'))
    for cell in book['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'CVCSPC.ipynb','exec')
    write_json(output/'KFE_CVCSPC.ipynb',book)
    result=dict(package=str(path),bytes=path.stat().st_size,sha256=sha256(path),notebook=str(output/'KFE_CVCSPC.ipynb'),
        ssl_training_performed=False,kfe_training_performed=False,requires_existing_m0_and_kfe_data=True)
    write_json(output/'kit_audit.json',result);print(json.dumps(result));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('prepare','package'),default='prepare')
    parser.add_argument('--data',type=Path,default=ROOT/'data/processed/md_m0')
    parser.add_argument('--output',type=Path,default=ROOT/'data/exports/kfe_cvcspc_ready')
    args=parser.parse_args();prepare(args.data,args.output) if args.stage=='prepare' else package(args.output)
