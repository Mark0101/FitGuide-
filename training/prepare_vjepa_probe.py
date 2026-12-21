"""Freeze official V-JEPA EMA encoder and a small real-video A10 verification kit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import zipfile

import torch

from .md_data import sha256,write_json
from .prepare_md_resolution import notebook as old_notebook

ROOT=Path(__file__).resolve().parents[1]
FILES=('vjepa_probe.py','train_md.py','train_md_m2.py','md_data.py','train_kfe_video.py','cvcspc_data.py')
REQUIREMENTS='timm==1.0.22\neinops==0.8.1\nhuggingface_hub==0.36.0\nsafetensors==0.6.2\nPyYAML==6.0.3\ntqdm==4.67.1\n'


def make_assets(output):
    if output.exists():raise ValueError('Use a new unpublished assets directory')
    output.mkdir(parents=True);official=ROOT/'work/vjepa_official'
    original=json.loads((official/'checkpoint_download.json').read_text(encoding='utf-8'))
    source=json.loads((official/'source_snapshot.json').read_text(encoding='utf-8'))
    print('Extracting official EMA encoder without optimizer or predictor',flush=True)
    checkpoint=torch.load(official/'vjepa2_1_vitb_dist_vitG_384.pt',map_location='cpu',weights_only=True,mmap=True)
    state={key.removeprefix('module.').removeprefix('backbone.'):value for key,value in checkpoint['ema_encoder'].items()}
    torch.save(dict(encoder=state,original_checkpoint_sha256=original['sha256'],checkpoint_key='ema_encoder'),output/'encoder.pt')
    shutil.copytree(official/'source',output/'official')
    shutil.copytree(ROOT/'work/vjepa_probe_deps',output/'deps')
    videos=output/'media';videos.mkdir()
    labeled=json.loads((ROOT/'work/md_m2_data/dataset.json').read_text(encoding='utf-8'))
    classification=[]
    for label in (0,1):
        candidates=[r for r in labeled['samples'] if r['partition']=='fit' and r['label']==label and not r.get('augmentation') and 2<=r['duration']<=5]
        row=min(candidates,key=lambda r:(abs(r['duration']-3),r['id']))
        name=f'media/class_{label}.mp4';path=ROOT/'work/md_m2_data'/row['path']
        if sha256(path)!=row['sha256']:raise ValueError('KFE source changed')
        shutil.copyfile(path,output/name)
        classification.append(dict(id=row['id'],file=name,label=label,duration=row['duration'],partition='fit'))
    m0=json.loads((ROOT/'data/processed/md_m0/dataset.json').read_text(encoding='utf-8'))
    row=next(r for r in m0['samples'] if r['partition']=='ssl_train' and min(r['turn_frame']+1,r['frames']-r['turn_frame'])>=32)
    path=ROOT/'data/processed/md_m0'/row['video']
    if sha256(path)!=row['sha256']:raise ValueError('M0 source changed')
    shutil.copyfile(path,output/'media/md_cycle.mp4')
    provenance=dict(protocol='vjepa21_base_real_update_probe_v1',original_checkpoint=original,source_commit=source['commit'],
        original_source_archive_sha256=source['archive_sha256'],classification=classification,
        md=dict(id=row['id'],file='media/md_cycle.mp4',partition='ssl_train',turn_frame=row['turn_frame'],frames=row['frames']),
        purpose='Two real optimizer steps per task/config, no accuracy assessment or J0-J3 training')
    write_json(output/'provenance.json',provenance)
    print('Assets ready',output,flush=True)


def freeze(output):
    for name in FILES:shutil.copyfile(ROOT/'training'/name,output/name)
    shutil.copyfile(ROOT/'docs/VJEPA21_A10验证.md',output/'README.md')
    reference=json.loads((output/'provenance.json').read_text(encoding='utf-8'))
    paths=[output/'encoder.pt',*sorted((output/'media').rglob('*.mp4')),
           *sorted(p for p in (output/'official').rglob('*') if p.is_file())]
    reference['files']={p.relative_to(output).as_posix():sha256(p) for p in paths}
    reference['code_sha256']={name:sha256(output/name) for name in FILES}
    write_json(output/'reference.json',reference)
    (output/'requirements.txt').write_text(REQUIREMENTS,encoding='utf-8')
    return reference


def notebook(code_sha):
    template=old_notebook(code_sha,'unused')
    old=[''.join(c['source']) for c in template['cells'] if c['cell_type']=='code'];cells=[]
    def add(kind,text):
        cell=dict(cell_type=kind,id=f'vjepa-probe-{len(cells):02}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    def md(text):add('markdown',text)
    def code(text):add('code',text)
    md('''# V-JEPA 2.1-Base：真实权重与A10资源验证

上传 `VJEPA21_Base_Probe.zip` 和本Notebook。包内含官方EMA编码器、冻结源码及3段训练分区预览视频，不需要重传原数据集。仅检查参数能否更新，不训练J0～J3，不评价准确率。

固定384分辨率、batch1、梯度检查点；依次检查16帧末2层、32帧末2层、16帧全部视频分支。每组分别做分类与MD两次真实更新，每项独立进程释放显存。一次OOM只记录该项失败，不悄悄更改设置。
''')
    md('## 1. 查找并校验上传包\n显示查找／校验／解压进度，保留旧实验。')
    helpers=old[0].split("print('[1/4]")[0].replace("PROJECT=BASE/'fitguide_md_resolution'","PROJECT=BASE/'fitguide_vjepa_probe'")
    code(helpers+"unpack('VJEPA21_Base_Probe.zip',PROJECT,'CODE_SHA')\nprint('验证代码及权重：',PROJECT,flush=True)\n".replace('CODE_SHA',code_sha))
    md('## 2. 复用GPU环境，隔离安装少量依赖\n只写入本项目deps目录，不更新torch或其他已训练环境。')
    code('''VENV_PY=None
for path in (BASE/'fitguide_kfe_v2/.venv/bin/python',Path(sys.executable)):
    if not path.is_file():continue
    r=subprocess.run([str(path),'-c','import torch,torchvision,cv2,sklearn;assert torch.cuda.is_available();print(torch.__version__,torch.cuda.get_device_name(0))'],capture_output=True,text=True)
    if r.returncode==0:VENV_PY=path;print(r.stdout);break
assert VENV_PY is not None,'需要GPU版torch环境，请先检查实例GPU'
subprocess.run([str(VENV_PY),'-m','pip','install','--disable-pip-version-check','--no-deps','--target',str(PROJECT/'deps'),
    '--index-url','https://mirrors.aliyun.com/pypi/simple','-r',str(PROJECT/'requirements.txt')],check=True)
SCRIPT=PROJECT/'vjepa_probe.py'
RUN=PROJECT/'runs/a10_probe'
''')
    md('## 3. 后台启动验证\n每项最多15分钟，通常无需训练多轮。复跑复用已有结果；若某项失败需保留日志分析，不改变配置重跑来覆盖失败。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout)
if state['runner_active']:print('验证仍在运行，请看第4节。')
elif state['complete']:print('验证结束，请下载报告。')
else:
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'console.log').open('a') as log:
        process=subprocess.Popen([str(VENV_PY),'-u',str(SCRIPT),'run','--assets',str(PROJECT),'--output',str(RUN)],
            cwd=PROJECT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('后台PID：',process.pid)
''')
    md('## 4. 查看进度\n可以重复执行。每项的显存、两次真实更新耗时、参数变化与冻结参数检查均写入结果；失败详情见对应log文件。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
print(json.dumps(json.loads(r.stdout),ensure_ascii=False,indent=2))
for path in sorted(RUN.glob('f*_*.json')):
    item=json.loads(path.read_text());print(path.name,'通过：',item['passed'],'GPU：',item.get('gpu'),'错误：',item.get('error'))
if (RUN/'console.log').is_file():
    with (RUN/'console.log').open() as stream:lines=stream.readlines()
    print(''.join(lines[-5:]))
''')
    md('## 5. 下载单个报告ZIP\n报告不是模型权重，无需再下载编码器。下载后可以停止实例，后续根据A10实测统一选J0～J3配置。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout);assert state['complete'] and not state['runner_active'],'验证未结束，请看第4节'
print(json.dumps(json.loads((RUN/'summary.json').read_text()),ensure_ascii=False,indent=2))
print('请下载：',RUN.parent/(RUN.name+'_reports.zip'))
''')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=template['metadata'])


def package(assets,output):
    reference=json.loads((assets/'reference.json').read_text(encoding='utf-8'))
    if any(sha256(ROOT/'training'/n)!=s for n,s in reference['code_sha256'].items()):raise ValueError('Freeze current code before packaging')
    if output.exists():raise ValueError('Preserve the existing release')
    output.mkdir(parents=True);target=output/'VJEPA21_Base_Probe.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in assets.rglob('*'):
            if p.is_file() and not {'deps','__pycache__'}&set(p.relative_to(assets).parts):z.write(p,p.relative_to(assets).as_posix())
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise ValueError('Probe package CRC failed')
    book=notebook(sha256(target))
    for c in book['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),'VJEPA21_A10_Probe.ipynb','exec')
    write_json(output/'VJEPA21_A10_Probe.ipynb',book)
    result=dict(package=str(target),bytes=target.stat().st_size,sha256=sha256(target),source_commit=reference['source_commit'],
                official_checkpoint_verified=True,a10_test_performed=False,j0_j3_training_started=False)
    write_json(output/'kit_audit.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('assets','freeze','package'))
    parser.add_argument('--assets',type=Path,default=ROOT/'work/vjepa_probe_assets')
    parser.add_argument('--output',type=Path,default=ROOT/'data/exports/vjepa21_a10_probe')
    args=parser.parse_args()
    if args.stage=='assets':make_assets(args.assets)
    elif args.stage=='freeze':freeze(args.assets)
    else:package(args.assets,args.output)
