"""Package the resolution study, frozen M2 control, and a PAI launch notebook."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import torch

from . import train_md_m2 as m2
from .train_md_resolution import PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
FILES = ('train_md_resolution.py', 'train_md_m2.py', 'train_md.py', 'md_data.py', 'train_kfe_video.py')


def notebook(code_sha, reference_sha):
    cells = []
    def add(kind, text):
        cell = dict(cell_type=kind, id=f'resolution-{len(cells):02d}', metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code': cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    def md(text): add('markdown', text)
    def code(text): add('code', text)
    md('''# M3：MD下游112→160分辨率对照

新上传 `KFE_MD_Resolution_Code.zip` 和本Notebook。复用已有KFE视频、M1第16轮编码器及M2的MD模型。默认只训练160组；保持32帧、完整视频、增强、分类头初始化、Adam、BN及20轮预算一致。正式test不参与。

先执行显存检查再启动后台。若batch 5确实显存不足，改用batch 2并重新训练112和160两组；计划会明确显示训练组数。模型按开发集AP选轮次，阈值仅在校准集选择，243段已有valid只作开发比较。
''')
    md('## 1. 找到上传包，复用旧数据和权重\n可上传到当前文件夹或文件中转站；程序按文件名和SHA256寻找正确版本。不会覆盖旧实验。')
    code('''from pathlib import Path, PurePosixPath
import hashlib,json,stat,subprocess,sys,time,zipfile
BASE=Path('/mnt/workspace')
PROJECT=BASE/'fitguide_md_resolution'
DATA=BASE/'fitguide_kfe_v2'

def digest(path):
    total=path.stat().st_size
    verbose=total>=32*1024*1024
    if verbose:print('正在校验：',path,'（',round(total/1024/1024,1),'MiB）',flush=True)
    h=hashlib.sha256()
    done=0;last=time.monotonic()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(b);done+=len(b)
            if verbose and (time.monotonic()-last>=3 or done==total):
                print('  已校验',round(done/1024/1024,1),'/',round(total/1024/1024,1),'MiB',flush=True)
                last=time.monotonic()
    return h.hexdigest()

def find_upload(name,expected):
    roots=list(dict.fromkeys(p.resolve() for p in (Path.cwd(),BASE,BASE/'TEMP-FILE-STATION') if p.is_dir()))
    checked=set()
    for pattern in (name,'*/'+name,'*/*/'+name):
        for root in roots:
            print('查找：',root,'/',pattern,flush=True)
            for candidate in root.glob(pattern):
                if not candidate.is_file():continue
                p=candidate.resolve()
                if p in checked:continue
                checked.add(p);print('找到候选文件：',p,flush=True)
                if digest(p)==expected:return p
                print('  此文件校验值不符，继续查找正确副本。',flush=True)
    raise FileNotFoundError('没有找到完整的正确版本：'+name+'；请上传原包，不要改名或重新压缩')

def unpack(name,target,expected):
    package=find_upload(name,expected)
    print('校验通过，开始解压／核对已有文件：',package,'→',target,flush=True)
    target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(package) as archive:
        assert len(archive.namelist())==len(set(archive.namelist())),'ZIP有重复路径'
        members=archive.infolist();last=time.monotonic()
        for index,info in enumerate(members,1):
            rel=PurePosixPath(info.filename.replace('\\\\','/'))
            assert not rel.is_absolute() and '..' not in rel.parts and not any(':' in part for part in rel.parts)
            assert not stat.S_ISLNK(info.external_attr>>16),'不允许符号链接'
            dest=(target/rel).resolve();assert dest.is_relative_to(target.resolve())
            if info.is_dir():dest.mkdir(parents=True,exist_ok=True);continue
            if info.file_size>=32*1024*1024:print('处理大文件：',info.filename,flush=True)
            content=archive.read(info)
            if dest.exists():assert digest(dest)==hashlib.sha256(content).hexdigest(),'已有不同文件：'+str(dest)
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                temp=dest.with_name(dest.name+'.upload-partial');temp.write_bytes(content);temp.replace(dest)
            if index%100==0 or index==len(members) or time.monotonic()-last>=3:
                print('  解压／核对进度：',index,'/',len(members),flush=True);last=time.monotonic()

print('[1/4] 准备实验代码',flush=True)
unpack('KFE_MD_Resolution_Code.zip',PROJECT,'CODE_HASH')
assert digest(PROJECT/'experiment.json')=='REFERENCE_HASH','配置版本不同'
reference=json.loads((PROJECT/'experiment.json').read_text())
for name,expected in reference['code_sha256'].items():assert digest(PROJECT/name)==expected,'代码版本不同：'+name
print('[2/4] 核对KFE数据目录：',DATA,flush=True)
if not (DATA/'dataset.json').is_file():unpack('KFE_PAI_v2.zip',DATA,reference['labeled_bundle_sha256'])
assert digest(DATA/'dataset.json')==reference['labeled_dataset_sha256'],'数据版本不同'
print('数据目录已找到，版本核对通过。',flush=True)
print('[3/4] 查找并校验M1编码器',flush=True)
info=reference['initializations']['md']
INITIAL=None
for folder in (BASE/'fitguide_md_m1/runs/md_seed42',BASE/'fitguide_md_m2/restored_m1/md_seed42',PROJECT/'restored_m1/md_seed42'):
    if (folder/info['file']).is_file() and digest(folder/info['file'])==info['sha256']:INITIAL=folder;break
if INITIAL is None:
    print('没有找到可复用编码器，将从旧权重包恢复。',flush=True)
    unpack('md_seed42_epoch20_weights.zip',PROJECT/'restored_m1',reference['m1_weights_bundle_sha256'])
    INITIAL=PROJECT/'restored_m1/md_seed42'
print('[4/4] 查找并校验M2的112组模型',flush=True)
BASELINE=None
for path in (BASE/'fitguide_md_m2/runs/m2_seed42/md/best_epoch13.pt',PROJECT/'restored_m2/m2_seed42/md/best.pt'):
    if path.is_file() and digest(path)==reference['baseline']['checkpoint_sha256']:BASELINE=path;break
if BASELINE is None:
    print('没有找到可复用的112组模型，将从旧权重包恢复。',flush=True)
    unpack('m2_seed42_weights.zip',PROJECT/'restored_m2',reference['m2_weights_bundle_sha256'])
    BASELINE=PROJECT/'restored_m2/m2_seed42/md/best.pt'
assert digest(BASELINE)==reference['baseline']['checkpoint_sha256']
print('第一节完成。代码：',PROJECT,'\\n视频：',DATA,'\\nMD编码器：',INITIAL,'\\n112组：',BASELINE,flush=True)
'''.replace('CODE_HASH', code_sha).replace('REFERENCE_HASH', reference_sha))
    md('## 2. 复用环境\n优先使用此前KFE环境；保持原PyTorch镜像。不同版本可能改变分类头初始化，正式检查会阻止不公平的历史对照。')
    code('''probe="import torch,torchvision,cv2,numpy,sklearn;print('torch:',torch.__version__);print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
VENV_PY=None
for p in (DATA/'.venv/bin/python',BASE/'fitguide_md_m1/.venv/bin/python',PROJECT/'.venv/bin/python',Path(sys.executable)):
    if p.is_file():
        r=subprocess.run([str(p),'-c',probe],capture_output=True,text=True)
        if r.returncode==0:VENV_PY=p;print(r.stdout);break
if VENV_PY is None:
    subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(PROJECT/'.venv')],check=True)
    VENV_PY=PROJECT/'.venv/bin/python'
    subprocess.run([str(VENV_PY),'-m','pip','install','-r',str(PROJECT/'requirements.txt')],check=True)
SCRIPT=PROJECT/'train_md_resolution.py'
def run(*arguments):
    return subprocess.run([str(VENV_PY),'-u',str(SCRIPT),*map(str,arguments)],check=True,cwd=PROJECT)
''')
    md('## 3. 核对视频及做小规模程序检查\n应核对1378段原片。小检查使用随机权重和极少视频，检查分辨率双组流程，分数没有效果意义。')
    code('''from datetime import datetime
SMOKE=PROJECT/'runs'/('smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
run('audit','--data',DATA,'--output',SMOKE)
SMOKE_ARGS=['--data',DATA,'--output',SMOKE,'--initial-dir',INITIAL,'--baseline-checkpoint',BASELINE,
    '--smoke','--epochs',1,'--frames',4,'--control-size',16,'--size',32,'--batch-size',2,'--workers',0]
run('preflight',*SMOKE_ARGS)
run('run',*SMOKE_ARGS)
print('程序检查完成；正式效果请看下方正式结果。')
''')
    md('## 4. 正式显存检查并查看训练计划\n用真实MD编码器、32帧、160像素、batch 5做两次Adam更新，随后丢弃检查模型。不会改变MD权重或消耗正式训练轮次。显存不足才尝试batch 2，并将计划改为两组都重训。')
    code('''RUN=PROJECT/'runs/resolution_seed42'
MAX_HOURS_PER_RUN=6.0
COMMON=['--data',DATA,'--output',RUN,'--initial-dir',INITIAL,'--baseline-checkpoint',BASELINE,
        '--max-hours',MAX_HOURS_PER_RUN]
run('preflight',*COMMON)
plan=json.loads((RUN/'plan.json').read_text())
print('实际批量：',plan['batch_size'],'；需要训练的尺寸：',plan['train_sizes'])
print('复用历史112组：',plan['reuse_historical_112'])
print('显存检查：',json.dumps(plan['probes'],ensure_ascii=False,indent=2))
print('每组累计预算：',MAX_HOURS_PER_RUN,'小时；预算到达后保留断点，不会自动关闭实例。')
''')
    md('## 5. 后台启动／恢复\n执行后本单元很快结束。断网、关浏览器不影响独立后台任务；云端实例需要保持运行。重复点击会检查运行锁。训练、校准、比较、下肢／背景敏感性检查和打包依次完成。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout)
if state['runner_active']:
    print('后台仍在运行，请执行第6节查看。')
elif state['complete']:
    print('比较已完成，请执行第6、7节。')
else:
    with (RUN/'console.log').open('a') as log:
        process=subprocess.Popen([str(VENV_PY),'-u',str(SCRIPT),'run',*map(str,COMMON)],cwd=PROJECT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('后台PID：',process.pid,'；日志：',RUN/'console.log')
''')
    md('## 6. 查看状态（可重复运行）\n单元格运行结束仅表示状态查询结束。complete为true且后台不再运行才代表全部结束；budget_stopped表示需提高第4节预算后恢复。报错时保留目录并查看日志。')
    code('''run('status','--output',RUN)
if (RUN/'comparison.json').is_file():
    result=json.loads((RUN/'comparison.json').read_text())
    print(json.dumps(result,ensure_ascii=False,indent=2))
elif (RUN/'console.log').is_file():
    with (RUN/'console.log').open() as stream:lines=stream.readlines()
    print(''.join(lines[-12:]))
''')
    md('## 7. 打包并下载\nreports包含两组比较、逐视频漏报清单和开发集粗粒度遮挡诊断；weights包含所选模型。诊断只辅助判断使用了哪些信息，不参与选模型或阈值。下载完成后停止实例。续训断点last_state.pt需另行备份。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout)
assert state['complete'],'实验尚未完成，请查看第6节'
assert not state['runner_active'],'后台仍在打包，请稍后再次执行'
run('export','--output',RUN)
print('云端打包完成；请在左侧文件区右键Download下载到电脑：')
for path in sorted(RUN.parent.glob(RUN.name+'_*.zip')):print(path)
''')
    return dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(
        kernelspec=dict(display_name='Python 3 (ipykernel)', language='python', name='python3'),
        language_info=dict(name='python', version='3.11')))


def build(reports, weights, output):
    output = Path(output)
    if output.exists(): raise ValueError('Use a new kit directory')
    with zipfile.ZipFile(reports) as archive:
        if archive.testzip() is not None: raise ValueError('M2 reports CRC failure')
        source = json.loads(archive.read('m2_seed42/experiment.json'))
        pair = json.loads(archive.read('m2_seed42/pair_summary.json'))
        config = json.loads(archive.read('m2_seed42/md/config.json'))
        summary = json.loads(archive.read('m2_seed42/md/training_summary.json'))
        history = json.loads(archive.read('m2_seed42/md/history.json'))
        predictions = {p:json.loads(archive.read('m2_seed42/md/'+p+'_predictions.json'))
                       for p in ('calibration', 'external_validation')}
    if pair['smoke'] or summary['status'] != 'complete' or summary['completed_epochs'] != 20 or len(history) != 20:
        raise ValueError('Require completed formal M2 control')
    if config['size'] != 112 or config['frames'] != 32 or config['batch_size'] != 5:
        raise ValueError('Require the frozen 112-pixel, 32-frame, batch-5 control')
    for name, expected in config['implementation_sha256'].items():
        if m2.sha256(ROOT/'training'/name) != expected: raise ValueError('M2 helper source drifted: '+name)
    with zipfile.ZipFile(weights) as archive:
        if archive.testzip() is not None: raise ValueError('M2 weights CRC failure')
        content = archive.read('m2_seed42/md/best.pt')
    weight_sha = hashlib.sha256(content).hexdigest()
    if weight_sha != pair['models']['md']['checkpoint_sha256']: raise ValueError('Wrong M2 MD weight')
    checkpoint = torch.load(io.BytesIO(content), map_location='cpu', weights_only=True)
    if checkpoint['config'] != config or checkpoint['epoch'] != pair['results']['md']['selected_epoch']:
        raise ValueError('M2 checkpoint configuration differs')
    cutoff = m2.base.select_threshold(predictions['calibration'])
    if cutoff != pair['results']['md']['threshold']: raise ValueError('M2 threshold mismatch')
    for part in predictions:
        if m2.targeted_metrics(predictions[part], cutoff) != pair['results']['md'][part]:
            raise ValueError('M2 saved metrics do not reproduce')
    roi = json.loads((ROOT/'data/exports/kfe_e1/e1_reference.json').read_text(encoding='utf-8'))
    if not roi['roi_review']['reviewed']: raise ValueError('Development person regions not reviewed')
    reference = dict(source, protocol=PROTOCOL, source_m2_protocol=source['protocol'],
        baseline=dict(config=config, evaluation=pair['results']['md'], predictions=predictions,
                      checkpoint_sha256=weight_sha, selected_epoch=checkpoint['epoch'], history=history),
        m2_weights_bundle_sha256=m2.sha256(weights), source_reports_sha256=m2.sha256(reports),
        diagnostic_cases=[{k:r[k] for k in ('id', 'sha256', 'roi')} for r in roi['cohort']],
        diagnostic_roi_review=roi['roi_review'], code_sha256={n:m2.sha256(ROOT/'training'/n) for n in FILES})
    output.mkdir(parents=True)
    m2.write_json(output/'experiment.json', reference)
    package = output/'KFE_MD_Resolution_Code.zip'
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES: archive.write(ROOT/'training'/name, name)
        archive.write(output/'experiment.json', 'experiment.json')
        archive.write(ROOT/'docs/MD分辨率对照实验.md', 'README.md')
        archive.writestr('requirements.txt', 'numpy==1.26.4\nopencv-python-headless==4.11.0.86\nscikit-learn==1.5.2\n')
    with zipfile.ZipFile(package) as archive:
        if archive.testzip() is not None: raise ValueError('Code ZIP CRC failure')
    book = notebook(m2.sha256(package), m2.sha256(output/'experiment.json'))
    for cell in book['cells']:
        if cell['cell_type'] == 'code': compile(''.join(cell['source']), 'M3.ipynb', 'exec')
    m2.write_json(output/'KFE_MD_Resolution.ipynb', book)
    result = dict(package=str(package), bytes=package.stat().st_size, sha256=m2.sha256(package),
                  notebook=str(output/'KFE_MD_Resolution.ipynb'), trained=False, uploaded=False,
                  historical_baseline_verified=True, baseline_epoch=checkpoint['epoch'], diagnostic_cases=len(roi['cohort']))
    m2.write_json(output/'kit_audit.json', result)
    print(json.dumps(result)); return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, default=Path('C:/Users/18928/Downloads/m2_seed42_reports.zip'))
    parser.add_argument('--weights', type=Path, default=Path('C:/Users/18928/Downloads/m2_seed42_weights.zip'))
    parser.add_argument('--output', type=Path, default=ROOT/'data/exports/kfe_md_resolution')
    args = parser.parse_args(); build(args.reports, args.weights, args.output)
