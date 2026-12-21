"""Package M1 code, official initialization and a PAI Notebook; reuse the frozen M0 media."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

try:
    from .md_data import sha256, write_json
    from .train_md import KINETICS_SHA, PROTOCOL, AUGMENTATION
except ImportError:
    from md_data import sha256, write_json
    from train_md import KINETICS_SHA, PROTOCOL, AUGMENTATION

ROOT = Path(__file__).resolve().parents[1]


def make_notebook(code_sha, data_sha):
    cells = []
    def add(kind, source):
        cell = dict(cell_type=kind, id=f'md-m1-{len(cells):02d}', metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code': cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    def md(source): add('markdown', source)
    def code(source): add('code', source)
    md('''# FitGuide M1：运动解耦（MD）核心复现

上传三个文件：`KFE_MD_M0_Data.zip`（约1.1GB）、`KFE_MD_M1_Code.zip`（含官方Kinetics初始权重，约126MB）和本 Notebook。按节运行，先检查第4节的三元组预览。

本次学习的是动作表示：A=前半周期，P=A的独立增强，N=后半周期。随机将A/P一起倒序，或将N倒序，对齐整体运动方向；使用论文的距离比损失。没有KFE错误标签，不输出错误召回率。M2再验证是否有助于KFE分类。

正式设置：R(2+1)D-18、每半16帧、112×112完整画面缩放补边、全骨干训练、Adam 0.0001、batch size 5、最多20轮。默认累计4小时预算，每轮结束检查，最多超出一轮。中断从最近完整轮次恢复，不保留未完成轮次。当前实例是否继续计费以PAI控制台为准。
''')
    md('## 1. 找到上传文件并校验解包\n支持当前Notebook旁、工作目录、文件中转站及工作目录下两层子目录。代码和数据分目录保留。')
    code('''from pathlib import Path, PurePosixPath
import hashlib, json, stat, subprocess, sys, zipfile
BASE = Path('/mnt/workspace')
PROJECT = BASE/'fitguide_md_m1'
DATA = BASE/'fitguide_md_m0'
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def uploaded(name):
    roots = [Path.cwd(), BASE, BASE/'TEMP-FILE-STATION']
    found = []
    for root in roots:
        if root.is_dir():
            for pattern in (name, '*/'+name, '*/*/'+name):
                found.extend(p.resolve() for p in root.glob(pattern) if p.is_file())
    paths = sorted(set(found))
    assert paths, f'未找到{name}。请在左侧文件区确认文件，或直接修改上传路径。'
    print(name, '使用：', paths[0])
    return paths[0]
def unpack(name, target, expected):
    marker = target/'.bundle-complete'
    if marker.is_file():
        assert marker.read_text().strip()==expected, '已有其他版本，请保留旧目录并使用新目录'
        print('复用已解包目录：',target)
        return
    upload = uploaded(name)
    assert digest(upload)==expected, '上传文件校验失败：'+name
    target.mkdir(parents=True,exist_ok=True)
    # Allow retry after interrupted extraction; only identical existing files may be reused.
    with zipfile.ZipFile(upload) as archive:
        assert len(archive.namelist())==len(set(archive.namelist())), 'ZIP包含重复文件名'
        for item in archive.infolist():
            path = PurePosixPath(item.filename.replace('\\\\','/'))
            assert not path.is_absolute() and '..' not in path.parts and not any(':' in p for p in path.parts), 'ZIP路径不安全'
            assert not stat.S_ISLNK(item.external_attr>>16), 'ZIP不可包含符号链接'
            destination = (target/path).resolve()
            assert destination.is_relative_to(target.resolve()), 'ZIP越界'
            if item.is_dir(): destination.mkdir(parents=True,exist_ok=True); continue
            content = archive.read(item)  # Includes CRC verification.
            if destination.exists():
                assert digest(destination)==hashlib.sha256(content).hexdigest(), '已有文件不一致，请保留并检查：'+str(destination)
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                temporary = destination.with_name(destination.name+'.upload-partial')
                temporary.write_bytes(content); temporary.replace(destination)
    marker.write_text(expected)
unpack('KFE_MD_M1_Code.zip', PROJECT, 'CODE_SHA')
unpack('KFE_MD_M0_Data.zip', DATA, 'DATA_SHA')
reference = json.loads((PROJECT/'experiment.json').read_text())
assert digest(DATA/'dataset.json')==reference['dataset_sha256'], 'M0清单版本不同'
for name, expected in reference['code_sha256'].items():
    assert digest(PROJECT/name)==expected, '代码被修改或版本不同：'+name
assert digest(PROJECT/'r2plus1d_18-91a641e6.pth')==reference['initialization_sha256']
print('代码：',PROJECT,'数据：',DATA)
'''.replace('CODE_SHA', code_sha).replace('DATA_SHA', data_sha))
    md('## 2. 检查已有环境\n复用此前KFE已验证环境；缺少依赖时才创建新环境。不会替换GPU版torch/torchvision。')
    code('''probe = "import torch,torchvision,cv2,numpy,matplotlib; print('torch:',torch.__version__); print('torchvision:',torchvision.__version__); print('numpy:',numpy.__version__); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
candidates = [BASE/'fitguide_kfe_v2/.venv/bin/python', PROJECT/'.venv/bin/python', Path(sys.executable)]
VENV_PY = None
for candidate in candidates:
    if not candidate.is_file(): continue
    result = subprocess.run([str(candidate),'-c',probe],text=True,capture_output=True)
    if result.returncode==0:
        VENV_PY=candidate; print(result.stdout); break
if VENV_PY is None:
    VENV_PY=PROJECT/'.venv/bin/python'
    if not VENV_PY.is_file(): subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(PROJECT/'.venv')],check=True)
    subprocess.run([str(VENV_PY),'-m','pip','install','-r',str(PROJECT/'requirements.txt')],check=True)
    subprocess.run([str(VENV_PY),'-c',probe],check=True)
SCRIPT=PROJECT/'train_md.py'
def run(*arguments):
    subprocess.run([str(VENV_PY),'-u',str(SCRIPT),*map(str,arguments)],check=True,cwd=PROJECT)
''')
    md('## 3. 核验数据\n预期3422段：3080段SSL训练、342段SSL监控。不得混入KFE错误标签。')
    code("run('audit','--data',DATA)\n")
    md('## 4. 查看真实三元组\n每张图中A/P来自同一前半周期，N来自后半周期；空间变换在整段内保持一致，三路独立抽取。倒序的是A/P一组或N一组。先查看是否覆盖人体运动。')
    code('''PREVIEW=PROJECT/'triplet_preview'
if not PREVIEW.exists(): run('preview','--data',DATA,'--output',PREVIEW)
from IPython.display import Image, display
for path in sorted(PREVIEW.glob('*.jpg')): display(Image(filename=str(path)))
''')
    md('## 5. 小规模程序检查\n随机权重、4帧、32像素、极少量视频，只验证训练与保存，不代表MD效果。')
    code('''from datetime import datetime
SMOKE=PROJECT/'runs'/('smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
run('train','--data',DATA,'--output',SMOKE,'--smoke','--epochs',1,
    '--frames',4,'--size',32,'--batch-size',2,'--workers',0)
print('程序检查完成：',SMOKE)
''')
    md('## 6. 正式MD预训练\n固定目录防止误重复启动；再次运行此节会从最近完整轮次恢复。已完成20轮时直接读取已有结果。默认4小时累计预算可改MAX_HOURS，但不要同时改变模型/采样/优化设置来续训。')
    code('''subprocess.run([str(VENV_PY),'-c',"import torch; assert torch.cuda.is_available(), '正式训练需要GPU'"],check=True)
RUN=PROJECT/'runs/md_seed42'
MAX_HOURS=4.0
arguments=['train','--data',DATA,'--output',RUN,'--epochs',20,'--batch-size',5,
           '--workers',2,'--frames',16,'--size',112,'--lr',0.0001,'--max-hours',MAX_HOURS]
if (RUN/'last_state.pt').is_file(): arguments.append('--resume')
run(*arguments)
print('正式实验目录：',RUN)
''')
    md('## 7. 查看结果\n这里的rank_accuracy是三元组距离排序比例，绝不是健身错误分类准确率。损失/距离/特征方差用于监控训练，KFE召回率留到M2验证。')
    code('''summary=json.loads((RUN/'summary.json').read_text())
print(json.dumps(summary,ensure_ascii=False,indent=2))
plot = """import json,sys,matplotlib
matplotlib.use('Agg')
from pathlib import Path
import matplotlib.pyplot as plt
p=Path(sys.argv[1]); h=json.loads((p/'history.json').read_text()); x=[r['epoch'] for r in h]
fig,axes=plt.subplots(1,3,figsize=(13,3.5))
axes[0].plot(x,[r['training']['loss'] for r in h],label='train')
axes[0].plot(x,[r['ssl_validation']['loss'] for r in h],label='fixed SSL validation')
axes[0].set(xlabel='Epoch',ylabel='Distance-ratio loss'); axes[0].legend()
axes[1].plot(x,[r['ssl_validation']['rank_accuracy'] for r in h]);axes[1].set(xlabel='Epoch',ylabel='SSL triplet rank accuracy',ylim=(0,1))
axes[2].plot(x,[r['ssl_validation']['embedding_std'] for r in h]);axes[2].set(xlabel='Epoch',ylabel='Embedding std (collapse monitor)')
fig.tight_layout();fig.savefig(p/'curves.png',dpi=130);plt.close(fig)
"""
subprocess.run([str(VENV_PY),'-c',plot,str(RUN)],check=True)
display(Image(filename=str(RUN/'curves.png')))
''')
    md('## 8. 打包并下载\n下载reports和weights两个ZIP给我分析。weights包含初始骨干和选中的MD骨干，供M2公平对照。云端last_state.pt还包含优化器，用于续训；如需保留续训能力，也请单独下载它。生成ZIP不等于已下载到电脑，确认下载成功后再停止实例。')
    code("run('export','--output',RUN)\nprint('请在左侧文件区下载：', *sorted(RUN.parent.glob(RUN.name+'_epoch*_*.zip')),sep='\\n')\n")
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(kernelspec=dict(display_name='Python 3 (ipykernel)', language='python', name='python3'),language_info=dict(name='python',version='3.11')))


def build(data_bundle, initial, output):
    output = Path(output)
    if output.exists(): raise ValueError('M1 export exists; preserve it and use a new kit directory')
    if sha256(initial) != KINETICS_SHA: raise ValueError('Wrong official initialization')
    with zipfile.ZipFile(data_bundle) as archive:
        manifest = archive.read('dataset.json')
    dataset = json.loads(manifest)
    if dataset['protocol'] != 'fitness_aqa_md_m0' or not dataset['visual_review_passed']:
        raise ValueError('Expected the reviewed M0 bundle')
    if any('label' in r or 'intervals' in r for r in dataset['samples']): raise ValueError('Error labels in SSL data')
    code_files = ['train_md.py', 'md_data.py']
    reference = dict(protocol=PROTOCOL, dataset_sha256=hashlib.sha256(manifest).hexdigest(),
                     data_bundle_sha256=sha256(data_bundle), initialization_sha256=KINETICS_SHA,
                     code_sha256={name:sha256(ROOT/'training'/name) for name in code_files},
                     augmentation=AUGMENTATION, paper='https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136980104.pdf',
                     reproduction='core mechanism; explicit custom preprocessing and augmentation ranges',
                     formal_test_used=False, downstream_KFE_used=False)
    output.mkdir(parents=True)
    write_json(output/'experiment.json', reference)
    target = output/'KFE_MD_M1_Code.zip'
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_STORED) as archive:
        for name in code_files: archive.write(ROOT/'training'/name, name)
        archive.write(initial, 'r2plus1d_18-91a641e6.pth')
        archive.write(output/'experiment.json', 'experiment.json')
        archive.write(ROOT/'docs/MD_M1训练说明.md', 'README.md')
        archive.writestr('requirements.txt', 'numpy==1.26.4\nopencv-python-headless==4.11.0.86\nmatplotlib>=3.8,<4\n')
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None: raise ValueError('M1 code kit CRC failure')
    notebook = make_notebook(sha256(target), reference['data_bundle_sha256'])
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code': compile(''.join(cell['source']), 'KFE_MD_M1.ipynb', 'exec')
    write_json(output/'KFE_MD_M1.ipynb', notebook)
    report = dict(code_archive=str(target), bytes=target.stat().st_size, sha256=sha256(target),
                  data_bundle=str(data_bundle), notebook=str(output/'KFE_MD_M1.ipynb'),
                  real_pretraining_started=False, uploaded=False, reference=reference)
    write_json(output/'kit_audit.json', report)
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-bundle', type=Path, default=ROOT/'data/exports/kfe_md_m0/KFE_MD_M0_Data.zip')
    parser.add_argument('--initial', type=Path, default=ROOT/'models/md_m1/r2plus1d_18-91a641e6.pth')
    parser.add_argument('--output', type=Path, default=ROOT/'data/exports/kfe_md_m1')
    args = parser.parse_args()
    build(args.data_bundle, args.initial, args.output)
