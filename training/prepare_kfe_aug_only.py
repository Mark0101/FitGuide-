"""Make a small, private experiment kit reusing the already-uploaded v2 media."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from .prepare_kfe_modelscope import PROJECT
from .train_kfe_video_v2 import partition_fingerprints, sha256


def make_notebook(digest):
    cells = []
    def add(kind, text):
        cell = {'cell_type': kind, 'id': f'aug-pair-{len(cells):02d}', 'metadata': {},
                'source': text.splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    def md(text): add('markdown', text)
    def code(text): add('code', text)
    md('''# KFE：仅比较额外离线增强

上传 `KFE_AugOnly_Code.zip` 和本 Notebook。复用云端 `/mnt/workspace/fitguide_kfe_v2` 的视频与第一版初始权重，不必再次上传1GB数据。

两组从同一份第一版第8轮最佳权重开始，均新建优化器、最多训练4轮。A只用原片；B在同一来源的原片和离线增强副本之间轮换。两组每轮都遍历794个原片来源，使用相同时间窗口、随机种子、学习率、损失和验证规则。

原片组仍保留第一版自带的随机亮度/水平翻转；本实验检验的是额外611段离线增强的作用。沿用第一版单片段训练、滑窗最高分预测、类别权重和开发集AP选轮次，不使用第二版的6片段联合损失、时长权重或top2汇总。

目标仍是错误类精确率≥85%、召回率≥70%，不是已有成绩。243段valid已经用于此前分析，本轮只做开发对照，正式test未使用。
''')
    md('## 1. 找到小代码包、解包并确认旧数据\n支持把文件上传在当前Notebook旁边、工作目录、文件中转站或第一版runs文件夹。新代码解压到独立目录。')
    code("""from pathlib import Path
import hashlib, json, os, stat, subprocess, sys, zipfile
BASE = Path('/mnt/workspace')
NAME = 'KFE_AugOnly_Code.zip'
candidates = [Path.cwd()/NAME, BASE/NAME, BASE/'TEMP-FILE-STATION'/NAME,
              BASE/'fitguide_kfe_v1/runs'/NAME]
UPLOAD = next((p for p in candidates if p.is_file()), None)
assert UPLOAD is not None, '未找到代码包，请把它放到当前Notebook旁边，或修改UPLOAD为实际路径'
PROJECT = BASE / 'fitguide_kfe_aug_only'
SOURCE = BASE / 'fitguide_kfe_v2'
EXPECTED_SHA256 = '"""+digest+"""'
assert hashlib.sha256(UPLOAD.read_bytes()).hexdigest() == EXPECTED_SHA256, '代码包不完整或版本不同'
marker = PROJECT / '.bundle-complete'
if marker.exists():
    assert marker.read_text() == EXPECTED_SHA256, '代码目录已有其他版本，请先检查'
else:
    assert not PROJECT.exists(), '发现已有或未完成的实验目录，请检查，不覆盖'
    with zipfile.ZipFile(UPLOAD) as archive:
        for item in archive.infolist():
            assert (PROJECT/item.filename).resolve().is_relative_to(PROJECT.resolve()), 'ZIP路径不安全'
            assert not stat.S_ISLNK(item.external_attr >> 16), 'ZIP不应包含符号链接'
        assert archive.testzip() is None, '代码包CRC失败'
        archive.extractall(PROJECT)
    marker.write_text(EXPECTED_SHA256)
assert (SOURCE/'dataset.json').is_file(), '需要先恢复第二版已解压的数据目录；可在旧的第二版Notebook重新执行第1节解压'
reference = json.loads((PROJECT/'experiment.json').read_text())
assert hashlib.sha256((SOURCE/'dataset.json').read_bytes()).hexdigest() == reference['source_dataset_sha256'], '复用的数据版本不一致'
print('代码目录：', PROJECT)
print('复用数据目录：', SOURCE)
""")
    md('## 2. 检查环境与GPU\n优先复用第二版已经检查通过的虚拟环境，避免重复安装。只有旧环境不存在时才建立新的环境。')
    code("""VENV_PY = SOURCE / '.venv/bin/python'
if not VENV_PY.is_file():
    VENV_PY = PROJECT / '.venv/bin/python'
    if not VENV_PY.is_file():
        subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(PROJECT/'.venv')], check=True)
    subprocess.run([str(VENV_PY), '-m', 'pip', 'install', '-r', str(PROJECT/'requirements.txt')], check=True)
probe = "import torch,torchvision,cv2,sklearn; print('torch:',torch.__version__); print('torchvision:',torchvision.__version__); print('opencv:',cv2.__version__); print('sklearn:',sklearn.__version__); print('GPU available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
subprocess.run([str(VENV_PY), '-c', probe], check=True)
SCRIPT = PROJECT / 'train_kfe_aug_only.py'
def run(*arguments):
    subprocess.run([str(VENV_PY), '-u', str(SCRIPT), *map(str, arguments)], check=True, cwd=PROJECT)
""")
    md('## 3. 校验复用数据和分组\n应核验1,989段文件，每组每轮有效来源794个，其中有错535、无此项错误259。增强副本不会改变两组的类别比例或更新步数。')
    code("run('audit', '--data', SOURCE)\n")
    md('## 4. 小规模双组检查\n随机权重，每组只取极少量视频，检查训练、保存、校准与成对评价。smoke指标不是模型效果。')
    code("""from datetime import datetime
SMOKE = PROJECT / 'runs' / ('smoke_pair_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
for arm in ('original', 'augmented'):
    run('train', '--data', SOURCE, '--output', SMOKE/arm, '--arm', arm, '--smoke',
        '--epochs', 1, '--frames', 4, '--size', 32, '--batch-size', 2, '--workers', 0)
run('evaluate-pair', '--data', SOURCE, '--output', SMOKE, '--smoke')
print('双组程序检查完成，仅供检查：', SMOKE)
""")
    md('''## 5. 固定两组共用设置

A与B各训练4轮，总共最多8轮，单轮按第一版每视频一个片段处理。两组使用同一份KFE权重初始化，优化器均重新建立，不能只让增强组多训练几轮后与旧分数比较。

下列参数只在这里设置一次，两组共用。A10先保持batch size=4；若出现显存问题，调整后两组都必须用同一设置重新开始。当前版本不自动续训、不覆盖已有输出。
''')
    code("""probe = "import torch; c=torch.load('baseline_best.pt',map_location='cpu',weights_only=True); assert not c['config']['smoke']; assert torch.cuda.is_available(), '正式训练需要GPU'; print('Shared initial KFE epoch:',c['epoch'])"
subprocess.run([str(VENV_PY), '-c', probe], check=True, cwd=SOURCE)
PAIR = PROJECT / 'runs' / ('aug_only_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
EPOCHS = 4
BATCH_SIZE = 4
COMMON = ['--data', SOURCE, '--epochs', EPOCHS, '--batch-size', BATCH_SIZE]
print('本次成对实验目录，请保留：', PAIR)
""")
    md('## 6. 训练A：原片对照组\n只使用794段原片，仍保留第一版已有的在线亮度和翻转增强。每50批输出进度，按开发集AP选最佳轮次。')
    code("run('train', *COMMON, '--output', PAIR/'original', '--arm', 'original')\n")
    md('## 7. 训练B：额外离线增强组\n每轮同样遍历794个来源，来源顺序、时间采样和在线变换与A一致，只把部分原片轮换为已有离线增强副本。类别权重仍按535/259个原片计算。')
    code("run('train', *COMMON, '--output', PAIR/'augmented', '--arm', 'augmented')\n")
    md('## 8. 冻结后成对比较\n先检查两组设置是否一致，再用各自仅在校准集选择的阈值评价已使用的243段valid。已完成的评价读取原结果，不重新挑阈值。此处不是盲测。')
    code("""run('evaluate-pair', '--data', SOURCE, '--output', PAIR)
summary = json.loads((PAIR/'pair_summary.json').read_text())
print(json.dumps(summary, ensure_ascii=False, indent=2))
print('B减A的变化：', summary['augmented_minus_original'])
plot = '''import json,sys,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(sys.argv[1]); f,axes=plt.subplots(1,2,figsize=(10,3.5))
for arm in ('original','augmented'):
    h=json.loads((p/arm/'history.json').read_text())
    x=[r['epoch'] for r in h]
    axes[0].plot(x,[r['loss'] for r in h],marker='o',label=arm)
    axes[1].plot(x,[r['development']['average_precision'] for r in h],marker='o',label=arm)
axes[0].set(xlabel='Epoch',ylabel='Training loss'); axes[1].set(xlabel='Epoch',ylabel='Development AP',ylim=(0,1))
for axis in axes: axis.legend()
f.tight_layout(); f.savefig(p/'curves.png',dpi=120); plt.close(f)
'''
subprocess.run([str(VENV_PY), '-c', plot, str(PAIR)], check=True)
from IPython.display import Image, display
display(Image(filename=str(PAIR/'curves.png')))
""")
    md('## 9. 打包下载两组结果\n云端生成ZIP后，在左侧文件区右键Download，确认下载到电脑后停止实例。结果包含两组权重，文件会比单组结果更大。')
    code("""RESULTS = PAIR.with_suffix('.zip')
TEMP = PAIR.with_suffix('.partial.zip')
assert not RESULTS.exists() and not TEMP.exists(), '结果包已存在，请检查并下载已有文件'
with zipfile.ZipFile(TEMP, 'w', compression=zipfile.ZIP_STORED) as archive:
    for path in PAIR.rglob('*'):
        if path.is_file(): archive.write(path, path.relative_to(PAIR.parent))
    archive.write(SOURCE/'dataset.json', PAIR.name+'/dataset.json')
    for name in ('experiment.json','train_kfe_aug_only.py','train_kfe_video.py','train_kfe_video_v2.py','requirements.txt','README.md'):
        archive.write(PROJECT/name, PAIR.name+'/'+name)
with zipfile.ZipFile(TEMP) as archive:
    assert archive.testzip() is None, '结果包CRC失败'
TEMP.replace(RESULTS)
print('云端打包完成，请下载到电脑：', RESULTS)
""")
    return {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
            'metadata': {'kernelspec': {'display_name': 'Python 3 (ipykernel)', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.11'}}}


def build(source_bundle, output):
    output = Path(output)
    if output.exists():
        raise ValueError('Output already exists; use a new kit directory')
    with zipfile.ZipFile(source_bundle) as archive:
        raw = archive.read('dataset.json')
        data = json.loads(raw)
        original = [r for r in data['samples'] if not r['augmentation']]
        if data.get('protocol') != 'kfe_video_v2' or data['formal_test_included']:
            raise ValueError('Expected the verified v2 train/valid data bundle')
        if partition_fingerprints(original) != data['baseline_partition_fingerprints']:
            raise ValueError('Original partitions differ from the frozen baseline')
        digest = hashlib.sha256()
        with archive.open('baseline_best.pt') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        if digest.hexdigest() != data['initial_checkpoint_sha256']:
            raise ValueError('Source initial checkpoint checksum mismatch')
        baseline_reference = json.loads(archive.read('baseline_reference.json'))
    reference = {'protocol': 'kfe_saved_augmentation_pair',
                 'source_dataset_sha256': hashlib.sha256(raw).hexdigest(),
                 'initial_checkpoint_sha256': data['initial_checkpoint_sha256'],
                 'initial_v1_epoch': baseline_reference['selected_v1_epoch'],
                 'source_bundle_name': Path(source_bundle).name,
                 'source_videos': len(data['samples']), 'source_fit_available': data['counts']['fit'],
                 'effective_fit_parents_each_arm': sum(r['partition'] == 'fit' for r in original),
                 'formal_test_included': False, 'comparison_is_blind': False,
                 'historical_v1_result': baseline_reference['external_validation']}
    output.mkdir(parents=True)
    target = output/'KFE_AugOnly_Code.zip'
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('experiment.json', json.dumps(reference, ensure_ascii=False, indent=2))
        for name in ('train_kfe_aug_only.py', 'train_kfe_video.py', 'train_kfe_video_v2.py'):
            archive.write(PROJECT/'training'/name, name)
        archive.write(PROJECT/'training/requirements_kfe_video.txt', 'requirements.txt')
        archive.write(PROJECT/'docs/KFE增强单因素对照.md', 'README.md')
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != 6:
            raise ValueError('Code kit CRC or file count failed')
    digest = sha256(target)
    notebook = make_notebook(digest)
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code': compile(''.join(cell['source']), 'KFE_AugOnly.ipynb', 'exec')
    (output/'KFE_AugOnly.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding='utf-8')
    audit = {'archive': str(target), 'bytes': target.stat().st_size, 'sha256': digest,
             'reuses_existing_v2_data': True, 'reference': reference,
             'uploaded': False, 'real_training_started': False}
    (output/'kit_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(audit), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-bundle', type=Path, default=PROJECT/'data/exports/pai_kfe_v2/KFE_PAI_v2.zip')
    parser.add_argument('--output', type=Path, default=PROJECT/'data/exports/kfe_aug_only')
    args = parser.parse_args()
    build(args.source_bundle, args.output)


if __name__ == '__main__':
    main()
