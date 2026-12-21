"""Build the private PAI v2 experiment from the frozen v1 result and fit variants."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import torch

from .prepare_kfe_modelscope import PROJECT, prepare_samples
from .train_kfe_video_v2 import partition_fingerprints, sha256


def select_augmentations(originals, manifest, root):
    parents = {r['id']: r for r in originals}
    root = Path(root).resolve()
    result = []
    for source in manifest:
        if source['recipe'] == 'original':
            continue
        if source['parent_id'] not in parents:
            raise ValueError('Unknown augmentation parent: '+source['parent_id'])
        parent = parents[source['parent_id']]
        if (int(source['export_label']) != parent['label'] or source['group_id'] != parent['group']
                or source['parent_sha256'] != parent['sha256']):
            raise ValueError('Augmentation provenance does not match its parent')
        if parent['partition'] != 'fit':
            continue
        path = (root/source['output_path'].replace('\\', '/')).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Augmented video missing or outside source directory')
        if sha256(path) != source['output_sha256']:
            raise ValueError('Augmented video checksum mismatch: '+source['sample_id'])
        duration, fps = float(source['duration']), float(source['fps'])
        if (fps != parent['fps'] or abs(duration-parent['duration']) > 1/fps+1e-6
                or json.loads(source['original_intervals']) != parent['original_intervals']
                or float(source['export_window_start']) != parent['export_start_in_original']
                or float(source['export_window_end']) != parent['export_end_in_original']):
            raise ValueError('Augmentation timing or annotations changed')
        row = {k: v for k, v in parent.items() if k != '_source'}
        row.update(id='aug:'+source['sample_id'], parent_id=parent['id'], augmentation=True,
                   recipe=source['recipe'], path='videos/'+path.name, duration=duration,
                   sha256=source['output_sha256'], _source=str(path))
        result.append(row)
    return result


def make_notebook(bundle_sha256):
    cells = []
    def md(source):
        cells.append({'cell_type': 'markdown', 'id': f'kfe-v2-{len(cells):02d}',
                      'metadata': {}, 'source': source.splitlines(keepends=True)})
    def code(source):
        cells.append({'cell_type': 'code', 'id': f'kfe-v2-{len(cells):02d}',
                      'execution_count': None, 'metadata': {}, 'outputs': [],
                      'source': source.splitlines(keepends=True)})
    md('''# KFE 第二版实验：阿里云 PAI-DSW

上传本 Notebook 和 `KFE_PAI_v2.zip` 到 `/mnt/workspace`，按顺序运行。使用 A10、PyTorch 2.3.1 / CUDA 12.1 / Python 3.11 的现有环境即可。

本版从上一版 KFE 最佳权重继续训练：固定6个片段、视频与错误时段联合监督、原片/增强版按来源轮换、按标签和时长加权。目标仍为错误类精确率≥85%、召回率≥70%，不是已有成绩。

1,405段 fit 文件来自794个原片，新增611段增强；开发170、校准171、已使用valid对照243段保持原片。正式 test 未打包。valid已参与上一轮分析，本轮对照不能作为盲测验收。
''')
    md('## 1. 校验上传并解包\n只创建新目录 `fitguide_kfe_v2`，保留第一版文件。')
    code("""from pathlib import Path
import hashlib, json, os, stat, subprocess, sys, zipfile
BASE = Path('/mnt/workspace')
UPLOAD = BASE / 'KFE_PAI_v2.zip'
PROJECT = BASE / 'fitguide_kfe_v2'
EXPECTED_SHA256 = '"""+bundle_sha256+"""'
assert UPLOAD.is_file(), f'请先上传：{UPLOAD}'
digest = hashlib.sha256()
with UPLOAD.open('rb') as stream:
    for block in iter(lambda: stream.read(1024*1024), b''):
        digest.update(block)
assert digest.hexdigest() == EXPECTED_SHA256, '上传包不完整或与本 Notebook 版本不同'
marker = PROJECT / '.bundle-complete'
if marker.exists():
    assert marker.read_text() == EXPECTED_SHA256, '该目录已有其他实验版本，请先检查'
    print('同一训练包已经解压，保留现有文件。')
else:
    assert not PROJECT.exists(), '发现未完成的实验目录，请先检查，不覆盖已有文件'
    with zipfile.ZipFile(UPLOAD) as archive:
        for info in archive.infolist():
            destination = (PROJECT / info.filename).resolve()
            assert destination.is_relative_to(PROJECT.resolve()), 'ZIP 路径不安全'
            assert not stat.S_ISLNK(info.external_attr >> 16), 'ZIP 不应包含符号链接'
        assert archive.testzip() is None, 'ZIP 完整性检查失败'
        archive.extractall(PROJECT)
    marker.write_text(EXPECTED_SHA256)
print(json.dumps(json.loads((PROJECT/'dataset.json').read_text())['counts'], ensure_ascii=False, indent=2))
""")
    md('## 2. 准备环境并确认 GPU\n复用镜像自带的 torch/torchvision，不替换 CUDA。依赖安装在本实验自己的虚拟环境中。')
    code("""VENV_PY = PROJECT / '.venv/bin/python'
if not VENV_PY.exists():
    subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(PROJECT/'.venv')], check=True)
subprocess.run([str(VENV_PY), '-m', 'pip', 'install', '-r', str(PROJECT/'requirements.txt')], check=True)
probe = "import torch,torchvision; print('torch:',torch.__version__); print('torchvision:',torchvision.__version__); print('GPU available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
subprocess.run([str(VENV_PY), '-c', probe], check=True)
SCRIPT = PROJECT / 'train_kfe_video_v2.py'
def run(*arguments):
    subprocess.run([str(VENV_PY), '-u', str(SCRIPT), *map(str, arguments)], check=True, cwd=PROJECT)
""")
    md('## 3. 核验视频、分组与上一版权重\n应核验1,989段视频，其中fit为1,405段；原片划分与上一版完全一致。')
    code("run('audit', '--data', PROJECT)\n")
    md('## 4. 小规模程序检查\n随机权重、极少量视频，仅检查读取、联合损失、保存和载入，分数不代表正式效果。')
    code("""from datetime import datetime
SMOKE = PROJECT / 'runs' / ('smoke_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
run('train', '--data', PROJECT, '--output', SMOKE, '--smoke', '--epochs', 1,
    '--frames', 4, '--size', 32, '--batch-size', 1, '--accumulation', 1, '--workers', 0)
print('程序检查完成，此目录仅供检查：', SMOKE)
""")
    md('## 5. 确认继承的 KFE 权重\n使用你已完成的第8轮最佳权重，本轮不需要重新下载 Kinetics 权重。重新建立优化器，不是恢复上一轮的优化器状态。')
    code("""inspect = "import torch; c=torch.load('baseline_best.pt', map_location='cpu', weights_only=True); assert not c['config']['smoke']; print('Initial KFE epoch:', c['epoch']); print('Initial architecture:', c['config']['model'])"
subprocess.run([str(VENV_PY), '-c', inspect], check=True, cwd=PROJECT)
reference = json.loads((PROJECT/'baseline_reference.json').read_text())
print('上一版冻结阈值的valid对照结果：', reference['external_validation'])
""")
    md('''## 6. 正式训练一个改进版本

A10先保持每批1个视频、累积4批。每视频主流程6个片段，训练另加1个带时间监督的片段，因此每轮比第一版计算更多。先训练最多4轮，连续2轮未改善自动停止；每50批输出进度。

每轮遍历794个原片来源，从各自的原片/增强版中轮换选一个，避免增强副本使某个来源获得重复权重。损失按“标签×时长”分层加权，视频损失与0.5倍已知片段损失相加。

开发集优先按“精确率≥85%条件下的召回率”选轮次，AP用于同分比较；正式阈值只在校准集选择。开发集临时阈值不是部署阈值。
''')
    code("""gpu_check = "import torch; assert torch.cuda.is_available(), '正式训练需要 GPU 实例'"
subprocess.run([str(VENV_PY), '-c', gpu_check], check=True)
RUN = PROJECT / 'runs' / ('kfe_v2_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
EPOCHS = 4
BATCH_SIZE = 1
ACCUMULATION = 4
print('本次正式输出目录：', RUN)
run('train', '--data', PROJECT, '--output', RUN, '--epochs', EPOCHS,
    '--batch-size', BATCH_SIZE, '--accumulation', ACCUMULATION)
""")
    md('## 7. 查看校准结果和短视频表现\nAP不等于准确率。目标必须同时满足精确率和召回率；阈值为null表示未找到满足精确率条件的候选。v2损失包含片段监督和分层权重，不能与v1的loss数值直接比较。')
    code("""report = json.loads((RUN/'report.json').read_text())
print(json.dumps(report, ensure_ascii=False, indent=2))
plot_code = '''import json,sys,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(sys.argv[1]); h=json.loads((p/'history.json').read_text())
f,axes=plt.subplots(1,3,figsize=(13,3.5))
epochs=[r['epoch'] for r in h]
axes[0].plot(epochs,[r['loss'] for r in h],marker='o'); axes[0].set(xlabel='Epoch',ylabel='v2 training loss')
axes[1].plot(epochs,[r['development']['average_precision'] for r in h],marker='o'); axes[1].set(xlabel='Epoch',ylabel='Development AP',ylim=(0,1))
axes[2].plot(epochs,[r['development_operating']['recall'] or 0 for r in h],marker='o'); axes[2].set(xlabel='Epoch',ylabel='Development recall at P >= 0.85',ylim=(0,1))
f.tight_layout(); f.savefig(p/'curves.png',dpi=120); plt.close(f)
'''
subprocess.run([str(VENV_PY), '-c', plot_code, str(RUN)], check=True)
from IPython.display import Image, display
display(Image(filename=str(RUN/'curves.png')))
""")
    md('## 8. 冻结后评价已使用的243段valid\n只执行一次，阈值不变。该数据已经用于上一版分析，因此这里只是开发对照，不能声称为盲测。正式test仍未读取。')
    code("""run('evaluate', '--data', PROJECT, '--output', RUN)
result = json.loads((RUN/'external_validation.json').read_text())
print(json.dumps(result, ensure_ascii=False, indent=2))
print('v1冻结结果：', reference['external_validation'])
print('v2冻结结果：', result)
""")
    md('## 9. 打包并下载结果\n这一步只在云端生成ZIP。还需在左侧文件区右键Download，确认电脑下载完整后，在阿里云停止实例。')
    code("""RESULTS = RUN.with_suffix('.zip')
TEMP = RUN.with_suffix('.partial.zip')
assert not RESULTS.exists() and not TEMP.exists(), '结果包已存在，请检查并下载已有文件'
with zipfile.ZipFile(TEMP, 'w', compression=zipfile.ZIP_STORED) as archive:
    for path in RUN.rglob('*'):
        if path.is_file():
            archive.write(path, path.relative_to(RUN.parent))
    for name in ('dataset.json','baseline_reference.json','train_kfe_video.py','train_kfe_video_v2.py','requirements.txt','README.md'):
        archive.write(PROJECT/name, RUN.name+'/'+name)
with zipfile.ZipFile(TEMP) as archive:
    assert archive.testzip() is None, '结果包CRC检查失败'
TEMP.replace(RESULTS)
print('云端打包完成，请在左侧文件区下载到电脑：', RESULTS)
""")
    return {'nbformat': 4, 'nbformat_minor': 5, 'cells': cells,
            'metadata': {'kernelspec': {'display_name': 'Python 3 (ipykernel)', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python', 'version': '3.11'}}}


def build(source, augmentations, baseline, output):
    output = Path(output)
    if output.exists():
        raise ValueError('Output directory already exists; use a new experiment directory')
    source, augmentations, baseline = map(Path, (source, augmentations, baseline))
    audit = json.loads((augmentations/'audit.json').read_text(encoding='utf-8'))
    if not audit.get('complete') or not audit.get('geometry_and_timing_preserved'):
        raise ValueError('Augmentation audit is incomplete')
    originals = prepare_samples(source)
    with zipfile.ZipFile(baseline) as z:
        def read(name):
            hits = [n for n in z.namelist() if n.endswith('/'+name)]
            if len(hits) != 1:
                raise ValueError('Baseline result must contain one '+name)
            return z.read(hits[0])
        raw_manifest = read('dataset.json')
        old_data = json.loads(raw_manifest)
        old_report = json.loads(read('report.json'))
        old_external = json.loads(read('external_validation.json'))
        initial_bytes = read('best.pt')
    expected = {r['id']: r for r in old_data['samples']}
    if len(expected) != len(originals) or any({k: v for k, v in r.items() if k != '_source'} != expected.get(r['id']) for r in originals):
        raise ValueError('Source export or partitions differ from the completed v1 experiment')
    manifest_hash = hashlib.sha256(raw_manifest).hexdigest()
    checkpoint = torch.load(io.BytesIO(initial_bytes), map_location='cpu', weights_only=True)
    if (old_report['smoke'] or checkpoint['config']['smoke']
            or checkpoint['dataset_sha256'] != manifest_hash
            or checkpoint['epoch'] != old_report['selected_epoch']):
        raise ValueError('Baseline checkpoint does not match the completed v1 experiment')
    del checkpoint
    for row in originals:
        row.update(parent_id=row['id'], augmentation=False, recipe='original')
    with (augmentations/'augmentation_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        variants = select_augmentations(originals, list(csv.DictReader(stream)), augmentations)
    if len(originals) != 1378 or len(variants) != 611:
        raise ValueError('Expected 1,378 original videos and exactly 611 fit-only variants')
    rows = originals+variants
    if len({r['id'] for r in rows}) != len(rows) or len({r['path'] for r in rows}) != len(rows):
        raise ValueError('Duplicate sample IDs or bundled paths')
    counts = {p: dict(Counter(r['label_name'] for r in rows if r['partition'] == p))
              for p in ('fit', 'development', 'calibration', 'external_validation')}
    initial_hash = hashlib.sha256(initial_bytes).hexdigest()
    data = {'task': 'KFE', 'format_version': 2, 'protocol': 'kfe_video_v2', 'seed': 42,
            'counts': counts, 'formal_test_included': False,
            'baseline_manifest_sha256': manifest_hash, 'initial_checkpoint_sha256': initial_hash,
            'baseline_partition_fingerprints': partition_fingerprints(originals),
            'split_policy': 'Frozen v1 original partitions; augmentation restricted to fit parents',
            'external_validation_previously_used': True,
            'samples': [{k: v for k, v in r.items() if k != '_source'} for r in rows]}
    reference = {'calibration': old_report['calibration'], 'external_validation': old_external,
                 'selected_v1_epoch': old_report['selected_epoch'],
                 'baseline_result_zip_sha256': sha256(baseline), 'formal_test_evaluated': False}
    output.mkdir(parents=True)
    archive = output/'KFE_PAI_v2.zip'
    temporary = archive.with_suffix('.partial.zip')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as z:
        z.writestr('dataset.json', json.dumps(data, ensure_ascii=False, indent=2))
        z.writestr('baseline_reference.json', json.dumps(reference, ensure_ascii=False, indent=2))
        z.writestr('baseline_best.pt', initial_bytes)
        for name in ('train_kfe_video.py', 'train_kfe_video_v2.py'):
            z.write(PROJECT/'training'/name, name)
        z.write(PROJECT/'training/requirements_kfe_video.txt', 'requirements.txt')
        z.write(PROJECT/'docs/KFE第二版训练.md', 'README.md')
        for index, row in enumerate(rows, 1):
            z.write(row['_source'], row['path'])
            if index % 250 == 0:
                print('Packaged', index, '/', len(rows), flush=True)
    with zipfile.ZipFile(temporary) as z:
        if len(z.namelist()) != len(rows)+7 or z.testzip() is not None:
            raise ValueError('Bundle file count or CRC failed')
    temporary.replace(archive)
    digest = sha256(archive)
    notebook = make_notebook(digest)
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), 'KFE_PAI_v2.ipynb', 'exec')
    (output/'KFE_PAI_v2.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {'archive': str(archive), 'bytes': archive.stat().st_size, 'sha256': digest,
              'videos': len(rows), 'unique_fit_parents': 794, 'fit_variants_added': len(variants),
              'counts': counts, 'initial_v1_epoch': old_report['selected_epoch'],
              'original_partitions_unchanged': True, 'formal_test_included': False,
              'uploaded': False, 'trained': False}
    (output/'bundle_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=PROJECT/'data/exports/easydl_squat_kfe_video_v1')
    parser.add_argument('--augmentations', type=Path, default=PROJECT/'data/exports/easydl_squat_kfe_aug_v2')
    parser.add_argument('--baseline', type=Path, required=True, help='The downloaded completed v1 result ZIP')
    parser.add_argument('--output', type=Path, default=PROJECT/'data/exports/pai_kfe_v2')
    args = parser.parse_args()
    build(args.source, args.augmentations, args.baseline, args.output)


if __name__ == '__main__':
    main()
