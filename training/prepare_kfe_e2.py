"""Build an E2 PAI kit reusing the existing KFE media, environment and initializer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from .kfe_person_regions import POLICY,WEIGHTS_URL,sha256

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'data/exports/kfe_e2'
SOURCE = Path(r'C:/Users/18928/Downloads/aug_only_20261208_083133.zip')
WEIGHTS_NAME = 'ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
WEIGHTS_SHA256 = 'a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2'
GUIDE = '''# KFE E2：完整画面与人体区域训练对照（阿里云 PAI）

当前：E1 已完成；E2 已准备运行文件，正式训练尚未执行。

## 操作

1. 启动原来训练成功的 PAI GPU 实例。
2. 将 KFE_E2_Code.zip 和 KFE_E2.ipynb 上传到同一个文件夹。
3. 打开 Notebook，从上到下运行；继续复用 /mnt/workspace/fitguide_kfe_v2 和 .venv/bin/python。
4. 先自动生成并冻结全部1378段原片的人体区域，再显示固定24段裁剪预览。明显选错人或裁掉腿时先停下，将预览发回分析。
5. 接着运行双组小检查、两组正式训练、成对评估。每组最多4轮，总共最多8轮。
6. 下载最后生成的 e2_时间戳.zip 小结果包，发回分析。权重保留在 PAI 本次 PAIR 目录；Notebook 也提供单独备份 best.pt 的单元格，备份仅在正式训练完成后运行。

只上传前面两个文件。不需要重传视频，不需要重装 PyTorch，也不需要在 PAI 联网下载定位权重。
代码包内的人物检测器约13.4 MB，使用 torchvision 已有接口，只用于生成粗人体区域，不训练检测器。
若路径不同，修改 Notebook 顶部的 SOURCE 或 PY。已有结果不会被覆盖；已完整完成的同配置训练组可复用。
若训练中断留下不完整目录，请保留目录并把报错发回，不要删除旧模型或强行跳过校验。

## 固定实验设置

- 模型：两组均为 R(2+1)D-18，从同一份第一版第8轮最佳KFE权重初始化，各自新建优化器。
- 只使用794段训练原片：有KFE 535段、无此错259段，两组来源、随机种子和更新规则相同。
- 保留相同在线水平翻转与亮度增强；本轮两组均不轮换离线增强副本。
- 16帧、160像素等比例补边、2秒窗口、1秒步长、窗口最高分汇总；学习率及训练层相同。
- full_frame：完整画面；person_region：同一视频固定人体框内的画面，裁剪后等比例缩放。
- 人体框基于9个均匀采样时刻的独立人物检测。检测不足、身份不稳定或多人歧义时回退完整画面，不丢弃视频。
- 原始170段开发集选最佳轮次；171段校准集确定各自阈值，目标精确率80%，然后检查召回率70%。找不到阈值会如实记录。
- 另外固定0.8阈值报告两组结果，便于观察分数与识别能力的变化。
- 243段已反复使用的评估集用于开发对照；正式测试集保持未使用，不把本轮当成盲测验收。

## 读结果

先看两组完整评估结果、AP、精确率与召回率，再看短/中/长视频的召回和误报率。
同时检查人体裁剪覆盖率和回退数量。自动人体框不是骨架，也可能选到旁边的人；本轮只能检验这套人体区域处理方法。
出现改善还需后续复验；单随机种子不能证明稳定提升。部署需要同样的人体定位预处理。
本轮保留原来的时间取窗和最高分汇总，避免把空间裁剪与时序改动混在一起。

## 完整计划

E0 已完成：数据与旧A/B结果审计。
E1 已完成：人体区域、静态与乱序诊断；发现短片漏报、长片误报的时长差异。
E2 当前：完整画面对照组 vs 人体区域候选C；增加时长分组、误报率和裁剪覆盖率报告。
E3 待执行：分别检验窗口汇总方式和更集中覆盖错误阶段的取窗，形成候选D。现有训练已经用到了时间标注。
E4 有条件执行：组合已验证有效的空间与时间改进，形成候选E。
E5 最后执行：固定模型与阈值，用预留正式测试集验收，再决定替换接口。

每次实验结果分析都会反馈当前步骤、结果、计划调整及下一批任务。

定位器官方说明：https://docs.pytorch.org/vision/0.18/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html
权重来源：'''+WEIGHTS_URL+'\n'


def make_notebook(digest):
    cells = []
    def add(kind,text):
        cell = dict(cell_type=kind,id=f'e2-{len(cells):02d}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','''# KFE E2：PAI 完整画面与人体区域训练对照
上传本 Notebook 和 `KFE_E2_Code.zip`。复用原GPU环境、视频和KFE初始权重。两组各最多4轮；目标精确率80%、召回率70%。
先显示裁剪预览再训练；243段评估集已使用过，本轮是开发对照，正式test未使用。
''')
    add('code',f'''from pathlib import Path
from datetime import datetime
import hashlib,json,stat,subprocess,zipfile
BASE=Path('/mnt/workspace')
SOURCE=BASE/'fitguide_kfe_v2'
PY=SOURCE/'.venv/bin/python'
NAME='KFE_E2_Code.zip'
UPLOAD=next((p for p in [Path.cwd()/NAME,BASE/NAME,BASE/'TEMP-FILE-STATION'/NAME] if p.is_file()),None)
assert UPLOAD is not None,'把代码包放在Notebook旁，或修改UPLOAD'
assert hashlib.sha256(UPLOAD.read_bytes()).hexdigest()=='{digest}','代码包版本或完整性不符'
PROJECT=BASE/'fitguide_kfe_e2'
marker=PROJECT/'.kit-sha256'
if PROJECT.exists():
    assert marker.is_file() and marker.read_text()=='{digest}','目录已有其它版本或解压未完成，请先检查，不覆盖'
else:
    with zipfile.ZipFile(UPLOAD) as z:
        for item in z.infolist():
            assert (PROJECT/item.filename).resolve().is_relative_to(PROJECT.resolve())
            assert not stat.S_ISLNK(item.external_attr>>16)
        assert z.testzip() is None
        z.extractall(PROJECT)
    marker.write_text('{digest}')
template=json.loads((PROJECT/'reference_template.json').read_text())
assert hashlib.sha256((SOURCE/'dataset.json').read_bytes()).hexdigest()==template['source_dataset_sha256'],'视频数据版本不同'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
assert sha(SOURCE/'baseline_best.pt')==template['initial_checkpoint_sha256'],'共用初始权重缺失或版本不同'
assert PY.is_file(),'请填写原来训练成功的PY路径；无需重装CUDA/PyTorch'
subprocess.run([str(PY),'-c',"import torch,torchvision,cv2,sklearn,PIL;print(torch.__version__,torchvision.__version__);assert torch.cuda.is_available(),'启用GPU实例';print(torch.cuda.get_device_name(0))"],check=True)
def run(script,*arguments):
    subprocess.run([str(PY),'-u',str(PROJECT/script),*map(str,arguments)],cwd=PROJECT,check=True)
print('新实验目录：',PROJECT)
''')
    add('markdown','## 1. 生成全部原片的人体区域并冻结\n人物检测器只读取原片，不使用错误标签、时间标注或模型分数来选人。已完成的同版本区域会复用。第一次需要处理1378段原片，约每25段输出进度。')
    add('code','''WEIGHTS=PROJECT/'ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()==template['detector_sha256']
run('kfe_person_regions.py','--data',SOURCE,'--weights',WEIGHTS,'--output',PROJECT/'regions.json')
regions=json.loads((PROJECT/'regions.json').read_text())
assert regions['complete'] and len(regions['records'])==1378
reference=dict(template,regions_sha256=hashlib.sha256((PROJECT/'regions.json').read_bytes()).hexdigest())
frozen=PROJECT/'experiment.json'
if frozen.exists():assert json.loads(frozen.read_text())==reference,'区域或参考版本变动，请检查，不覆盖'
else:frozen.write_text(json.dumps(reference,ensure_ascii=False,indent=2))
run('train_kfe_e2.py','audit','--data',SOURCE)
print('人体区域统计：',regions['counts'])
''')
    add('markdown','## 2. 查看固定24段裁剪示例\n前两列为原片20%与80%时刻（黄框为人体区域），第三列为50%时刻的裁剪。自动选人可能出错；明显选错或裁掉腿时停在此处，把图片发回分析。这里不修改动作标签、不挑选预测效果好的样本。')
    add('code','''run('preview_kfe_e2.py','--data',SOURCE,'--regions',PROJECT/'regions.json','--reference',PROJECT/'reference_template.json','--output',PROJECT/'previews')
from IPython.display import Image,display
for path in sorted((PROJECT/'previews').glob('regions_*.jpg')):display(Image(filename=str(path)))
''')
    add('markdown','## 3. 双组程序小检查\n随机权重、极少量样本，用来检查裁剪、训练、保存、校准和成对评估。小检查成绩不代表正式模型效果。')
    add('code','''STAMP=datetime.now().strftime('%Y%m%d_%H%M%S')
SMOKE=PROJECT/'runs'/('smoke_'+STAMP)
for arm in ('full_frame','person_region'):
    run('train_kfe_e2.py','train','--data',SOURCE,'--output',SMOKE/arm,'--arm',arm,'--smoke','--epochs',1,'--batch-size',2,'--workers',0)
run('train_kfe_e2.py','evaluate-pair','--data',SOURCE,'--output',SMOKE,'--smoke','--epochs',1,'--batch-size',2,'--workers',0)
assert not json.loads((SMOKE/'pair_summary.json').read_text())['complete']
print('程序小检查通过；不是正式效果')
''')
    add('markdown','## 4. 固定正式训练设置\n每组最多4轮，共最多8轮。两组均从相同的第一版KFE最佳权重初始化，只改变完整画面或人体区域。保留在线亮度与翻转，两组均不用离线增强副本。此处生成新的PAIR目录；重跑后续已完成单元格会复用同配置的完成组。')
    add('code','''PAIR=PROJECT/'runs'/('e2_'+STAMP)
EPOCHS=4
BATCH_SIZE=4
COMMON=['--data',SOURCE,'--epochs',EPOCHS,'--batch-size',BATCH_SIZE,'--workers',2,'--seed',42]
print('请保留本次成对目录：',PAIR)
''')
    add('markdown','## 5. 训练完整画面对照组')
    add('code',"run('train_kfe_e2.py','train',*COMMON,'--output',PAIR/'full_frame','--arm','full_frame')\n")
    add('markdown','## 6. 训练人体区域候选C')
    add('code',"run('train_kfe_e2.py','train',*COMMON,'--output',PAIR/'person_region','--arm','person_region')\n")
    add('markdown','## 7. 冻结模型后成对评估\n报告固定0.8阈值、各自校准阈值、AP、短中长分组和误报率；不会在243段评估集上寻找阈值。')
    add('code','''run('train_kfe_e2.py','evaluate-pair',*COMMON,'--output',PAIR)
result=json.loads((PAIR/'pair_summary.json').read_text())
assert result['complete'] and not result['smoke']
print(json.dumps(result,ensure_ascii=False,indent=2))
''')
    add('markdown','## 8. 下载小结果包\n包含各组配置、训练曲线数据、逐视频分数、汇总HTML、区域记录与预览；不含原视频和模型权重。下载后发回分析。')
    add('code','''RESULT=PAIR.with_suffix('.zip')
assert not RESULT.exists(),'结果包已存在，请直接下载，不覆盖'
with zipfile.ZipFile(RESULT,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for path in PAIR.rglob('*'):
        if path.is_file() and path.suffix in ('.json','.html'):z.write(path,path.relative_to(PAIR.parent))
    for name in ('experiment.json','regions.json','train_kfe_e2.py','kfe_person_regions.py','train_kfe_video.py','train_kfe_video_v2.py'):
        z.write(PROJECT/name,PAIR.name+'/'+name)
    for path in (PROJECT/'previews').glob('*.jpg'):z.write(path,PAIR.name+'/previews/'+path.name)
with zipfile.ZipFile(RESULT) as z:assert z.testzip() is None
print('下载这个小结果包：',RESULT)
''')
    add('markdown','## 9. 单独备份模型权重\n正式训练完成后，可运行这个单元格，把两个best.pt与配置保存为独立ZIP并下载。无需将这个大包发回分析；保留它可在后续部署或复验时恢复模型。')
    add('code','''BACKUP=PAIR.with_name(PAIR.name+'_weights').with_suffix('.zip')
assert not BACKUP.exists(),'权重备份已存在，请直接下载'
with zipfile.ZipFile(BACKUP,'w',compression=zipfile.ZIP_STORED) as z:
    for arm in ('full_frame','person_region'):
        for name in ('best.pt','config.json','report.json'):z.write(PAIR/arm/name,PAIR.name+'/'+arm+'/'+name)
    for name in ('experiment.json','regions.json'):z.write(PROJECT/name,PAIR.name+'/'+name)
with zipfile.ZipFile(BACKUP) as z:assert z.testzip() is None
print('权重备份，请自行下载保留：',BACKUP)
''')
    nb = dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}})
    for cell in cells:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'KFE_E2.ipynb','exec')
    return nb


def build(out):
    out.mkdir(parents=True,exist_ok=True)
    target=out/'KFE_E2_Code.zip'
    if target.exists():raise ValueError('Existing E2 code kit is not overwritten')
    if sha256(out/WEIGHTS_NAME)!=WEIGHTS_SHA256:raise ValueError('Wrong public detector weights')
    with zipfile.ZipFile(SOURCE) as old:
        prefix=next(n for n in old.namelist() if n.endswith('/dataset.json')).rsplit('/',1)[0]+'/'
        raw=old.read(prefix+'dataset.json');data=json.loads(raw)
        cfg=json.loads(old.read(prefix+'original/config.json'))
        runtime={n:old.read(prefix+n) for n in ('train_kfe_video.py','train_kfe_video_v2.py')}
    for name,key in [('train_kfe_video.py','v1'),('train_kfe_video_v2.py','shared_validation')]:
        if hashlib.sha256(runtime[name]).hexdigest()!=cfg['implementation_sha256'][key]:raise ValueError('Historical runtime hash differs')
    for name in ('train_kfe_e2.py','kfe_person_regions.py','preview_kfe_e2.py'):runtime[name]=(ROOT/'training'/name).read_bytes()
    e1=json.loads((ROOT/'data/exports/kfe_e1/e1_reference.json').read_text(encoding='utf-8'))
    reference=dict(protocol='kfe_e2_full_vs_person',source_dataset_sha256=hashlib.sha256(raw).hexdigest(),
                   initial_checkpoint_sha256=data['initial_checkpoint_sha256'],detector_sha256=WEIGHTS_SHA256,
                   detector_url=WEIGHTS_URL,region_policy=POLICY,formal_test_included=False,
                   runtime_sources={n:hashlib.sha256(b).hexdigest() for n,b in runtime.items()},
                   preview_ids=[r['id'] for r in e1['cohort']],target_precision=.8,target_recall=.7)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('reference_template.json',json.dumps(reference,ensure_ascii=False,indent=2))
        z.writestr('README_先读我.md',GUIDE)
        for name,content in runtime.items():z.writestr(name,content)
        z.write(out/WEIGHTS_NAME,WEIGHTS_NAME)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise ValueError('Code kit CRC failure')
    digest=sha256(target)
    (out/'KFE_E2.ipynb').write_text(json.dumps(make_notebook(digest),ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'README_先读我.md').write_text(GUIDE,encoding='utf-8')
    (out/'reference_template.json').write_text(json.dumps(reference,ensure_ascii=False,indent=2),encoding='utf-8')
    audit=dict(kit_sha256=digest,kit_bytes=target.stat().st_size,reuses_pai=True,full_training_executed=False,
               formal_test_read=False,reference=reference)
    (out/'kit_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(kit=str(target),bytes=target.stat().st_size,training='pending_on_PAI')),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUTPUT)
    args=p.parse_args();build(args.output)


if __name__=='__main__':main()
