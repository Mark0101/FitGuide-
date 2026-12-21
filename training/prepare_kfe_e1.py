"""Prepare a small E1 diagnostic kit for the existing PAI GPU environment."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import zipfile

import cv2
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_RESULT=Path(r'C:/Users/18928/Downloads/aug_only_20261208_083133.zip')
OUTPUT=ROOT/'data/exports/kfe_e1'
GUIDE='''# KFE E1：在原阿里云 PAI 实例上运行

当前状态：E0 已完成，E1 代码和24段开发原片的人工区域复核已准备；PAI 正式诊断尚未运行。

## 你需要操作的部分

1. 启动之前训练成功的 PAI GPU 实例。保留既有视频、虚拟环境和 A/B 两组 best.pt。
2. 把 KFE_E1_Code.zip 和 KFE_E1.ipynb 上传到 PAI 同一个文件夹，打开这个 Notebook。
3. 从上到下运行全部单元格。Notebook 会先核对数据与权重，再做2段小检查，最后运行24段正式诊断。
4. 最后一个单元格会输出结果 ZIP 路径。在 PAI 左侧文件区下载它，再发回分析。

不用重新上传视频，不用上传之前503 MB的大结果包，不用重新安装 PyTorch，也不训练新模型。
Notebook 会复用 /mnt/workspace/fitguide_kfe_v2 及其 .venv/bin/python。
模型通常位于 /mnt/workspace/fitguide_kfe_aug_only/runs/aug_only_20261208_083133。
若路径不同，修改 Notebook 中的 SOURCE、PAIR_OVERRIDE 或 PY；权重内容仍必须匹配本轮 A/B。
遇到报错先停在该单元格，把完整报错发回；不要重新训练来绕过检查。

## E1 比较什么

固定 R(2+1)D-18 原片组 A 与离线增强组 B，固定阈值0.8；同一批24段开发原片，有错和无此错各12段。
五种输入：原视频、遮挡人体框外区域、遮挡人体框内区域、重复窗口中间帧、打乱帧顺序。
继续使用16帧、160像素等比例补边、2秒窗口、1秒步长，以及窗口最高分汇总。
人体框是粗略矩形区域，不是骨架，也不是像素级人体分割；框内可能有背景或重叠的人。
静态和乱序会改变输入分布。因此实验只能提供模型依赖什么信息的线索，不能单独证明学会了姿态或运动。
24段刻意平衡的小样本用于诊断，不作为精确率80%／召回率70%的正式验收。
结果包包括 report.html、逐视频和逐窗口分数、输入对照图、模型与数据版本信息，不包含原视频或模型权重。

## 完整计划与当前进度

- E0：审计 A/B 结果与数据划分。已完成。
- E1：诊断当前模型对人体区域、静态姿态和时间顺序的敏感性。准备完成，等待 PAI 实跑。
- E2：全画面与人体区域训练对照，检验减少背景、增加人体有效像素是否改善表现。候选 C，待 E1 后确定实施细节。
- E3：固定其它因素，比较更严格的错误时间段监督与现有的“以错误时刻为中心取2秒窗口”。现有训练已经利用了时间标注，本项检验如何用得更准确。候选 D，待执行。
- E4：只在 C、D 的单项改进有效后再组合。候选 E，有条件执行。
- E5：固定模型和阈值，用预留且未参与调参的正式测试集验收，再决定替换接口。

当前主线仍是让模型更多利用人体姿态与运动。E1 后根据实际线索决定 E2、E3 的先后，不能提前保证某一改进一定有效。
每次结果分析都会返回：所在步骤、实验结果、计划是否调整、更新后的完整计划与下一批任务。
'''


def select_cohort(data):
    rows=[r for r in data['samples'] if r['partition']=='development' and not r['augmentation']]
    selected=[]
    for label in (0,1):
        for band in range(3):
            items=sorted([r for r in rows if r['label']==label and (0 if r['duration']<3 else 1 if r['duration']<4 else 2)==band],key=lambda r:r['id'])
            if len(items)<4:raise ValueError('Insufficient examples for a balanced E1 probe')
            random.Random(42).shuffle(items);selected.extend(dict(r,roi=None) for r in items[:4])
    return selected


def notebook(digest):
    cells=[]
    def add(kind,text):
        cell=dict(cell_type=kind,id=f'e1-{len(cells):02d}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    add('markdown','''# KFE E1：人体区域与运动诊断（PAI）
复用已有1989段视频和本轮A/B权重，不训练、不挑阈值、不使用正式测试视频。
上传 `KFE_E1_Code.zip` 和本Notebook，按顺序运行。仅需下载最后的小结果包，不包含模型权重。
''')
    add('code',f'''from pathlib import Path
import hashlib,json,subprocess,sys,zipfile,stat
from datetime import datetime
BASE=Path('/mnt/workspace')
NAME='KFE_E1_Code.zip'
UPLOAD=next((p for p in [Path.cwd()/NAME,BASE/NAME,BASE/'TEMP-FILE-STATION'/NAME] if p.is_file()),None)
assert UPLOAD is not None,'请把小代码包放在Notebook旁，或修改UPLOAD为实际路径'
assert hashlib.sha256(UPLOAD.read_bytes()).hexdigest()=='{digest}','代码包版本不一致'
PROJECT=BASE/'fitguide_kfe_e1'
if PROJECT.exists():
    assert (PROJECT/'.kit-sha256').read_text()=='{digest}','目录已有其他版本，请检查，不覆盖'
else:
    with zipfile.ZipFile(UPLOAD) as z:
        for item in z.infolist():
            assert (PROJECT/item.filename).resolve().is_relative_to(PROJECT.resolve())
            assert not stat.S_ISLNK(item.external_attr>>16)
        assert z.testzip() is None
        z.extractall(PROJECT)
    (PROJECT/'.kit-sha256').write_text('{digest}')
SOURCE=BASE/'fitguide_kfe_v2'
assert (SOURCE/'dataset.json').is_file(),'复用的视频目录未找到，请修改SOURCE为实际路径'
ref=json.loads((PROJECT/'e1_reference.json').read_text())
assert hashlib.sha256((SOURCE/'dataset.json').read_bytes()).hexdigest()==ref['source_dataset_sha256']
print('诊断代码：',PROJECT)
print('复用视频：',SOURCE)
''')
    add('markdown','## 找到已经训练完成的两组权重\n自动在既有AugOnly运行目录中定位，并核对两组权重哈希。找不到时，将PAIR改为含original和augmented子目录的实际目录。')
    add('code','''PAIR_OVERRIDE=None  # 路径不同可填写，例如 '/mnt/workspace/fitguide_kfe_aug_only/runs/aug_only_20261208_083133'
candidates=[]
RUNS=BASE/'fitguide_kfe_aug_only/runs'
if RUNS.is_dir():
    candidates=[p.parent.parent for p in RUNS.glob('*/original/best.pt')]
    if (RUNS/'original/best.pt').is_file():candidates.append(RUNS)
if PAIR_OVERRIDE is not None:candidates=[Path(PAIR_OVERRIDE)]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
PAIR=next((p for p in candidates if all((p/a/'best.pt').is_file() and sha(p/a/'best.pt')==ref['models'][a]['sha256'] for a in ['original','augmented'])),None)
assert PAIR is not None,'请在本单元格顶部填写PAIR_OVERRIDE为本轮成对实验目录；两组权重内容必须与原实验一致'
PY=SOURCE/'.venv/bin/python'
assert PY.is_file(),'请将PY设为之前训练成功的Python路径；本轮无需重装CUDA/PyTorch'
print('复用模型：',PAIR)
subprocess.run([str(PY),'-c',"import torch,torchvision,cv2,sklearn,PIL;print(torch.__version__,torchvision.__version__);assert torch.cuda.is_available(),'请启用之前的GPU实例';print(torch.cuda.get_device_name(0))"],check=True)
''')
    add('markdown','## 查看人体区域并做两段技术小检查\n人体框已经在本机复核；它是粗区域框，不是骨架或像素级分割。先检查小规模报告，再运行完整诊断。')
    add('code','''from IPython.display import Image,display
for path in sorted((PROJECT/'roi_review').glob('reviewed_*.jpg')):display(Image(filename=str(path)))
STAMP=datetime.now().strftime('%Y%m%d_%H%M%S')
OUT=PROJECT/'runs'/('e1_'+STAMP)
def run(destination,smoke=False):
    command=[str(PY),str(PROJECT/'diagnose_kfe_e1.py'),'--data',str(SOURCE),'--pair',str(PAIR),'--output',str(destination)]
    if smoke:command+=['--smoke']
    subprocess.run(command,check=True)
run(OUT.with_name(OUT.name+'_smoke'),True)
print('小检查通过；2段结果不能作为E1完整结论')
''')
    add('markdown','## 完整E1：24段、两组模型、五种输入\n只做推理。原始分数会与已保存的开发预测逐条比较，偏差过大时停止，不输出误导结论。')
    add('code','''run(OUT)
summary=json.loads((OUT/'summary.json').read_text())
assert summary['complete'] and not summary['smoke'] and summary['cohort_size']==24
print(json.dumps(summary,ensure_ascii=False,indent=2))
print('完成E1，当前结果位于：',OUT)
''')
    add('markdown','## 下载小结果包\n结果包括HTML、逐样本分数和输入对照图，不包含视频、模型权重或其他实验结果。下载后发回分析，再决定E2、E3的先后。')
    add('code','''RESULT=OUT.with_suffix('.zip')
assert not RESULT.exists()
with zipfile.ZipFile(RESULT,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for path in OUT.rglob('*'):
        if path.is_file():z.write(path,path.relative_to(OUT.parent))
with zipfile.ZipFile(RESULT) as z:assert z.testzip() is None
print('请在左侧文件区下载：',RESULT)
''')
    result=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (ipykernel)','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'}})
    for cell in cells:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'KFE_E1.ipynb','exec')
    return result


def select(source,out):
    if out.exists():raise ValueError('Existing E1 kit is not overwritten')
    with zipfile.ZipFile(source) as z:
        prefix=next(n for n in z.namelist() if n.endswith('/dataset.json')).rsplit('/',1)[0]+'/'
        raw=z.read(prefix+'dataset.json');data=json.loads(raw)
        runtime=z.read(prefix+'train_kfe_video.py')
        cohort=select_cohort(data);models={}
        for arm in ('original','augmented'):
            saved={r['id']:r['score'] for r in json.loads(z.read(prefix+arm+'/development_predictions.json'))}
            report=json.loads(z.read(prefix+arm+'/external_validation.json'))
            h=hashlib.sha256()
            with z.open(prefix+arm+'/best.pt') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            if h.hexdigest()!=report['checkpoint_sha256']:raise ValueError('Model hash mismatch')
            models[arm]=dict(sha256=h.hexdigest(),config=json.loads(z.read(prefix+arm+'/config.json')))
            if hashlib.sha256(runtime).hexdigest()!=models[arm]['config']['implementation_sha256']['v1']:
                raise ValueError('Baseline source differs from the actual paired training runtime')
            for row in cohort:row.setdefault('reference_scores',{})[arm]=saved[row['id']]
    out.mkdir(parents=True);(out/'roi_review').mkdir()
    (out/'train_kfe_video.py').write_bytes(runtime)
    with (ROOT/'data/exports/easydl_squat_kfe_video_v1/clip_manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        local={r['sample_id']:r for r in csv.DictReader(stream)}
    reference=dict(protocol='kfe_pose_motion_e1',seed=42,source_dataset_sha256=hashlib.sha256(raw).hexdigest(),
                   models=models,cohort=cohort,roi_review=dict(reviewed=False),formal_test_included=False)
    (out/'e1_reference.json').write_text(json.dumps(reference,ensure_ascii=False,indent=2),encoding='utf-8')
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
    for page in range(4):
        sheet=Image.new('RGB',(1200,1620),'#eef3f6');draw=ImageDraw.Draw(sheet)
        for i,row in enumerate(cohort[page*6:(page+1)*6]):
            local_row=local[row['id']]
            if local_row['output_sha256']!=row['sha256']:raise ValueError('Local and PAI source versions differ')
            path=ROOT/'data/exports/easydl_squat_kfe_video_v1'/Path(local_row['output_path'].replace('\\','/'))
            cap=cv2.VideoCapture(str(path));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            draw.text((12,i*270+2),f"{page*6+i+1:02d} {row['id']} label={row['label']} {row['duration']:.2f}s",font=font,fill='#163245')
            for j,frac in enumerate((.2,.5,.8)):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int((count-1)*frac));ok,frame=cap.read()
                if not ok:raise ValueError('Unreadable selected frame')
                im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));im.thumbnail((390,235))
                sheet.paste(im,(j*400+(400-im.width)//2,i*270+30+(235-im.height)//2))
            cap.release()
        sheet.save(out/'roi_review'/f'raw_{page+1}.jpg',quality=91)
    print(json.dumps({'selected':len(cohort),'strata':dict(Counter(f"{r['label']}:{0 if r['duration']<3 else 1 if r['duration']<4 else 2}" for r in cohort)),'out':str(out)},ensure_ascii=True))


def package(out):
    reference=json.loads((out/'e1_reference.json').read_text(encoding='utf-8'))
    if not reference['roi_review'].get('reviewed') or any(r['roi'] is None for r in reference['cohort']):raise ValueError('Human-region review is incomplete')
    target=out/'KFE_E1_Code.zip'
    if target.exists():raise ValueError('Existing kit is not overwritten')
    (out/'README_先读我.md').write_text(GUIDE,encoding='utf-8')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(out/'README_先读我.md','README_先读我.md')
        z.write(out/'e1_reference.json','e1_reference.json')
        z.write(ROOT/'training/diagnose_kfe_e1.py','diagnose_kfe_e1.py')
        runtime=out/'train_kfe_video.py'
        if hashlib.sha256(runtime.read_bytes()).hexdigest()!=reference['models']['original']['config']['implementation_sha256']['v1']:
            raise ValueError('Saved baseline runtime changed')
        z.write(runtime,'train_kfe_video.py')
        for p in (out/'roi_review').glob('reviewed_*.jpg'):z.write(p,'roi_review/'+p.name)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise ValueError('Kit CRC failure')
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    (out/'KFE_E1.ipynb').write_text(json.dumps(notebook(digest),ensure_ascii=False,indent=2),encoding='utf-8')
    audit=dict(kit_sha256=digest,kit_bytes=target.stat().st_size,cohort_size=24,models=reference['models'],
               reuses_pai=True,training_started=False,full_e1_executed=False,formal_test_read=False)
    (out/'kit_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'kit':str(target),'bytes':audit['kit_bytes'],'notebook':str(out/'KFE_E1.ipynb')},ensure_ascii=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('select','package'),required=True)
    parser.add_argument('--results',type=Path,default=DEFAULT_RESULT)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args()
    if args.stage=='select':select(args.results,args.output)
    else:package(args.output)


if __name__=='__main__':main()
