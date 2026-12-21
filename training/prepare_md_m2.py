"""Create a small M2 kit reusing cloud M1 encoders and the existing KFE v2 data."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import torch

try:
    from .md_data import sha256, write_json
    from .train_md_m2 import PROTOCOL
except ImportError:
    from md_data import sha256, write_json
    from train_md_m2 import PROTOCOL

ROOT=Path(__file__).resolve().parents[1]


def make_notebook(code_sha,reference_sha):
    cells=[]
    def add(kind,text):
        c=dict(cell_type=kind,id=f'm2-{len(cells):02d}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':c.update(execution_count=None,outputs=[])
        cells.append(c)
    def md(text):add('markdown',text)
    def code(text):add('code',text)
    md('''# M2：KFE双组对照

只需新上传 `KFE_MD_M2_Code.zip` 和本Notebook。优先复用 `/mnt/workspace/fitguide_kfe_v2` 的数据和 `/mnt/workspace/fitguide_md_m1/runs/md_seed42` 的两份骨干。

若旧文件已被清理，可额外上传此前的 `KFE_PAI_v2.zip` 和 `md_seed42_epoch20_weights.zip` 恢复；无须上传M0数据。A使用Kinetics初始骨干，B使用M1第16轮MD骨干。两组分类头、原片数据、32帧采样、优化器及20轮训练预算相同。训练和比较在后台依次执行，日志保存在云端。

这轮使用已经分析过的243段valid做开发对照，不是盲测。正式test不会被读取或预测。
''')
    md('## 1. 校验小代码包并定位旧文件')
    code('''from pathlib import Path, PurePosixPath
import hashlib,json,stat,subprocess,sys,zipfile
BASE=Path('/mnt/workspace')
PROJECT=BASE/'fitguide_md_m2'
DATA=BASE/'fitguide_kfe_v2'
INITIAL=BASE/'fitguide_md_m1/runs/md_seed42'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def upload(name):
    found=[]
    for root in (Path.cwd(),BASE,BASE/'TEMP-FILE-STATION'):
        if root.is_dir():
            for pattern in (name,'*/'+name,'*/*/'+name):found.extend(p.resolve() for p in root.glob(pattern) if p.is_file())
    assert found,'未找到'+name+'，需要时请上传旧包，或修改DATA/INITIAL路径'
    return sorted(set(found))[0]
def unpack(name,target,expected):
    p=upload(name);assert digest(p)==expected,'压缩包版本不同或不完整：'+name
    target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(p) as z:
        assert len(z.namelist())==len(set(z.namelist())),'ZIP内重复路径'
        for i in z.infolist():
            rel=PurePosixPath(i.filename.replace('\\\\','/'))
            assert not rel.is_absolute() and '..' not in rel.parts and not any(':' in s for s in rel.parts),'不安全路径'
            assert not stat.S_ISLNK(i.external_attr>>16),'不允许符号链接'
            destination=(target/rel).resolve();assert destination.is_relative_to(target.resolve())
            if i.is_dir():destination.mkdir(parents=True,exist_ok=True);continue
            content=z.read(i)
            if destination.exists():assert digest(destination)==hashlib.sha256(content).hexdigest(),'已有不同文件：'+str(destination)
            else:
                destination.parent.mkdir(parents=True,exist_ok=True)
                t=destination.with_name(destination.name+'.upload-partial');t.write_bytes(content);t.replace(destination)
CODE_SHA='CODE_HASH'
if not (PROJECT/'experiment.json').is_file():unpack('KFE_MD_M2_Code.zip',PROJECT,CODE_SHA)
reference=json.loads((PROJECT/'experiment.json').read_text())
assert digest(PROJECT/'experiment.json')=='REFERENCE_HASH','实验配置版本不同，请保留旧目录并使用新目录'
for name,expected in reference['code_sha256'].items():assert digest(PROJECT/name)==expected,'代码版本不同：'+name
if not (DATA/'dataset.json').is_file():unpack('KFE_PAI_v2.zip',DATA,reference['labeled_bundle_sha256'])
assert digest(DATA/'dataset.json')==reference['labeled_dataset_sha256'],'KFE数据版本不同'
if not all((INITIAL/v['file']).is_file() for v in reference['initializations'].values()):
    restored=PROJECT/'restored_m1'
    unpack('md_seed42_epoch20_weights.zip',restored,reference['m1_weights_bundle_sha256'])
    INITIAL=restored/'md_seed42'
for info in reference['initializations'].values():assert digest(INITIAL/info['file'])==info['sha256'],'M1权重版本不同'
print('代码：',PROJECT,'数据：',DATA,'骨干：',INITIAL)
'''.replace('CODE_HASH',code_sha).replace('REFERENCE_HASH',reference_sha))
    md('## 2. 复用已验证环境\n优先使用此前KFE环境；缺少依赖时才创建新环境，不替换torch/torchvision。')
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
    subprocess.run([str(VENV_PY),'-c',probe],check=True)
SCRIPT=PROJECT/'train_md_m2.py'
def run(*args):return subprocess.run([str(VENV_PY),'-u',str(SCRIPT),*map(str,args)],check=True,cwd=PROJECT)
''')
    md('## 3. 核对原片与分组\n应为1378段原片：训练794、开发170、校准171、已有valid243。训练不使用611个离线增强副本。')
    code("run('audit','--data',DATA)\n")
    md('## 4. 小规模双组检查\n两组均使用相同随机骨干，验证数据、训练、恢复、校准和打包；不是效果成绩。')
    code('''from datetime import datetime
SMOKE=PROJECT/'runs'/('smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
run('run-pair','--data',DATA,'--initial-dir',INITIAL,'--output',SMOKE,'--smoke',
    '--epochs',1,'--frames',4,'--size',32,'--batch-size',2,'--workers',0)
print('仅供程序检查：',SMOKE)
''')
    md('## 5. 固定正式设置\n每组20轮、相同32帧采样、112像素、batch size 5、Adam 0.0001。每组累计最多约4小时，按轮检查；若某组未完成20轮，会保留断点并等待续训，不把不等训练量当作最终对照。')
    code('''PAIR=PROJECT/'runs/m2_seed42'
MAX_HOURS_PER_ARM=4.0
COMMON=['run-pair','--data',DATA,'--initial-dir',INITIAL,'--output',PAIR,
        '--epochs',20,'--frames',32,'--size',112,'--batch-size',5,'--workers',2,
        '--lr',0.0001,'--max-hours',MAX_HOURS_PER_ARM]
print('正式结果目录：',PAIR)
''')
    md('## 6. 后台启动两组（执行后本单元很快结束）\nA→B→校准→valid比较→打包自动依次完成。不会依赖浏览器持续连接；进度写入console.log和各组events.jsonl。重复点击时会检查运行锁，不再启动另一组同目录任务。云端实例仍须保持运行。')
    code('''subprocess.run([str(VENV_PY),'-c',"import torch;assert torch.cuda.is_available(),'正式训练需要GPU'"],check=True)
PAIR.mkdir(parents=True,exist_ok=True)
r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(PAIR)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout)
if state['runner_active']:
    print('后台任务仍在运行；请执行第7节查看，不重复启动。')
elif state['pair_complete']:
    print('两组比较已完成；请执行第7、8节。')
else:
    with (PAIR/'console.log').open('a') as log:
        process=subprocess.Popen([str(VENV_PY),'-u',str(SCRIPT),*map(str,COMMON)],cwd=PROJECT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('后台已启动，PID：',process.pid,'；日志：',PAIR/'console.log')
''')
    md('## 7. 查看实时状态（可随时重复执行）\n页面没有新输出时查看这里。只有pair_summary.json出现且后台结束，才代表两组比较结束；如果出现failure，先查看console.log，不改变配置重跑。')
    code('''run('status','--output',PAIR)
if (PAIR/'pair_summary.json').is_file():
    result=json.loads((PAIR/'pair_summary.json').read_text())
    for arm in ('kinetics','md'):
        print(arm,json.dumps(result['results'][arm],ensure_ascii=False,indent=2))
    print('MD减A：',result['md_minus_kinetics'])
else:
    if (PAIR/'console.log').is_file():
        with (PAIR/'console.log').open() as stream:lines=stream.readlines()
        print(''.join(lines[-8:]))
''')
    md('## 8. 下载两组结果\n后台自动生成reports ZIP及weights ZIP。下载两个包给我分析；weights包含两组所选KFE模型。恢复训练所需last_state.pt仍在各组目录，可另行备份。确认结果下载完成后停止实例。')
    code('''assert (PAIR/'pair_summary.json').is_file(),'两组尚未完成，请先查看第7节'
r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(PAIR)],capture_output=True,text=True,check=True)
assert not json.loads(r.stdout)['runner_active'],'后台仍在打包，请稍后重试'
run('export','--output',PAIR)
print('请在左侧文件区下载：',*sorted(PAIR.parent.glob(PAIR.name+'_*.zip')),sep='\\n')
''')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(
        kernelspec=dict(display_name='Python 3 (ipykernel)',language='python',name='python3'),language_info=dict(name='python',version='3.11')))


def build(weights,reports,labeled,output,local_initial):
    output,local_initial=Path(output),Path(local_initial)
    if output.exists():raise ValueError('M2 kit already exists; use a new directory')
    with zipfile.ZipFile(reports) as z:
        if z.testzip() is not None:raise ValueError('M1 report CRC failure')
        summary=json.loads(z.read('md_seed42/summary.json'));history=json.loads(z.read('md_seed42/history.json'))
    if summary['smoke'] or summary['status']!='complete' or summary['completed_epochs']!=20:
        raise ValueError('M1 must finish its formal training')
    best=min(history,key=lambda r:r['ssl_validation']['loss'])
    if best['epoch']!=summary['selected_epoch']:raise ValueError('M1 selection mismatch')
    initializations={}
    local_initial.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(weights) as z:
        if z.testzip() is not None:raise ValueError('M1 weights CRC failure')
        for arm,name,epoch in [('kinetics','initial_encoder.pt',0),('md','best_encoder.pt',summary['selected_epoch'])]:
            content=z.read('md_seed42/'+name)
            state=torch.load(io.BytesIO(content),map_location='cpu',weights_only=True)
            if state['config']['smoke'] or state['epoch']!=epoch or state['config']['dataset_sha256']!=summary['dataset_sha256']:
                raise ValueError('M1 checkpoint metadata mismatch')
            digest=hashlib.sha256(content).hexdigest();target=local_initial/name
            if target.exists():
                if sha256(target)!=digest:raise ValueError('Existing local initialization differs')
            else:target.write_bytes(content)
            initializations[arm]=dict(file=name,epoch=epoch,sha256=digest)
    with zipfile.ZipFile(labeled) as z:
        raw=z.read('dataset.json');data=json.loads(raw)
    if data.get('formal_test_included'):raise ValueError('Formal test in labeled source')
    original=[r for r in data['samples'] if not r.get('augmentation')]
    code_files=['train_md_m2.py','train_md.py','md_data.py','train_kfe_video.py']
    reference=dict(protocol=PROTOCOL,labeled_dataset_sha256=hashlib.sha256(raw).hexdigest(),
        labeled_bundle_sha256=sha256(labeled),original_ids=sorted(r['id'] for r in original),
        initializations=initializations,m0_dataset_sha256=summary['dataset_sha256'],
        m1_weights_bundle_sha256=sha256(weights),m1_reports_bundle_sha256=sha256(reports),
        source_m1_selected_epoch=summary['selected_epoch'],
        code_sha256={n:sha256(ROOT/'training'/n) for n in code_files},
        future_formal_test_exclude_ids=['squat:37262_2'],comparison_is_blind=False)
    output.mkdir(parents=True)
    write_json(output/'experiment.json',reference)
    archive=output/'KFE_MD_M2_Code.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in code_files:z.write(ROOT/'training'/name,name)
        z.write(output/'experiment.json','experiment.json')
        z.write(ROOT/'docs/MD_M2训练说明.md','README.md')
        z.writestr('requirements.txt','numpy==1.26.4\nopencv-python-headless==4.11.0.86\nscikit-learn==1.5.2\n')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('M2 code CRC failure')
    notebook=make_notebook(sha256(archive),sha256(output/'experiment.json'))
    for cell in notebook['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'KFE_MD_M2.ipynb','exec')
    write_json(output/'KFE_MD_M2.ipynb',notebook)
    result=dict(code_archive=str(archive),bytes=archive.stat().st_size,sha256=sha256(archive),
        notebook=str(output/'KFE_MD_M2.ipynb'),reuses_cloud_labeled_data_and_M1_weights=True,
        trained=False,uploaded=False,local_initial=str(local_initial))
    write_json(output/'kit_audit.json',result);print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=Path('C:/Users/18928/Downloads/md_seed42_epoch20_weights.zip'))
    p.add_argument('--reports',type=Path,default=Path('C:/Users/18928/Downloads/md_seed42_epoch20_reports.zip'))
    p.add_argument('--labeled',type=Path,default=ROOT/'data/exports/pai_kfe_v2/KFE_PAI_v2.zip')
    p.add_argument('--output',type=Path,default=ROOT/'data/exports/kfe_md_m2')
    p.add_argument('--local-initial',type=Path,default=ROOT/'models/md_m2')
    a=p.parse_args();build(a.weights,a.reports,a.labeled,a.output,a.local_initial)
