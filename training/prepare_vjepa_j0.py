"""Freeze the J0 recipe and package a small PAI notebook, reusing probe assets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

from . import train_vjepa_j0 as j0
from .prepare_md_resolution import notebook as previous_notebook

ROOT=Path(__file__).resolve().parents[1]
FILES=('train_vjepa_j0.py','vjepa_probe.py','train_cvcspc.py','train_md.py','train_md_m2.py',
       'md_data.py','train_kfe_video.py','cvcspc_data.py')


def reference():
    old=j0.probe.read_json(ROOT/'data/exports/kfe_md_temporal_ready/experiment.json')
    assets=ROOT/'work/vjepa_probe_assets'
    frozen=j0.probe.verify_assets(assets)
    history=j0.probe.read_json(ROOT/'data/exports/kfe_cvcspc_ready/experiment.json')['historical_rgb_candidates']
    return dict(protocol=j0.PROTOCOL,probe_reference=frozen,source_commit=frozen['source_commit'],
        encoder_sha256=frozen['files']['encoder.pt'],probe_reference_sha256=j0.shared.sha256(assets/'reference.json'),
        probe_bundle_sha256=j0.probe.read_json(ROOT/'data/exports/vjepa21_a10_probe/kit_audit.json')['sha256'],
        labeled_dataset_sha256=old['labeled_dataset_sha256'],labeled_bundle_sha256=old['labeled_bundle_sha256'],
        original_ids=old['original_ids'],historical_rgb_candidates=history,
        code_sha256={n:j0.shared.sha256(ROOT/'training'/n) for n in FILES},
        common_recipe=dict(seed=42,epochs=20,frames=32,size=384,batch_size=4,
            scope='last2 blocks and final output norm; all other encoder parameters frozen',
            pooling='mean final-layer video tokens',head='LayerNorm768 + Linear768->1',head_seed=859,
            sampling='32 uniform full-video frames; identical fit/development/calibration/valid preprocessing',
            preprocessing='full frame letterbox114 and ImageNet normalization; no body crop',
            optimizer='AdamW',encoder_lr=1e-5,head_lr=1e-3,weight_decay=1e-4,positive_loss_weight=259/535,
            gradient_checkpointing=True,precision='BF16 when supported, otherwise FP16 with scaling',
            selection='maximum development AP; earliest tie',
            calibration='calibration only; precision>=0.85, maximum recall, at least10 positive predictions',
            target_precision=.85,target_recall=.7),
        group_design=dict(J0=dict(extra_augmentation=False,md=False),J1=dict(extra_augmentation=True,md=False),
            J2=dict(extra_augmentation=False,md=True),J3=dict(extra_augmentation=True,md=True)),
        comparison_is_blind=False,formal_test_used=False,
        checkpoint_note='best.pt is a trainable delta+head; retain the frozen official encoder.pt')


def notebook(code_sha,ref_sha):
    template=previous_notebook('unused','unused');cells=[]
    def add(kind,text):
        c=dict(cell_type=kind,id=f'j0-{len(cells):02}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':c.update(execution_count=None,outputs=[])
        cells.append(c)
    def md(text):add('markdown',text)
    def code(text):add('code',text)
    md('''# J0：V-JEPA 2.1-Base 基线

新上传 `VJEPA_J0_Code.zip` 和本Notebook；复用上次验证的 `fitguide_vjepa_probe` 权重及 `fitguide_kfe_v2` 视频。
794段训练原片，不加入额外增强、不做MD。32帧、384分辨率、末2层与最终归一化微调、batch4，固定20轮。
开发集170段选轮次，校准集171段选阈值；243段valid已经用于开发比较，不是独立验收。正式test不读取。

先做真实batch4分类和MD更新检查，统一后续四组可行设置；检查模型丢弃。随后重新加载官方权重训练J0。
''')
    md('## 1. 查找上传包并复用数据\n显示校验进度，不递归搜索整块磁盘，不覆盖旧实验。找不到旧资源时才要求上传原来的包。')
    helpers=''.join(next(c for c in template['cells'] if c['cell_type']=='code')['source']).split("print('[1/4]")[0]
    helpers=helpers.replace("PROJECT=BASE/'fitguide_md_resolution'","PROJECT=BASE/'fitguide_vjepa_j0'")
    code(helpers+'''print('[1/3] J0代码',flush=True)
unpack('VJEPA_J0_Code.zip',PROJECT,'CODE_SHA')
assert digest(PROJECT/'experiment.json')=='REF_SHA','配置版本不符'
reference=json.loads((PROJECT/'experiment.json').read_text(encoding='utf-8'))
for name,expected in reference['code_sha256'].items():assert digest(PROJECT/name)==expected,'代码版本不符：'+name
print('[2/3] KFE视频',flush=True)
if not (DATA/'dataset.json').is_file():unpack('KFE_PAI_v2.zip',DATA,reference['labeled_bundle_sha256'])
assert digest(DATA/'dataset.json')==reference['labeled_dataset_sha256'],'KFE数据版本不符'
ASSETS=BASE/'fitguide_vjepa_probe'
print('[3/3] 复用V-JEPA权重：',ASSETS,flush=True)
if not (ASSETS/'encoder.pt').is_file():
    unpack('VJEPA21_Base_Probe.zip',ASSETS,reference['probe_bundle_sha256'])
assert digest(ASSETS/'reference.json')==reference['probe_reference_sha256'],'V-JEPA验证包版本不符'
assert digest(ASSETS/'encoder.pt')==reference['encoder_sha256'],'官方编码器版本不符'
print('第一节完成：',PROJECT,flush=True)
'''.replace('CODE_SHA',code_sha).replace('REF_SHA',ref_sha))
    md('## 2. 复用环境\n保持现有GPU版torch，复用旧验证包的私有deps。不会安装或升级torch。')
    code('''VENV_PY=None
check="import torch,torchvision,cv2,numpy,sklearn,matplotlib;assert torch.cuda.is_available();print('torch:',torch.__version__,'GPU:',torch.cuda.get_device_name(0))"
for path in (DATA/'.venv/bin/python',Path(sys.executable)):
    if not path.is_file():continue
    r=subprocess.run([str(path),'-c',check],capture_output=True,text=True)
    if r.returncode==0:VENV_PY=path;print(r.stdout);break
    print('该环境不可用：',path,r.stderr[-1200:],flush=True)
assert VENV_PY is not None,'需要此前可用的GPU环境及matplotlib；保留报错供检查，不要重装torch'
if not (ASSETS/'deps/timm').is_dir():
    subprocess.run([str(VENV_PY),'-m','pip','install','--no-deps','--target',str(ASSETS/'deps'),
        '--index-url','https://mirrors.aliyun.com/pypi/simple','-r',str(ASSETS/'requirements.txt')],check=True)
SCRIPT=PROJECT/'train_vjepa_j0.py'
def run(*arguments):
    return subprocess.run([str(VENV_PY),'-u',str(SCRIPT),*map(str,arguments)],check=True,cwd=PROJECT)
''')
    md('## 3. 数据校验和小规模程序检查\n应核对1378段原片，其中fit794段。用真实权重、相同32帧/384/batch4检查整个流程，但只用极少原片训练2轮；分数没有效果意义。已经完成的小检查会直接复用。')
    code('''SMOKE=PROJECT/'runs/j0_program_smoke'
SMOKE_ARGS=['--assets',ASSETS,'--data',DATA,'--output',SMOKE,'--smoke','--workers',0]
run('audit','--assets',ASSETS,'--data',DATA,'--output',SMOKE)
run('preflight',*SMOKE_ARGS)
run('train',*SMOKE_ARGS)
print('程序检查完成。上述smoke=true的分数不是J0正式效果。',flush=True)
''')
    md('## 4. 正式batch4检查和计划\n分类及MD各2次真实更新，检查骨干/分类头更新、冻结参数保持。两类检查都通过才锁定后续共同设置；不会自动降帧或改批量。MD检查只测资源，不为J0生成适配权重。')
    code('''RUN=PROJECT/'runs/j0_seed42'
MAX_HOURS=4.0
COMMON=['--assets',ASSETS,'--data',DATA,'--output',RUN,'--workers',2,'--max-hours',MAX_HOURS]
run('preflight',*COMMON)
print(json.dumps(json.loads((RUN/'plan.json').read_text(encoding='utf-8')),ensure_ascii=False,indent=2))
''')
    md('## 5. 后台启动／断点恢复J0\n固定20轮，每轮199个训练batch。开发集选最佳轮次，全部完成后才用校准集选阈值。累计训练预算4小时，预算耗尽保存并退出，不会自动停止PAI实例。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout)
if state['runner_active']:print('后台正在运行，请看第6节。')
elif state['complete']:print('J0已经完成，请下载结果。')
else:
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'console.log').open('a',encoding='utf-8') as log:
        process=subprocess.Popen([str(VENV_PY),'-u',str(SCRIPT),'train',*map(str,COMMON)],cwd=PROJECT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('后台PID：',process.pid,'；日志：',RUN/'console.log',flush=True)
''')
    md('## 6. 查看实时状态\n可重复运行。complete=true且runner_active=false才代表训练、校准及打包结束。loss不是识别准确率。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout);print(json.dumps(state,ensure_ascii=False,indent=2))
if (RUN/'console.log').is_file():
    with (RUN/'console.log').open(encoding='utf-8',errors='replace') as stream:lines=stream.readlines()
    print(''.join(lines[-8:]))
if state['complete']:print(json.dumps(json.loads((RUN/'evaluation.json').read_text(encoding='utf-8')),ensure_ascii=False,indent=2))
''')
    md('## 7. 下载结果\n下载reports和weights两份ZIP。weights是末两层差量和分类头，恢复候选模型还需要ASSETS里的官方encoder.pt；完整续训另需保留RUN/last_state.pt。下载完成后停止实例。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout);assert state['complete'] and not state['runner_active'],'J0未全部结束，请看第6节'
run('export','--output',RUN)
print('请在左侧文件区下载：',*sorted(RUN.parent.glob(RUN.name+'_*.zip')),sep='\\n')
''')
    md('''## 暂停及恢复

要停止实例前，在新代码单元格执行 `run('pause','--output',RUN)`，再运行第6节确认 `runner_active=false` 后停止实例。
保留实例磁盘及所有目录，不删除实例。保存每个完整epoch；中途未完成的一轮从该轮开头重跑。
下次启动实例后执行1、2、4、5节即可继续原J0。若提示budget_stopped，增大第4节MAX_HOURS（累计预算）后再执行4、5节。
预算退出不会停止云实例或自动结束计费。

J0不是冻结编码器只训练分类头，也不包含MD学习；这里只训练KFE。完成后再比较J1、J2、J3。
''')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=template['metadata'])


def package(output):
    if output.exists():raise ValueError('Preserve the frozen J0 release; choose a new output')
    output.mkdir(parents=True)
    ref=reference();j0.shared.save_json(output/'experiment.json',ref)
    archive=output/'VJEPA_J0_Code.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in FILES:z.write(ROOT/'training'/name,name)
        z.write(output/'experiment.json','experiment.json')
        z.write(ROOT/'docs/VJEPA_J0基线训练.md','README.md')
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('J0 code CRC failure')
    book=notebook(j0.shared.sha256(archive),j0.shared.sha256(output/'experiment.json'))
    for c in book['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),'VJEPA_J0.ipynb','exec')
    j0.shared.save_json(output/'VJEPA_J0.ipynb',book)
    result=dict(package=str(archive),bytes=archive.stat().st_size,sha256=j0.shared.sha256(archive),
        notebook=str(output/'VJEPA_J0.ipynb'),reuses_existing_probe_assets=True,
        a10_batch4_verified=False,formal_j0_training_started=False)
    j0.shared.save_json(output/'kit_audit.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/exports/vjepa_j0_ready')
    package(parser.parse_args().output)
