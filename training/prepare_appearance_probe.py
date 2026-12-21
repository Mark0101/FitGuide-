"""Prepare reviewed appearance probes now; run frozen-model inference only after M4."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import zipfile

import cv2

from . import diagnose_appearance as probe
from .prepare_md_temporal import notebook as temporal_notebook

ROOT=Path(__file__).resolve().parents[1]
FILES=('diagnose_appearance.py','train_md_m2.py','train_md.py','md_data.py','train_kfe_video.py')
GARMENTS={
    'squat:47646_1':dict(roi=[.23,.35,.62,.81],hue_center=177,hue_radius=7),
    'squat:46558_3':dict(roi=[.32,.25,.88,.90],hue_center=115,hue_radius=20),
    'squat:37500_6':dict(roi=[.40,.15,.83,.68],hue_center=150,hue_radius=15),
    'squat:37405_1':dict(roi=[.34,.43,.62,.96],hue_center=125,hue_radius=25),
    'squat:46619_1':dict(roi=[.38,.28,.64,.90],hue_center=110,hue_radius=20),
    'squat:37070_1':dict(roi=[.22,.10,.70,.96],hue_center=155,hue_radius=12),
}


def make_notebook(code_sha,reference_sha):
    template=temporal_notebook(code_sha,reference_sha)
    old_codes=[''.join(c['source']) for c in template['cells'] if c['cell_type']=='code']
    cells=[]
    def add(kind,text):
        cell=dict(cell_type=kind,id=f'appearance-{len(cells):02d}',metadata={},source=text.splitlines(keepends=True))
        if kind=='code':cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    def md(text):add('markdown',text)
    def code(text):add('code',text)
    md('''# M4完成后：外观稳定性诊断

本Notebook不训练、不调阈值，不读取正式test。比较M3的160组和M4辅助监督组在同一批24段开发视频上的外观稳定性。仅需新上传小代码包 `KFE_Appearance_Code.zip` 和本Notebook。

先等待M4训练、比较和打包全部完成，再运行第3节检查；未完成时程序会停止提示。背景条件保留保守人体／杠铃／脚下保护区和明显运动像素；衣服局部变色只对复核过的少数有色衣服样本启用。不能据少量样本或背景小块不敏感就排除全部外观依赖。
''')
    md('## 1. 准备代码与旧数据路径\n带查找、校验和解压进度。旧数据优先复用，不复制训练权重。')
    prefix=old_codes[0].split("print('[1/4]")[0].replace("PROJECT=BASE/'fitguide_md_temporal'","PROJECT=BASE/'fitguide_kfe_appearance'")
    setup='''print('准备外观诊断代码',flush=True)
unpack('KFE_Appearance_Code.zip',PROJECT,'CODE_HASH')
assert digest(PROJECT/'appearance_reference.json')=='REFERENCE_HASH','诊断配置版本不同'
reference=json.loads((PROJECT/'appearance_reference.json').read_text())
for name,expected in reference['code_sha256'].items():assert digest(PROJECT/name)==expected,'代码版本不同：'+name
if not (DATA/'dataset.json').is_file():unpack('KFE_PAI_v2.zip',DATA,reference['labeled_bundle_sha256'])
assert digest(DATA/'dataset.json')==reference['dataset_sha256'],'数据版本不同'
M4_RUN=BASE/'fitguide_md_temporal/runs/temporal_seed42'
print('诊断代码：',PROJECT,'；数据：',DATA,'；等待完成的M4：',M4_RUN,flush=True)
'''.replace('CODE_HASH',code_sha).replace('REFERENCE_HASH',reference_sha)
    code(prefix+setup)
    md('## 2. 复用原环境\n优先使用KFE原环境，不替换torch或CUDA。')
    env=old_codes[1].replace("BASE/'fitguide_md_m1/.venv/bin/python'","BASE/'fitguide_md_temporal/.venv/bin/python'")
    env=env.replace('train_md_temporal.py','diagnose_appearance.py')
    code(env)
    md('## 3. 等待M4全部完成，再核对模型\n这里只检查完成状态、权重哈希及推理设置，不做诊断推理。M4仍运行时不会同时占用GPU。')
    code('''RUN=PROJECT/'runs/appearance_after_m4'
COMMON=['--data',DATA,'--m4-run',M4_RUN,'--output',RUN]
run('ready',*COMMON)
print('M4已完成，可以执行下一节的小规模诊断。')
''')
    md('## 4. 后台运行小诊断\n复用两份模型，只推理，不修改模型参数。按视频保存结果，中断后重跑本节会复用已完成视频。')
    code('''RUN.mkdir(parents=True,exist_ok=True)
r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout)
if state['runner_active']:print('诊断仍在运行，请看第5节。')
elif state['complete']:print('诊断完成，请看第5节。')
else:
    with (RUN/'console.log').open('a') as log:
        process=subprocess.Popen([str(VENV_PY),'-u',str(SCRIPT),'run',*map(str,COMMON)],cwd=PROJECT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('诊断后台PID：',process.pid,'；日志：',RUN/'console.log')
''')
    md('## 5. 查看状态并下载报告\n下载单个reports ZIP即可，无须再次下载模型。解压后打开appearance_report.html浏览原始和变色输入及预测。')
    code('''r=subprocess.run([str(VENV_PY),str(SCRIPT),'status','--output',str(RUN)],capture_output=True,text=True,check=True)
state=json.loads(r.stdout);print(json.dumps(state,ensure_ascii=False,indent=2))
if state['complete'] and not state['runner_active']:
    run('export','--output',RUN)
    print('在左侧文件区下载：',RUN.parent/(RUN.name+'_reports.zip'))
elif (RUN/'console.log').is_file():
    with (RUN/'console.log').open() as stream:lines=stream.readlines()
    print(''.join(lines[-8:]))
''')
    return dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=template['metadata'])


def prepare(data_root,output):
    probe.torch.set_num_threads(4)
    output=Path(output)
    if output.exists():raise ValueError('Use a new preview directory')
    source=json.loads((ROOT/'data/exports/kfe_e1/e1_reference.json').read_text(encoding='utf-8'))
    m4_file=ROOT/'data/exports/kfe_md_temporal_ready/experiment.json'
    m4=json.loads(m4_file.read_text(encoding='utf-8'))
    expected_scores={}
    with zipfile.ZipFile('C:/Users/18928/Downloads/resolution_seed42_reports.zip') as archive:
        scores=json.loads(archive.read('resolution_seed42/sensitivity.json'))
        expected_scores={r['id']:r['original'] for r in scores['records'] if r['size']==160}
    cohort=[];checks=[];cards=[]
    output.mkdir(parents=True);preview=output/'preview';preview.mkdir()
    for row in source['cohort']:
        case={k:v for k,v in row.items() if k!='reference_scores'}
        path=data_root/case['path']
        if probe.m2.sha256(path)!=case['sha256']:raise ValueError('Wrong diagnostic source video')
        capture=cv2.VideoCapture(str(path));ok,frame=capture.read();capture.release()
        if not ok:raise ValueError('Cannot read preview video')
        case.update(width=frame.shape[1],height=frame.shape[0],control_reference_score=expected_scores.get(case['id']))
        if case['id'] in GARMENTS:case['garment']=GARMENTS[case['id']]
        print('生成输入预览：'+case['id'],flush=True)
        x=probe.m2.base.read_clip(path,0.,case['duration'],32,160)
        masks=probe.appearance_masks(x,case)
        name=case['id'].replace(':','_')+'.jpg'
        probe.contact(x,case,preview/name)
        conditions=probe.BACKGROUND+(probe.GARMENT if case.get('garment') else ())
        details={condition:probe.transform(x,case,condition,masks)[1] for condition in conditions}
        checks.append(dict(id=case['id'],conditions=details))
        cards.append(f'<details open><summary>{html.escape(case["id"])} · KFE {case["label"]}</summary><img src="{name}" style="max-width:100%"><pre>{html.escape(json.dumps(details,ensure_ascii=False,indent=2))}</pre></details>')
        cohort.append(case)
    ref=dict(protocol=probe.PROTOCOL,dataset_sha256=m4['labeled_dataset_sha256'],labeled_bundle_sha256=m4['labeled_bundle_sha256'],
        control_checkpoint_sha256=m4['baseline']['checkpoint_sha256'],expected_m4_reference_sha256=probe.m2.sha256(m4_file),
        expected_m4_code_sha256=m4['code_sha256'],cohort=cohort,
        visual_review=dict(approved=False,note='Review intervention pictures before packaging; do not infer clothing segmentation or identity.'),
        code_sha256={name:probe.m2.sha256(ROOT/'training'/name) for name in FILES})
    probe.m2.write_json(output/'appearance_reference.json',ref);probe.m2.write_json(preview/'input_checks.json',checks)
    (preview/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>外观干预预览</title><body style="max-width:1000px;margin:auto;font:15px/1.6 system-ui"><h1>仅预览输入变化，不运行模型</h1><p>逐行条件名见图中英文。衣服颜色探针不是人体分割，请复核皮肤、杠铃和背景是否被误改。</p>'+''.join(cards)+'</body></html>',encoding='utf-8')
    print(json.dumps(dict(preview=str(preview/'index.html'),cases=len(cohort),garment_cases=sum('garment' in r for r in cohort),inference_performed=False)))
    return ref


def package(output):
    output=Path(output);ref_path=output/'appearance_reference.json'
    ref=json.loads(ref_path.read_text(encoding='utf-8'))
    if not ref['visual_review']['approved']:raise ValueError('Complete intervention visual review first')
    for name,expected in ref['code_sha256'].items():
        if probe.m2.sha256(ROOT/'training'/name)!=expected:raise ValueError('Preview code changed; regenerate the preview')
    archive_path=output/'KFE_Appearance_Code.zip'
    if archive_path.exists():raise ValueError('Do not overwrite an existing diagnostic package')
    with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:archive.write(ROOT/'training'/name,name)
        archive.write(ref_path,'appearance_reference.json')
        archive.write(ROOT/'docs/外观稳定性诊断.md','README.md')
        archive.writestr('requirements.txt','numpy==1.26.4\nopencv-python-headless==4.11.0.86\nscikit-learn==1.5.2\n')
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:raise ValueError('Code package CRC failure')
    book=make_notebook(probe.m2.sha256(archive_path),probe.m2.sha256(ref_path))
    for cell in book['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'Appearance.ipynb','exec')
    probe.m2.write_json(output/'KFE_Appearance.ipynb',book)
    result=dict(package=str(archive_path),bytes=archive_path.stat().st_size,notebook=str(output/'KFE_Appearance.ipynb'),
                sha256=probe.m2.sha256(archive_path),training_performed=False,diagnostic_inference_performed=False,requires_completed_m4=True)
    probe.m2.write_json(output/'kit_audit.json',result);print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('prepare','package'),required=True)
    p.add_argument('--data',type=Path,default=ROOT/'work/md_m2_data')
    p.add_argument('--output',type=Path,default=ROOT/'data/exports/kfe_appearance_probe')
    a=p.parse_args()
    prepare(a.data,a.output) if a.stage=='prepare' else package(a.output)
