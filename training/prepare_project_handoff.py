"""Build four explicit, verified handoff ZIPs without staging duplicate media."""
from __future__ import annotations
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from handoff.load_originals import digest,load_originals
from handoff.verify_handoff import safe_relative

NAMES={'code':'01_CONTEXT_CODE.zip','data':'02_ORIGINAL_VIDEOS.zip',
       'poses':'03_POSE_CACHES.zip','models':'04_MODEL_ASSETS.zip'}
TESTS=['test_rtmw_pose_pilot','test_rtmw_subjects','test_rtmw_quality','test_rtmw_full',
       'test_rtmw_full_review','test_vjepa_pose_fusion','test_rtmw_target_preview']


def build(output):
    output=output.resolve();output.mkdir(parents=True,exist_ok=True)
    if any((output/n).exists() for n in NAMES.values()):raise ValueError('Use a new output directory; existing ZIPs are preserved')
    entries={p:{} for p in NAMES};all_names=set();adaptations=[]
    def add(part,source,arc=None):
        source=Path(source);arc=arc or source.relative_to(ROOT).as_posix();safe_relative(arc)
        if arc in all_names:raise ValueError('Duplicate payload path: '+arc)
        if not source.is_file():raise FileNotFoundError(source)
        all_names.add(arc);entries[part][arc]=source
    def tree(part,relative):
        base=ROOT/relative
        if not base.exists():raise FileNotFoundError(base)
        for f in sorted(base.rglob('*')):
            if not f.is_file() or any(x in f.parts for x in ('__pycache__','.git','.venv','node_modules')) or f.suffix in ('.pyc','.pyo') or f.name in ('runner.lock','pause.request'):continue
            add(part,f)
    def virtual(part,arc,value):
        safe_relative(arc)
        if arc in all_names:raise ValueError('Duplicate virtual path')
        all_names.add(arc);entries[part][arc]=value.encode('utf-8')

    # Include only the transitive local Python imports of active entrypoints/tests.
    seeds=['rtmw_target_preview','rtmw_target_tracking','cache_rtmw_full','review_rtmw_full','apply_rtmw_full_review',
           'check_rtmw_subjects','check_rtmw_quality','check_rtmw_flip','rtmw_subject_cache',
           'vjepa_pose_fusion','check_vjepa_pose_fusion','train_vjepa_j0','train_vjepa_j1']
    pending=[ROOT/'training'/(n+'.py') for n in seeds]+[ROOT/'tests'/(n+'.py') for n in TESTS]
    visited=set()
    while pending:
        f=pending.pop()
        if f in visited:continue
        visited.add(f);add('code',f)
        for node in ast.walk(ast.parse(f.read_text(encoding='utf-8'))):
            modules=[]
            if isinstance(node,ast.Import):modules=[x.name for x in node.names]
            elif isinstance(node,ast.ImportFrom):
                if node.module in (None,'training','tests'):modules=[(node.module+'.' if node.module else '')+x.name for x in node.names]
                else:modules=[node.module]
            for module in modules:
                parts=module.split('.')
                path=ROOT.joinpath(*parts).with_suffix('.py') if parts[0] in ('training','tests','handoff') else f.parent/(parts[0]+'.py')
                if path.is_file() and path not in visited:pending.append(path)
    for name in ('__init__.py','rtmw_target_preview.html','启动选人预览.cmd','prepare_project_handoff.py'):
        f=ROOT/'training'/name
        if f.is_file() and f not in visited:add('code',f)
    for f in (ROOT/'tests/__init__.py',ROOT/'context-summary.md',ROOT/'README.md',ROOT/'requirements.txt',ROOT/'requirements-dev.txt',ROOT/'run_fitguide.py',ROOT/'.gitignore',ROOT/'CONTRIBUTING.md'):
        if f.exists():add('code',f)
    for rel in ('handoff','backend','miniprogram','deploy'):
        for f in sorted((ROOT/rel).rglob('*')):
            if not f.is_file() or any(p in f.parts for p in ('__pycache__','data','node_modules','.git')) and rel=='backend':continue
            if '__pycache__' in f.parts or f.suffix in ('.pyc','.pyo','.pem','.key') or f.name.startswith('.env') or f.name in ('sessions.json','project.private.config.json'):continue
            if rel=='handoff' and f.name=='file_manifest.json':continue
            arc=f.relative_to(ROOT).as_posix()
            if arc in all_names:continue
            if arc=='miniprogram/config.js':
                virtual('code',arc,"module.exports = { BASE_URL: 'http://127.0.0.1:8000', AUTH_MODE: 'wechat' }\n")
                adaptations.append(dict(path=arc,reason='handoff local endpoint; original project unchanged'));continue
            if f.name=='project.config.json':
                config=json.loads(f.read_text(encoding='utf-8'));config['appid']='touristappid'
                virtual('code',arc,json.dumps(config,ensure_ascii=False,indent=2)+'\n');adaptations.append(dict(path=arc,reason='handoff placeholder AppID'));continue
            add('code',f)
    for rel in ('docs/VJEPA_选人预览工具.md','docs/VJEPA_姿态融合后续计划.md','docs/VJEPA_全量骨架缓存.md'):
        add('code',ROOT/rel)
    for rel in ('reports/vjepa_j0_review_20261210','reports/vjepa_j1_review_20261211',
                'reports/rtmw_pose_pilot_rgb_20261211','reports/rtmw_subjects_v2_20261211',
                'reports/rtmw_quality_20261211','reports/rtmw_full_quality_20261211','reports/rtmw_target_preview_20261212'):
        tree('code',rel)
    for folder in ('vjepa_j0_release','vjepa_j1_release','kfe_md_temporal_ready','kfe_cvcspc_ready'):
        f=ROOT/'data/exports'/folder/'experiment.json'
        if f.is_file():add('code',f)
    if (ROOT/'data/exports/vjepa_j1_release/j0_reference').exists():tree('code','data/exports/vjepa_j1_release/j0_reference')

    data=load_originals(ROOT/'work/md_m2_data')
    add('data',ROOT/'work/md_m2_data/dataset.json')
    for r in data['samples']:add('data',ROOT/'work/md_m2_data'/r['path'])
    virtual('data','handoff/originals_manifest.json',json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    for rel in ('work/rtmw_full_quality_20261211','work/rtmw_full_reviewed_20261211',
                'work/rtmw_quality_cache_48','work/rtmw_quality_reviewed_cache_48','work/rtmw_subject_cache_48'):
        tree('poses',rel)
    evidence=json.loads((ROOT/'reports/rtmw_target_preview_20261212/browser_check.json').read_text(encoding='utf-8'))
    for r in evidence['summaries']:
        f=ROOT/'work/rtmw_target_preview'/r['video_id']/'runs'/(r['run_id']+'.json')
        add('poses',f,'handoff/evidence/target_preview/'+r['id'].replace(':','_')+'.json')

    for name in ('detector.onnx','pose.onnx','reference.json'):add('models',ROOT/'work/rtmw_assets'/name)
    tree('models','work/vjepa_probe_assets')
    add('models',Path.home()/'Downloads/j1_seed42_weights.zip','work/j1_seed42_weights.zip')
    # Fail before writing ZIPs if required frozen J1 resources are incomplete.
    ref=json.loads((ROOT/'work/vjepa_probe_assets/reference.json').read_text(encoding='utf-8'))
    for name,expected in ref['files'].items():
        arc='work/vjepa_probe_assets/'+name
        if arc not in entries['models'] or digest(entries['models'][arc])!=expected:raise ValueError('Frozen V-JEPA asset missing/changed: '+name)
    for name,expected in ref['code_sha256'].items():
        if digest(ROOT/'training'/name)!=expected:raise ValueError('Frozen source changed')

    files=[]
    for part,members in entries.items():
        total=0
        for arc,source in members.items():
            size=len(source) if isinstance(source,bytes) else source.stat().st_size
            sha=hashlib.sha256(source).hexdigest() if isinstance(source,bytes) else digest(source)
            files.append(dict(part=part,path=arc,bytes=size,sha256=sha));total+=size
        print(json.dumps(dict(part=part,files=len(members),input_MiB=round(total/1024**2,2))),flush=True)
    file_manifest=dict(protocol='fitguide_handoff_v1',date='2026-12-12',files=files,adaptations=adaptations,
        inventory_self_excluded=True,original_videos=1378,augmentation_media_included=False,formal_test_included=False,
        virtual_environments_included=False,credentials_or_user_sessions_included=False)
    text=json.dumps(file_manifest,ensure_ascii=False,indent=2)+'\n'
    (output/'file_manifest.json').write_text(text,encoding='utf-8')
    virtual('code','handoff/file_manifest.json',text)
    virtual('code','START_HERE.md','# FitGuide交接\n\n先读context-summary.md，然后按handoff/README.md解压其余三包、校验和配置环境。\n')
    archives=[];inventory={r['path']:r for r in files}
    for part,name in NAMES.items():
        path=output/name;print('PACK_START',name,flush=True)
        with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            for number,(arc,source) in enumerate(sorted(entries[part].items()),1):
                compressed=Path(arc).suffix.lower() not in ('.mp4','.npz','.jpg','.jpeg','.png','.zip','.gif','.webp')
                mode=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
                if isinstance(source,bytes):z.writestr(arc,source,compress_type=mode,compresslevel=1 if compressed else None)
                else:z.write(source,arc,compress_type=mode,compresslevel=1 if compressed else None)
                if number%500==0:print(json.dumps(dict(archive=name,packed=number,total=len(entries[part]))),flush=True)
        # CRC reads every payload; paths/duplicates and decoded bytes are verified.
        with zipfile.ZipFile(path) as z:
            if len(z.namelist())!=len(set(z.namelist())) or z.testzip() is not None:raise ValueError('ZIP structure/CRC failed')
            for info in z.infolist():
                safe_relative(info.filename)
                expected=inventory.get(info.filename)
                if expected:
                    h=hashlib.sha256()
                    with z.open(info) as f:
                        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
                    if h.hexdigest()!=expected['sha256'] or info.file_size!=expected['bytes']:raise ValueError('Payload changed during packing')
        archives.append(dict(file=name,bytes=path.stat().st_size,sha256=digest(path),members=len(entries[part]),crc_passed=True,payload_hashes_passed=True))
        print(json.dumps(archives[-1]),flush=True)
    result=dict(protocol='fitguide_handoff_v1',date='2026-12-12',archives=archives,
                total_bytes=sum(a['bytes'] for a in archives),original_videos=1378,original_video_bytes=sum((ROOT/'work/md_m2_data'/r['path']).stat().st_size for r in data['samples']))
    (output/'archive_checksums.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (output/'README.md').write_text((ROOT/'handoff/README.md').read_text(encoding='utf-8'),encoding='utf-8')
    print('HANDOFF_COMPLETE',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'data/exports/fitguide_handoff_20261212');a=p.parse_args();build(a.output)
