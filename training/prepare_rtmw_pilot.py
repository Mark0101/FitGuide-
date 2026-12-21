"""Download pinned RTMW inference assets into the workspace, never the training venv."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import requests

ROOT=Path(__file__).resolve().parents[1]
MODELS={
    'detector':dict(url='https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip',input_size=[640,640]),
    'pose':dict(url='https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip',input_size=[288,384]),
}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def download(session,url,path,expected=None):
    if path.exists():
        if expected and sha256(path)!=expected:raise ValueError('Existing download checksum differs: '+str(path))
        return
    partial=path.with_suffix(path.suffix+'.partial');path.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(20):
        offset=partial.stat().st_size if partial.exists() else 0
        try:
            with session.get(url,stream=True,headers={'Range':f'bytes={offset}-'} if offset else {},timeout=(20,60)) as r:
                r.raise_for_status();append=offset>0 and r.status_code==206;done=offset if append else 0;last=time.monotonic()
                if append and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise ValueError('Invalid resume range')
                with partial.open('ab' if append else 'wb') as f:
                    for block in r.iter_content(256*1024):
                        f.write(block);done+=len(block)
                        if done>1024**3:raise ValueError('Unexpectedly large download')
                        if time.monotonic()-last>10:print(json.dumps(dict(download=path.name,MiB=round(done/1024**2,1))),flush=True);last=time.monotonic()
            break
        except requests.RequestException as e:
            if attempt==19:raise
            print('RETRY_DOWNLOAD',path.name,type(e).__name__,attempt+1,flush=True);time.sleep(2)
    if expected and sha256(partial)!=expected:raise ValueError('Download checksum mismatch: '+str(path))
    partial.replace(path);print('DOWNLOADED',path.name,sha256(path),flush=True)


def prepare(output,direct=False):
    output.mkdir(parents=True,exist_ok=True);manifest=output/'reference.json'
    if manifest.exists():
        ref=json.loads(manifest.read_text(encoding='utf-8'))
        for info in ref['models'].values():
            if sha256(output/info['file'])!=info['sha256']:raise ValueError('Cached model changed')
        print('REUSE_VERIFIED_ASSETS',output,flush=True);return ref
    session=requests.Session();session.trust_env=not direct
    pins=[('rtmlib','0.0.16'),('onnxruntime-gpu','1.23.2')]
    for name,version in [('tqdm','4.67.1'),('coloredlogs','15.0.1'),('humanfriendly','10.0'),('flatbuffers','25.2.10')]:
        try:importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:pins.append((name,version))
    wheels=[];packages=[]
    for name,version in pins:
        r=session.get(f'https://pypi.org/pypi/{name}/{version}/json',timeout=(20,60));r.raise_for_status();meta=r.json()
        candidates=[f for f in meta['urls'] if f['filename'].endswith('py3-none-any.whl') or f['filename'].endswith('cp312-cp312-win_amd64.whl')]
        if len(candidates)!=1:raise ValueError('Need exactly one matching wheel: '+name)
        file=candidates[0];path=output/'downloads'/file['filename'];download(session,file['url'],path,file['digests']['sha256']);wheels.append(path)
        packages.append(dict(name=name,version=version,file=path.relative_to(output).as_posix(),sha256=file['digests']['sha256']))
    deps=output/'deps'
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--no-cache-dir','--no-index','--no-deps','--target',str(deps),*map(str,wheels)],check=True)
    models={}
    for name,info in MODELS.items():
        archive=output/'downloads'/(name+'.zip');download(session,info['url'],archive)
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise ValueError('Model archive CRC failed')
            files=[i for i in z.infolist() if i.filename.endswith('.onnx')]
            if len(files)!=1:raise ValueError('Need exactly one ONNX graph: '+str([i.filename for i in files]))
            path=output/(name+'.onnx');path.write_bytes(z.read(files[0]))
        models[name]=dict(info,file=path.name,sha256=sha256(path),archive_sha256=sha256(archive))
    ref=dict(protocol='fitguide_rtmw_assets_v1',models=models,packages=packages,
        keypoint_layout='COCO WholeBody 133, to_openpose=False',training_environment_unchanged=True,
        sources=['https://github.com/Tau-J/rtmlib','https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html'])
    manifest.write_text(json.dumps(ref,ensure_ascii=False,indent=2),encoding='utf-8');print('ASSETS_READY',output,flush=True);return ref


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'work/rtmw_assets');p.add_argument('--direct',action='store_true')
    a=p.parse_args();prepare(a.output,a.direct)
