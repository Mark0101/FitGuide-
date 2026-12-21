"""Read the unchanged source manifest, filtering before checking media paths."""
import hashlib
import json
from pathlib import Path

DATASET_SHA='855d8cbc0d4fa83e37c2a7c3a39abf6156350c965f83f5a8d150bebeaffd9f58'
PARTS={'fit':(794,535),'development':(170,121),'calibration':(171,125),'external_validation':(243,158)}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def load_originals(root,verify_files=True):
    root=Path(root).resolve();manifest=root/'dataset.json'
    if digest(manifest)!=DATASET_SHA:raise ValueError('Source manifest changed')
    data=json.loads(manifest.read_text(encoding='utf-8'))
    if data.get('formal_test_included'):raise ValueError('Formal test is prohibited')
    rows=[r for r in data['samples'] if not r.get('augmentation')]
    if len(rows)!=1378 or len({r['id'] for r in rows})!=1378:raise ValueError('Original scope changed')
    groups={};hashes={}
    for part,(count,errors) in PARTS.items():
        selected=[r for r in rows if r['partition']==part]
        if len(selected)!=count or sum(r['label'] for r in selected)!=errors:raise ValueError('Partition changed')
    for r in rows:
        if r['label'] not in (0,1) or groups.setdefault(r['group'],r['partition'])!=r['partition'] or hashes.setdefault(r['sha256'],r['partition'])!=r['partition']:raise ValueError('Label or partition leakage')
        path=(root/r['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():raise ValueError('Missing original or unsafe path')
        if verify_files and digest(path)!=r['sha256']:raise ValueError('Original media changed: '+r['id'])
    return dict(data,samples=rows,counts={p:{'videos':n,'error':y,'noerror':n-y} for p,(n,y) in PARTS.items()},
                original_source_manifest_sha256=DATASET_SHA,augmentation_files_required=False)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]/'work/md_m2_data';data=load_originals(root)
    print(json.dumps(dict(videos=len(data['samples']),counts=data['counts'],original_hashes_verified=True)))
