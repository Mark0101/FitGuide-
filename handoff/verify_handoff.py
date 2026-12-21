"""Standard-library payload/archive verification, before installing ML packages."""
import argparse
import json
from pathlib import Path,PurePosixPath
import sys
import zipfile
try:
    from .load_originals import digest,load_originals
except ImportError:
    from load_originals import digest,load_originals


def safe_relative(name):
    p=PurePosixPath(name)
    if not name or '\\' in name or p.is_absolute() or '..' in p.parts or ':' in name:raise ValueError('Unsafe archive path')
    return p


def verify(root,archives=None,crc=False):
    root=Path(root).resolve();failures=[]
    if archives:
        folder=Path(archives);manifest=json.loads((folder/'archive_checksums.json').read_text(encoding='utf-8'));checked=0
        for r in manifest['archives']:
            path=folder/safe_relative(r['file'])
            if not path.is_file() or path.stat().st_size!=r['bytes'] or digest(path)!=r['sha256']:failures.append(r['file']);continue
            with zipfile.ZipFile(path) as z:
                names=z.namelist()
                if len(names)!=len(set(names)):raise ValueError('Duplicate ZIP member')
                for n in names:safe_relative(n)
                if crc and z.testzip() is not None:failures.append(r['file']+': CRC')
            checked+=1
        result=dict(mode='archives',checked=checked,failures=failures)
    else:
        manifest=json.loads((root/'handoff/file_manifest.json').read_text(encoding='utf-8'));checked=0
        for r in manifest['files']:
            path=root/safe_relative(r['path'])
            if not path.is_file() or path.stat().st_size!=r['bytes'] or digest(path)!=r['sha256']:failures.append(r['path'])
            checked+=1
        if not failures:
            data=load_originals(root/'work/md_m2_data',verify_files=False)
            assert len(data['samples'])==1378
            for p in (root/'work/vjepa_probe_assets/reference.json',):
                ref=json.loads(p.read_text(encoding='utf-8'))
                for rel,expected in ref['files'].items():
                    if digest(root/'work/vjepa_probe_assets'/safe_relative(rel))!=expected:failures.append(rel)
                for rel,expected in ref['code_sha256'].items():
                    if digest(root/'training'/safe_relative(rel))!=expected:failures.append('training/'+rel)
            with zipfile.ZipFile(root/'work/j1_seed42_weights.zip') as z:
                import hashlib
                name=next(n for n in z.namelist() if n.endswith('/best.pt'))
                if hashlib.sha256(z.read(name)).hexdigest()!='c01588d9a16d52faa9281c841fba6c7177edc66849a1d61bf4439c77fcf77628':failures.append('J1 best.pt')
        result=dict(mode='payload',checked=checked,originals=1378 if not failures else None,failures=failures)
    print(json.dumps(result,ensure_ascii=True));return not failures


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--archives',type=Path);p.add_argument('--crc',action='store_true');a=p.parse_args()
    sys.exit(0 if verify(a.root,a.archives,a.crc) else 1)
