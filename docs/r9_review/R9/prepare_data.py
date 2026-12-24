"""Prepare verified public study data in a new or existing research data folder."""
from pathlib import Path
import argparse,base64,hashlib,json,shutil,subprocess,sys,urllib.request
ROOT=Path(__file__).resolve().parent;SOURCES=ROOT/'sources'
LABEL_BLOB='dc2080c49cb295fb76d0cc3872b0960a22cf1973'
LABEL_SHA256='c41ae11c03c20a37b6dd4029a85d60093a932ca01d93c61e039952c2f379af47'

def run(script,*args):subprocess.run([sys.executable,'-B','-X','utf8',str(ROOT/script),*map(str,args)],check=True)
def copy_checked(src,dst):
    b=src.read_bytes()
    if dst.exists():
        if dst.read_bytes()!=b:
            # A full original Zenodo record is also acceptable when the file manifest is identical.
            if not src.name[0].isdigit() or json.loads(dst.read_bytes())['files']!=json.loads(b)['files']:raise ValueError(f'Existing {dst} differs from frozen source')
    else:dst.write_bytes(b)

def fetch_labels(dst):
    if dst.is_file():b=dst.read_bytes()
    else:
        req=urllib.request.Request('https://api.github.com/repos/Aashritha-2005/MotionIQ-Squat-analysis/git/blobs/'+LABEL_BLOB,headers={'User-Agent':'FitGuide-Research/1.0'})
        with urllib.request.urlopen(req,timeout=45) as response:r=json.load(response)
        assert r['sha']==LABEL_BLOB;b=base64.b64decode(r['content'])
    if hashlib.sha256(b).hexdigest()!=LABEL_SHA256:raise ValueError('MotionIQ label digest mismatch')
    if not dst.is_file():dst.write_bytes(b)

def main():
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--public-only',action='store_true');a=p.parse_args();d=a.data.resolve();d.mkdir(parents=True,exist_ok=True)
    for name in ('19550070.json','24918574.json'):copy_checked(SOURCES/name,d/name)
    run('public_data.py',d)
    exe=shutil.which('7z') or shutil.which('7z.exe')
    if exe is None:raise RuntimeError('Install 7-Zip and add 7z to PATH')
    record=d/'24918574';rar=record/'dataset.rar';dest=record/'records';dest.mkdir(exist_ok=True)
    members=['README.txt','final mapping.xlsx','KEY_INFO.xlsx','preprocessed_data\\p*\\points3d.trc','preprocessed_data\\p*\\reps.csv','preprocessed_data\\p*\\meta.json']
    subprocess.run([exe,'t',str(rar)],check=True);subprocess.run([exe,'x',str(rar),'-o'+str(dest),'-aos',*members],check=True)
    if a.public_only:return
    fetch_labels(d/'labels.csv');copy_checked(SOURCES/'fitness7_side_diagonal_catalog.json',d/'catalog.json')
    front=d/'frontal';front.mkdir(exist_ok=True);copy_checked(SOURCES/'fitness7_frontal_catalog.json',front/'catalog.json')
    for folder in (d,front):
        run('download.py',folder)
        catalog=json.loads((folder/'catalog.json').read_bytes());got={f.stem for f in (folder/'extra').glob('*.mp4')}
        if not set(catalog)<=got:raise RuntimeError(f'Missing data in {folder}: {sorted(set(catalog)-got)}')
if __name__=='__main__':main()
