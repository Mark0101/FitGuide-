"""Fetch missing Fitness-7 members, with range and zip member integrity checks."""
import hashlib,json,struct,zlib,zipfile,time,sys,re
from pathlib import Path
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor,as_completed
folder=Path(sys.argv[1]); (folder/'extra').mkdir(exist_ok=True,parents=True)
url='https://data.mendeley.com/public-files/datasets/kgbb3yn47p/files/2499db21-0988-42a4-b068-0e79a8a3c51a/file_downloaded'
cat=json.loads((folder/'catalog.json').read_bytes());size=3113469788

def get(k):
    if not re.fullmatch('subject_[0-9]+_squat_(good|bad)_(side|diagonal|front)',k):raise ValueError(k)
    rec=cat[k];start=rec['offset'];end=start+rec['compressed_size']+1023
    for i in range(4):
        try:
            req=Request(url,headers={'Range':f'bytes={start}-{end}','User-Agent':'FitGuide-academic/1.0','Accept-Encoding':'identity'})
            with urlopen(req,timeout=34) as r:
                if r.status!=206 or r.getheader('Content-Range')!=f'bytes {start}-{end}/{size}': raise ValueError('bad range')
                body=r.read(end-start+1)
            n,m=struct.unpack_from('<HH',body,26); a=30+n+m
            if body[:4]!=b'PK\x03\x04' or body[30:30+n].decode()!=rec['path']:raise ValueError('file mismatch')
            data=zlib.decompress(body[a:a+rec['compressed_size']],-15)
            if len(data)!=rec['size'] or zlib.crc32(data)!=rec['crc32']:raise ValueError('CRC error')
            dest=folder/'extra'/(k+'.mp4');temp=dest.with_suffix('.tmp');temp.write_bytes(data);temp.replace(dest);return len(data)
        except Exception as e:
            if i==3:raise
            print('retry',k,i,str(e)[:56],flush=True);time.sleep(i+1)
existing={f.stem for d in [folder/'extra',*map(Path,sys.argv[2:])] for f in d.glob('*.mp4')}; need=sorted(set(cat)-existing);print('missing',len(need),flush=True)
with ThreadPoolExecutor(5) as pool:
    jobs={pool.submit(get,k):k for k in need}
    for j,f in enumerate(as_completed(jobs),1):
        print(j,jobs[f],f.exception() or f.result(),flush=True)
