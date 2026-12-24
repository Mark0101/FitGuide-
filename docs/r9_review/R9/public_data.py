"""Fetch only data archives, by byte range. Do not execute code from the archives."""
from pathlib import Path
import json,hashlib,zipfile,sys,urllib.request as u,concurrent.futures as cf,time

def url(src,headers=None):return u.urlopen(u.Request(src,headers={'User-Agent':'FitGuide-Research/1.0',**(headers or {})}),timeout=40)
def check(dst,f):return dst.exists() and dst.stat().st_size==f['size'] and 'md5:'+hashlib.md5(dst.read_bytes()).hexdigest()==f['checksum']
def chunk(job):
    dst,f,start,end=job
    child=dst.with_name(dst.name+'.%09d.part'%start)
    if child.is_file() and child.stat().st_size==end-start+1:return child
    for retry in range(6):
        try:
            with url(f['links']['self'],{'Range':f'bytes={start}-{end}'}) as resp:
                if resp.status==206:assert resp.headers['Content-Range']==f"bytes {start}-{end}/{f['size']}"
                elif start or end!=f['size']-1:raise IOError('server ignored range')
                data=resp.read();assert len(data)==end-start+1
            child.write_bytes(data);return child
        except Exception as e:
            print(dst.name,start,repr(e),flush=True);time.sleep(2+retry*2)
    raise IOError(child)
if __name__=='__main__':
    data=Path(sys.argv[1]); jobs=[]
    for n in sys.argv[2:] or ('19550070','24918574'):
        meta=data/(n+'.json');x=data/n;x.mkdir(exist_ok=True,parents=True)
        if not meta.exists():meta.write_bytes(url('https://zenodo.org/api/records/'+n).read())
        m=json.loads(meta.read_bytes());assert m['metadata']['license']['id']=='cc-by-4.0'
        for f in m['files']:
            if f['key'] not in ('00_Standard.zip','01_Err_Shallow.zip','02_Err_GoodMorning.zip','README.txt','dataset.rar'):continue
            dst=x/f['key']
            if not check(dst,f):jobs.append((dst,f))
    step=1536*1024
    with cf.ThreadPoolExecutor(6) as pool:
        tasks=[(dst,f,[pool.submit(chunk,(dst,f,i,min(i+step,f['size'])-1)) for i in range(0,f['size'],step)]) for dst,f in sorted(jobs,key=lambda j:j[1]['size'])]
        for dst,f,res in tasks:
            chunks=[r.result() for r in res];tmp=dst.with_suffix('.pending')
            with tmp.open('wb') as out:
                for c in chunks:out.write(c.read_bytes())
            assert check(tmp,f),dst
            if dst.suffix=='.zip':
                with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
            tmp.replace(dst)
            for c in chunks:c.unlink()
            print(dst,f['size'],'verified',flush=True)
