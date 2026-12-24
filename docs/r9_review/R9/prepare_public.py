"""Read published skeletons, verify manifests, project 3D to matched side/frontal views."""
import csv,sys,zipfile,json,hashlib,collections,io,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from transfer_features import np,clip_features,LABELS
from sheet_data import sheet
from train import save,write_csv

def part(source,p):
    if source=='z3':return 'test' if p in 'DHMS' else 'val' if p in 'CGO' else 'train'
    return 'test' if int(p[1:]) in (6,11,16,21,26,29) else 'val' if int(p[1:]) in (5,10,15,20,25) else 'train'

def pack(src,p,clip,rep,label,side,front=None):
    feat,status=clip_features(side,front)
    if src=='z2':feat.pop('forward_lean',None) # no pixel aspect ratio, no comparable tilt class
    return dict(src=src,group=src+'_'+p,split=part(src,p),clip=clip,rep=int(rep),label=label,status=status,features=feat)

def mp(data,meta):
    seen={};ids={};raw=0;used=[]
    for path in sorted((data/'19550070').glob('*.zip')):
        with zipfile.ZipFile(path) as z:
            for k in z.namelist():
                if not k.endswith('.csv'):continue
                name=Path(k).stem;p,cls,i=name.split('_');raw+=1
                content=z.read(k);sha=hashlib.sha256(content).hexdigest()
                if sha in seen:
                    assert seen[sha]==name;continue
                assert name not in ids;seen[sha]=name;ids[name]=sha
                label={'GM':'good_morning','Shallow':'insufficient_depth','Standard':'correct'}[cls]
                values=np.loadtxt(io.BytesIO(content),delimiter=',',skiprows=1,ndmin=2)
                assert values.shape[1]==133 and np.all(np.diff(values[:,0])>0)
                v=values[:,1:].reshape(-1,33,4)[:,[0,2,5,7,8,11,12,13,14,15,16,23,24,25,26,27,28]]
                pose=v[:,:,[0,1,3]].copy();pose[:,:,:2]*=1000
                r=pack('z2',p,name,i,label,pose[::3]);used.append(r)
    meta['z2']=dict(entries=raw,unique=len(seen),duplicates=raw-len(seen),source_file_hashes=ids)
    assert len(used)==344
    return used

def project(path):
    with path.open('r',encoding='utf-8-sig') as f:
        head=[next(f) for _ in range(5)];names=[s for s in head[3].strip().split('\t')[2:] if s];assert len(names)==22
        idx=[names.index(k) for k in ('LShoulder','RShoulder','LHip','RHip','LKnee','RKnee','LAnkle','RAnkle')]
        arr=np.genfromtxt(f,delimiter='\t',usecols=[0]+[2+i*3+j for i in idx for j in range(3)])
    assert (arr[:,0]==np.arange(len(arr))).all()
    xyz=arr[:,1:].reshape(-1,4,2,3);xz=xyz[...,[0,2]]
    missing=(xyz==0).all(-1)|~np.isfinite(xyz).all(-1)
    lateral=xz[:,1,0]-xz[:,1,1];norm=np.linalg.norm(lateral,axis=1)
    lateral/=norm.clip(.0001)[:,None];sag=lateral[:,::-1]*[1,-1]
    def view(axis):
        x=(xz*axis[:,None,None,:]).sum(-1);y=-xyz[...,1];ok=np.isfinite(x+y)&(norm[:,None,None]>.04)&~missing
        ok[:,0] &= ~missing[:,0].any(1)[:,None]
        out=np.zeros((len(x),17,3));out[:,[5,6,11,12,13,14,15,16]]=np.stack([x*1000,y*1000,ok],-1).reshape(-1,8,3)
        return out
    return view(sag),view(lateral)

def tri(data,meta):
    root=data/'24918574/records';key=list(sheet(root/'KEY_INFO.xlsx'))[1:];labels={r['A']:r['B'].strip('" ') for r in list(sheet(root/'final mapping.xlsx'))[1:]}
    assert len(labels)==len(key)==132;rows=[];inventory=[];digests=set()
    for r in key:
        k=r['A'];p=r['B'].split('_')[0];d=root/'preprocessed_data'/k;label=labels[k]
        assert json.loads((d/'meta.json').read_bytes())['error_performed'].strip('" ')==label
        reps=list(csv.DictReader((d/'reps.csv').open())) if (d/'reps.csv').exists() else []
        inventory.append(dict(clip=k,person=p,split=part('z3',p),condition=label,segments=len(reps),note=r['C']))
        if not reps:continue
        file=d/'points3d.trc';sig=hashlib.sha256(file.read_bytes()).hexdigest();assert sig not in digests;digests.add(sig)
        side,front=project(file)
        for rep in reps:
            a,b=map(int,(rep['start_frame'],rep['end_frame']));assert 0<=a<b<len(side)
            rows.append(pack('z3',p,k,rep['rep_no'],label,side[a:b+1:3],front[a:b+1:3]))
    meta['z3']=inventory
    return rows

def main(data,out):
    out.mkdir(parents=True,exist_ok=True);meta={};rows=mp(data,meta)+tri(data,meta)
    for src in ('z2','z3'):
        rec=[r for r in rows if r['src']==src];print(src,len(rec),collections.Counter(r['label'] for r in rec),collections.Counter(r['status'] for r in rec))
        parts=[{r['group'] for r in rec if r['split']==part} for part in ('train','val','test')];assert len(set.union(*parts))==sum(map(len,parts));print(parts)
    save(out/'public_inventory.json',meta);save(out/'public_features.json',rows)
    write_csv(out/'public_rows.csv',[{**{k:v for k,v in r.items() if k!='features'},'eligible':','.join(t for t in r['features'] if r['label'] in ('correct',LABELS[t]))} for r in rows])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
