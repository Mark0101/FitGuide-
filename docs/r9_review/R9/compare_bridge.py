from pathlib import Path
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import summary,save,np,TASKS
from build import build
p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.partial=False
build(a,'bridge12');report={}
for profile in ('safe12','carry12','bridge12'):
    data=json.loads((a.data/(profile+'_table.json')).read_bytes());inv=json.loads((a.data/(profile+'_inventory.json')).read_bytes());s=report[profile]={}
    s['locked_frames']=sum(d['locked'] for d in inv.values());s['total_frames']=sum(d['samples'] for d in inv.values())
    if profile=='bridge12':
        s.update(crop_hits=0,crop_attempts=0)
        for file in (a.data/profile).glob('*.npz'):
            with np.load(file,allow_pickle=False) as z:
                for k in ('crop_hits','crop_attempts'):s[k]+=int(z[k])
    print(profile,s)
    for group in ('train','val','test'):
        for task in TASKS:
            rows=[r for r in data if r['task']==task and r['split']==group]; res=s[group+'_'+task]={k:summary(rows,'r7',{},k) for k in ('user','all')}
            res['user_positive_supported']=sum(bool(r['fields']) and not r.get('suppressed',False) and r['source']=='user' and r['label']==1 for r in rows)
            print(group,task,round(res['all']['strict_f1'],3),res['all']['matched'],res['all']['tp'],res['all']['fp'],res['user_positive_supported'])
save(a.out/'bridge.json',report)
