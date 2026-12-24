"""Extract label-independent features from the actual R7 event stream and audit the split."""
from pathlib import Path
import sys,os,json,csv,hashlib,argparse,collections
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from motion import Window,TASKS,np

PROFILES=('safe12','carry12')
BAD='subject_007_squat_good_diagonal'
VAL={18,22,23,26};TEST={4,9,10,21,24}
def split(k):
    who=int(k[8:11]);return 'test' if who in TEST else 'val' if who in VAL else 'train'
def audited(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        labels=collections.defaultdict(list)
        for r in csv.DictReader(f):
            if r['view'] in ('side','diagonal'):
                k=r['clip_id'];assert r['subject_id']==k[:11] and ((split(k)=='test')==(r['split']=='heldout'))
                labels[k].append(r)
    assert len(labels)==87 and not VAL&TEST
    return labels

def valid(r):return bool(r['descent_start_s']) and r['unclear']=='0' and all(r[k] in ('0','1') for k in TASKS)

def align(events,rows):
    pairs=[]
    for j,r in enumerate(rows):
        if not r['descent_start_s']:continue
        mid=(float(r['bottom_start_s'])+float(r['bottom_end_s']))*.5
        for i,e in enumerate(events):
            if float(r['descent_start_s'])-.006<=e['bottom_s']<=float(r['ascent_end_s'])+.006:pairs.append((abs(e['bottom_s']-mid),i,j))
    matched={};used=set()
    for _,i,j in sorted(pairs):
        if j not in matched and i not in used:matched[j]=i;used.add(i)
    return matched,used

def features(z):
    ev=json.loads(str(z['events']));times=collections.defaultdict(list); win=Window()
    for e in ev:
        if e.get('results'):times[round(e['emitted_s'],6)].append(e)
    strong=z['strong'] if 'strong' in z else z['ok']
    for t,ok,s,token,p,state in zip(z['t'],z['ok'],strong,z['ids'],z['pose'],z['state'],strict=True):
        win.push(t,p if ok else None,token,s,state);cache={}
        for e in times.pop(round(t,6),[]):
            b=e['bottom_s']
            if b not in cache:cache[b]=win.at(b,t)
            e['fields'],e['support']=cache[b]
    assert not times
    return ev

def item(k,task,r,e):
    base=dict(clip=k,subject=k[:11],view=k.split('_')[-1],split=split(k),task=task,quarantine=(k==BAD),
        rep=int(r['rep_idx']) if r else -1,source=r['tag_source'] if r else 'extra',label=int(r[task]) if r else None,
        start=float(r['descent_start_s']) if r else None,end=float(r['ascent_end_s']) if r else None)
    if e is None:return dict(base,reason='no_event',old=False,fields={})
    prev=e['results'][task];fields=e['fields'] or {}
    return dict(base,reason=e['support'],bottom=e['bottom_s'],emitted=e['emitted_s'],old=prev['hit'],old_score=prev['score'],
                suppressed=prev.get('suppressed',False),provisional=bool(e.get('provisional_history')),
                fields={key:fields[key][task] for key in fields})

def build(a,profile):
    labels=audited(a.data/'labels.csv');obs=[];logs={};seen=set()
    cache=a.data/profile;folder=a.data/(profile+'_features');folder.mkdir(exist_ok=True)
    code=Path(__file__).read_bytes()+(ROOT/'motion.py').read_bytes()+(ROOT/'focus63/focus.npz').read_bytes()
    for k,rows in sorted(labels.items()):
        src=cache/(k+'.npz')
        if not src.exists():
            if a.partial:continue
            raise ValueError('Missing video replay '+k)
        outfile=folder/(k+'.json');sig=hashlib.sha256(code+src.read_bytes()).hexdigest()
        with np.load(src,allow_pickle=False) as z:
            sh=str(z['sha']);assert sh not in seen, 'duplicate video content'
            seen.add(sh);delta=int(z['n'])-int(rows[0]['n_frames'])
            if delta!=0:
                if abs(delta)>1 or any(float(r['ascent_end_s'] or 0)>int(z['n'])/15+.006 for r in rows):raise ValueError('Timeline mismatch: '+k)
                print('One-frame metadata discrepancy, all intervals in range:',k,delta)
            if outfile.is_file() and (snapshot:=json.loads(outfile.read_bytes()))['sig']==sig:ev=snapshot['events']
            else:
                ev=features(z);outfile.write_text(json.dumps(dict(sig=sig,events=ev),allow_nan=False),encoding='utf8')
            logs[k]=dict(split=split(k),frame_delta=delta,sha256=sh,frames=int(z['n']),samples=len(z['ok']),locked=int(z['ok'].sum()),
                         events=sum(bool(e.get('results')) for e in ev),valid=sum(valid(r) for r in rows),quarantined=k==BAD,point=json.loads(str(z['click'])))
        for task in TASKS:
            events=[e for e in ev if task in e.get('results',{})]
            matched,used=align(events,rows)
            obs.extend(item(k,task,r,events[matched[j]] if j in matched else None) for j,r in enumerate(rows) if valid(r))
            obs.extend(item(k,task,None,e) for i,e in enumerate(events) if i not in used)
    (a.data/(profile+'_table.json')).write_text(json.dumps(obs,allow_nan=False),encoding='utf8')
    (a.data/(profile+'_inventory.json')).write_text(json.dumps(logs,allow_nan=False,indent=1),encoding='utf8')
    print(profile,len(logs),'clips',len(obs),'rows x tasks, train supported reps:',collections.Counter((r['task'],r['label']) for r in obs if r['split']=='train' and r['source']=='user' and r['fields'] and not r['quarantine']),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('data',type=Path);parser.add_argument('--partial',action='store_true');a=parser.parse_args()
    for profile in PROFILES:build(a,profile)
