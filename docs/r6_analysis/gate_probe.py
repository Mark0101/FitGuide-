import sys, json, csv
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
LAB = Path(r'C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab')
sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB/'lock')); sys.path.insert(0, str(LAB/'focus'))
from evaluate import read, query
from session import np, center, pose_ok
from recover_cache import seed, signature, cache_file
from group import Grouped
from detector import BODY

CALIB = Path(r'C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib')
SRC = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r5_pose')
EXTRA = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r6_group')

def geom(p):
    s=(p[5,:2]+p[6,:2])/2; h=(p[11,:2]+p[12,:2])/2
    k=(p[13,:2]+p[14,:2])/2; a=(p[15,:2]+p[16,:2])/2
    tors=max(float(np.linalg.norm(s-h)),1.)
    lean=float(np.degrees(np.arctan2(abs(s[0]-h[0]), max(1e-6,h[1]-s[1])))) if h[1]>s[1] else 180.
    thigh=max(float(np.linalg.norm(k-h)),1.); shin=max(float(np.linalg.norm(a-k)),1.)
    shw=max(float(np.linalg.norm(p[5,:2]-p[6,:2])),1.); hpw=max(float(np.linalg.norm(p[11,:2]-p[12,:2])),1.)
    return dict(lean=lean, tors=tors, shw_ratio=shw/tors, hpw_ratio=hpw/tors, leg_ratio=thigh/shin)

class LoggedGrouped(Grouped):
    def __init__(self, view, method):
        super().__init__(view, method)
        self.logs=[]
        self._t=None
    def observe(self, t, *a, **kw):
        self._t=float(t)
        return super().observe(t, *a, **kw)
    def safe(self, candidate):
        box,color,p,score=candidate
        tr=self.selector
        ok=super().safe(candidate)
        rec=dict(t=self._t, ok=bool(ok), score=float(score), sim=float(tr.similarity(color)) if np.isfinite(color).all() else None,
                 poseq=float(np.median(p[BODY,2])), hipmin=float(min(p[11,2],p[12,2])))
        rec.update(geom(p))
        if getattr(self,'last_pose',None) is not None:
            g0=geom(self.last_pose)
            rec['d_lean']=rec['lean']-g0['lean']; rec['d_shw']=rec['shw_ratio']-g0['shw_ratio']
            rec['d_hpw']=rec['hpw_ratio']-g0['hpw_ratio']; rec['d_leg']=rec['leg_ratio']-g0['leg_ratio']
            rec['d_tors_rel']=rec['tors']/g0['tors']-1.0
        self.logs.append(rec)
        return ok

by=defaultdict(list)
for r in csv.DictReader(open(CALIB/'labels_raw.csv', encoding='utf-8-sig')): by[r['clip_id']].append(r)

def run_clip(key):
    src=cache_file(SRC,'single',key); extra=cache_file(EXTRA,'single',key)
    a=read(src); q=read(extra)
    t,b,c,p,ptr,hidden=[a[n] for n in ['t','box','c','pose','ptr','hidden']]
    side=bool(a['side'].item()); labels=by[key]
    tr=LoggedGrouped(labels[0]['view'],'group')
    started=False
    for i,sec in enumerate(t):
        sl=slice(ptr[i],ptr[i+1]); box,col,pose=b[sl],c[sl],p[sl]
        init=None
        if not started:
            init=seed(box,pose,False,side)
            if init is None: continue
            started=True
        def valid(j): return pose_ok(pose[j])
        def extra_at(name): return query(q,name,i)
        tr.observe(float(sec), box, col, pose, valid, extra_at, init)
    return tr.logs

logs_by_clip={}
# run single val & test clips
keys_val=json.loads((CALIB/'public_labels'/'splits'/'val_keys.json').read_text())
keys_test=json.loads((CALIB/'public_labels'/'splits'/'test_keys.json').read_text())
allkeys=[k for k in keys_val+keys_test if k.endswith('_side') or k.endswith('_diagonal')]
for key in allkeys:
    try:
        logs_by_clip[key]=run_clip(key)
    except Exception as e:
        print('ERR',key,repr(e)[:120])
print('clips with logs', len(logs_by_clip))
# summarize per clip: accepted rescues count, metrics
rows=[]
for key,logs in logs_by_clip.items():
    ok=[x for x in logs if x['ok']]
    if not ok: continue
    rows.append(dict(clip=key, n_ok=len(ok), n_prop=len(logs),
                     sim=np.median([x['sim'] for x in ok]),
                     poseq=np.median([x['poseq'] for x in ok]),
                     d_lean=np.median([x.get('d_lean',np.nan) for x in ok]),
                     d_shw=np.median([x.get('d_shw',np.nan) for x in ok]),
                     d_hpw=np.median([x.get('d_hpw',np.nan) for x in ok]),
                     d_leg=np.median([x.get('d_leg',np.nan) for x in ok]),
                     d_tors=np.median([x.get('d_tors_rel',np.nan) for x in ok]),
                     score=np.median([x['score'] for x in ok])))
rows.sort(key=lambda r:-r['n_ok'])
print(f"{'clip':38} {'set':4} {'nok':>3} {'sim':>5} {'poseq':>5} {'dLean':>6} {'dShw':>6} {'dHpw':>6} {'dLeg':>6} {'dTors':>6} {'score':>5}")
for r in rows:
    print(f"{r['clip']:38} {'val' if r['clip'] in keys_val else 'test':4} {r['n_ok']:3d} {r['sim']:5.2f} {r['poseq']:5.2f} {r['d_lean']:6.1f} {r['d_shw']:6.3f} {r['d_hpw']:6.3f} {r['d_leg']:6.3f} {r['d_tors']:6.3f} {r['score']:5.2f}")
with open('gate_probe_clip_summary.csv','w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
Path('gate_probe_logs.json').write_text(json.dumps(logs_by_clip, ensure_ascii=False), encoding='utf-8')
