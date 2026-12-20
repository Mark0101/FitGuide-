import sys, csv
from pathlib import Path
from collections import defaultdict
import numpy as np
LAB = Path(r'C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab')
sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB/'lock')); sys.path.insert(0, str(LAB/'focus'))
from evaluate import read, query
from session import np, center, pose_ok
from recover_cache import seed, signature, cache_file
from group import Grouped
from squat_live import frame

CALIB = Path(r'C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib')
SRC = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r5_pose')
EXTRA = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r6_group')

def trace_clip(key, method='group'):
    src = cache_file(SRC,'single',key); extra = cache_file(EXTRA,'single',key)
    a = read(src); q = read(extra)
    t,b,c,p,ptr,hidden = [a[n] for n in ['t','box','c','pose','ptr','hidden']]
    side = bool(a['side'].item())
    by = defaultdict(list)
    for r in csv.DictReader(open(CALIB/'labels_raw.csv', encoding='utf-8-sig')): by[r['clip_id']].append(r)
    labels = by[key]
    tr = Grouped(labels[0]['view'], method)
    started=False; rows=[]
    for i, sec in enumerate(t):
        sl=slice(ptr[i],ptr[i+1]); box,col,pose=b[sl],c[sl],p[sl]
        init=None
        if not started:
            init=seed(box,pose,False,side)
            if init is None: continue
            started=True
        def valid(j): return pose_ok(pose[j])
        def extra_at(name): return query(q,name,i)
        tr.observe(float(sec), box, col, pose, valid, extra_at, init)
        used=None if getattr(tr,'last_pose',None) is None else tr.last_pose.copy()
        rec=dict(t=float(sec), source=tr.source, used=used is not None)
        if used is not None:
            f=frame(used)
            if f is not None:
                rec.update(lean=float(f[1]), knee=float(f[3]), thigh=float(f[0]), q=float(f[15]))
                # bone-proxy ratios: shoulder width, hip width, torso length (from describe)
                P=np.asarray(used,dtype=float)[[5,6,11,12,13,14,15,16]].reshape(4,2,3)[:,:,:2]
                sh=P[0,0]-P[0,1]; hp=P[1,0]-P[1,1]
                tors=float(np.linalg.norm((P[0].mean(0)-P[1].mean(0))))
                rec.update(shw=float(np.linalg.norm(sh)/max(tors,1)), hpw=float(np.linalg.norm(hp)/max(tors,1)))
        rows.append(rec)
    return rows

def interp_eval(rows, clip):
    direct=[r for r in rows if r.get('source')=='direct' and 'lean' in r]
    rescue=[r for r in rows if r.get('source') in ('weak','group') and 'lean' in r]
    if not direct or not rescue: return None
    dt=np.array([r['t'] for r in direct])
    errs=[]
    for r in rescue:
        t0=r['t']
        before=[x for x in direct if x['t']<t0]; after=[x for x in direct if x['t']>t0]
        if before and after and (t0-before[-1]['t'])<=0.6 and (after[0]['t']-t0)<=0.6:
            b,a=before[-1],after[0]; w=(t0-b['t'])/(a['t']-b['t'])
            for k in ('lean','knee','shw','hpw'):
                pred=b[k]*(1-w)+a[k]*w
                errs.append((k, r[k]-pred))
    out={}
    for k in ('lean','knee','shw','hpw'):
        e=np.array([v for kk,v in errs if kk==k])
        out[k]=dict(n=len(e), med=float(np.median(e)) if len(e) else None, mad=float(np.median(np.abs(e))) if len(e) else None, p95=float(np.percentile(np.abs(e),95)) if len(e) else None)
    return out, len(direct), len(rescue)

for clip in ['subject_026_squat_good_diagonal','subject_026_squat_bad_diagonal']:
    rows=trace_clip(clip)
    res=interp_eval(rows, clip)
    print('===', clip, 'rescue frames', res[2], 'direct', res[1])
    for k,v in res[0].items(): print('  ',k, {kk: (round(vv,3) if isinstance(vv,float) else vv) for kk,vv in v.items()})
    # natural frame-to-frame difference among consecutive direct frames
    direct=[r for r in rows if r.get('source')=='direct' and 'lean' in r]
    dl=[]; dk=[]
    for a,b in zip(direct,direct[1:]):
        if b['t']-a['t']<=0.30:
            dl.append(abs(b['lean']-a['lean'])); dk.append(abs(b['knee']-a['knee']))
    print('  direct consecutive |Δlean| med',round(float(np.median(dl)),2),'p95',round(float(np.percentile(dl,95)),2),'| |Δknee| med',round(float(np.median(dk)),2))
