import sys, json, csv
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

def replay_trace(key, methods=('base','group')):
    src = cache_file(SRC,'single',key); extra = cache_file(EXTRA,'single',key)
    a = read(src); q = read(extra)
    assert q['signature'].item() == signature(src)
    t,b,c,p,ptr,hidden = [a[n] for n in ['t','box','c','pose','ptr','hidden']]
    side = bool(a['side'].item())
    by = defaultdict(list)
    for r in csv.DictReader(open(CALIB/'labels_raw.csv', encoding='utf-8-sig')): by[r['clip_id']].append(r)
    labels = by[key]
    players = {m: Grouped(labels[0]['view'], m) for m in methods}
    started=False; trace={m:[] for m in methods}; events={m:[] for m in methods}
    for i, sec in enumerate(t):
        sl = slice(ptr[i], ptr[i+1]); box, col, pose = b[sl], c[sl], p[sl]
        init = None
        if not started:
            init = seed(box, pose, False, side)
            if init is None: continue
            started = True
        def valid(j): return pose_ok(pose[j])
        def extra_at(name): return query(q, name, i)
        for m, tr in players.items():
            evs = tr.observe(float(sec), box, col, pose, valid, extra_at, init)
            used_pose = None if getattr(tr,'last_pose',None) is None else tr.last_pose.copy()
            v = None
            if used_pose is not None:
                f = frame(used_pose)
                if f is not None: v = dict(lean=round(float(f[1]),2), thigh=round(float(f[0]),2), knee=round(float(f[3]),2), q=round(float(f[15]),3))
            trace[m].append(dict(i=i, t=round(float(sec),2), source=getattr(tr,'source',None), state=tr.state,
                                 box=None if tr.box is None else [round(float(x),1) for x in tr.box],
                                 poseq=None if used_pose is None else round(float(np.nanmean(used_pose[:,2])),3), feat=v))
            for e in evs:
                if 'results' in e:
                    events[m].append(e)
    return trace, events, labels

def near(trace, t0, half=0.6):
    return [x for x in trace if abs(x['t']-t0)<=half]

key = 'subject_026_squat_good_diagonal'
tr, ev, labels = replay_trace(key)
print('labels', [(r['rep_idx'], r['forward_lean'], r['descent_start_s'], r['bottom_start_s'], r['ascent_end_s']) for r in labels[:3]])
# summarize rescue frames
for m in ('base','group'):
    src_count = defaultdict(int)
    for x in tr[m]: src_count[x['source']]+=1
    print(m,'source counts',dict(src_count),'events',len(ev[m]))
# compare lean on rescued frames vs direct frames (group)
resc = [x for x in tr['group'] if x['source'] in ('weak','group') and x['feat']]
direct = [x for x in tr['group'] if x['source']=='direct' and x['feat']]
for name, xs in [('direct',direct),('rescued',resc)]:
    if xs:
        lv = np.array([x['feat']['lean'] for x in xs]); q = np.array([x['feat']['q'] for x in xs]); k=[x['feat']['knee'] for x in xs]
        print(f'{name:8} n={len(xs):3} lean med={np.median(lv):.1f} p90={np.percentile(lv,90):.1f}  knee med={np.median(k):.1f} q med={np.median(q):.2f}')
# print frame-level around a new_fp rep (rep3 bottom 8.0, rep4 bottom 10.67)
for t0 in [8.0, 10.67, 15.6, 18.13, 20.27, 25.07]:
    print(f'\n--- around t={t0} ---')
    bmap = {x['t']: x for x in tr['base']}; gmap = {x['t']: x for x in tr['group']}
    for t in sorted(set(bmap)|set(gmap)):
        if abs(t-t0)<=0.65:
            b=bmap.get(t,{}); g=gmap.get(t,{})
            def f(x):
                if not x: return '--'
                v=x.get('feat')
                return f"{x['source'] or '-':6} lean={v['lean'] if v else 'NA':>5} k={v['knee'] if v else 'NA':>5} q={v['q'] if v else 'NA'}"
            print(f"t={t:5.2f} | base[{f(b):40}] | group[{f(g):40}]")
