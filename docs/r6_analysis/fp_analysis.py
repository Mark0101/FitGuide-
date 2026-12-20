"""Event-level pairing of base vs group forward_lean on single-person validation."""
import sys, json, csv
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
LAB = Path(r'C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab')
sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB/'lock')); sys.path.insert(0, str(LAB/'focus'))
from evaluate import read, query
from session import StationSession, np, center, pose_ok
from recover_cache import seed, signature, cases, cache_file
from group import Grouped

CALIB = Path(r'C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib')
SRC = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r5_pose')
EXTRA = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r6_group')
TASKS = ('shallow_depth', 'forward_lean')

def replay_record(src, extra, labels, mix, methods=('base','group')):
    a = read(src); q = read(extra)
    assert q['signature'].item() == signature(src)
    t,b,c,p,ptr,hidden = [a[n] for n in ['t','box','c','pose','ptr','hidden']]
    side = bool(a['side'].item())
    players = {m: Grouped(labels[0]['view'], m) for m in methods}
    used_labels = [r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s']) <= float(a['duration'])+.006]
    started = False
    ev_out = {m: {k: [] for k in TASKS} for m in methods}
    ev_meta = {m: {k: [] for k in TASKS} for m in methods}
    for i, sec in enumerate(t):
        sl = slice(ptr[i], ptr[i+1])
        box, col, pose = b[sl], c[sl], p[sl]
        init = None
        if not started:
            init = seed(box, pose, mix, side)
            if init is None: continue
            started = True
        def valid(j): return pose_ok(pose[j])
        def extra_at(name): return query(q, name, i)
        for m, tr in players.items():
            events = tr.observe(float(sec), box, col, pose, valid, extra_at, init)
            for e in events:
                for k, v in e.get('results', {}).items():
                    ev_out[m][k].append(e)
                    ev_meta[m][k].append(dict(frame=i, t=float(sec), source=getattr(tr,'source',None),
                                              box=None if tr.box is None else [round(float(x),1) for x in tr.box]))
    return ev_out, ev_meta, used_labels, side, a

def match_detail(events, labels, task):
    """Mirror validate.match, returning per-valid-rep linkage + event indices."""
    pairs = []
    for j, r in enumerate(labels):
        if not r['descent_start_s']: continue
        mid = .5*(float(r['bottom_start_s'])+float(r['bottom_end_s']))
        for i, e in enumerate(events):
            if float(r['descent_start_s'])-.006 <= e['bottom_s'] <= float(r['ascent_end_s'])+.006:
                pairs.append((abs(e['bottom_s']-mid), i, j))
    linked = {}; used = set()
    for _, i, j in sorted(pairs):
        if i not in used and j not in linked:
            used.add(i); linked[j] = i
    valid = [j for j, r in enumerate(labels) if r['descent_start_s'] and r['unclear']=='0'
             and all(r[k] in ('0','1') for k in TASKS)]
    out = []
    for j in valid:
        r = labels[j]; ei = linked.get(j); e = events[ei] if ei is not None else None
        out.append(dict(j=j, rep_idx=r.get('rep_idx'), y=int(r[task]),
                        mid=.5*(float(r['bottom_start_s'])+float(r['bottom_end_s'])),
                        win=[float(r['descent_start_s']), float(r['ascent_end_s'])],
                        event_i=ei, event=e,
                        hit=(None if e is None else int(e['results'][task]['hit'])),
                        low=(None if e is None else int(e['results'][task]['confidence']=='低'))))
    extras = [i for i,e in enumerate(events) if i not in used and e['results'][task]['hit']]
    return out, sorted(used), extras

by = defaultdict(list)
for r in csv.DictReader(open(CALIB/'labels_raw.csv', encoding='utf-8-sig')):
    by[r['clip_id']].append(r)

clips = [c[0] for c in cases(CALIB, 'val', 'single')]
allrows = []
for key in clips:
    labels = by[key]
    ev, meta, used, side, a = replay_record(cache_file(SRC,'single',key), cache_file(EXTRA,'single',key), labels, False)
    for method in ('base','group'):
        for task in ('forward_lean',):
            det, used_i, extras_i = match_detail(ev[method][task], used, task)
            for d in det:
                e = d['event']
                row = dict(clip=key, method=method, task=task, j=d['j'], rep_idx=d['rep_idx'], y=d['y'],
                           win=d['win'], mid=d['mid'], hit=d['hit'], low=d['low'])
                if e is not None:
                    r = e['results'][task]
                    row.update(bottom_s=e['bottom_s'], emitted_s=e['emitted_s'], score=r['score'],
                               threshold=r['threshold'], conf=r['confidence'], quality=e.get('quality'),
                               interrupted=e.get('interrupted'), supplemented=e.get('supplemented', False),
                               after_gap=e.get('after_gap', False), source=e.get('source'),
                               shadow_only=e.get('shadow_only'), accept_squat=e.get('accept_squat'),
                               squat_support=e.get('squat_support'))
                allrows.append(row)

# Summary counts from rows (should match group.json)
for m in ('base','group'):
    rs = [r for r in allrows if r['method']==m]
    tp = sum(1 for r in rs if r['y']==1 and r['hit']==1)
    fn = sum(1 for r in rs if r['y']==1 and r['hit']!=1)
    fp = sum(1 for r in rs if r['y']==0 and r['hit']==1)
    tn = sum(1 for r in rs if r['y']==0 and r['hit']!=1)
    print(m, 'valid', len(rs), 'pos', sum(r['y'] for r in rs), 'tp',tp,'fn',fn,'fp',fp,'tn',tn)

# Pair by (clip, rep_idx)
def key_of(r): return (r['clip'], r['rep_idx'])
base = {key_of(r): r for r in allrows if r['method']=='base'}
group = {key_of(r): r for r in allrows if r['method']=='group'}
assert set(base)==set(group)

cat = Counter()
fp_rows = []
for k in sorted(base):
    b, g = base[k], group[k]
    y = b['y']; bh = 1 if b['hit']==1 else 0; gh = 1 if g['hit']==1 else 0
    if y==1:
        c = {(0,0):'pos_miss_both',(1,1):'tp_both',(0,1):'gained_tp',(1,0):'lost_tp'}[(bh,gh)]
    else:
        c = {(0,0):'tn_both',(1,1):'fp_persist',(0,1):'new_fp',(1,0):'resolved_fp'}[(bh,gh)]
    cat[c]+=1
    if c in ('new_fp','resolved_fp','fp_persist','lost_tp','gained_tp'):
        rec = dict(clip=k[0], rep_idx=k[1], y=y, cat=c,
                   base={kk:b.get(kk) for kk in ('hit','score','conf','source','supplemented','interrupted','bottom_s','emitted_s','quality')},
                   group={kk:g.get(kk) for kk in ('hit','score','conf','source','supplemented','interrupted','bottom_s','emitted_s','quality')})
        fp_rows.append(rec)

print('categories:', dict(cat))
def f(x, n=3):
    return 'None' if x is None else (f'{x:.{n}f}' if isinstance(x,(int,float)) else str(x))
print('\n--- new_fp detail ---')
for r in fp_rows:
    if r['cat']=='new_fp':
        b=r['base']; g=r['group']
        print(f"{r['clip']} rep{r['rep_idx']} | base score={f(b['score'])} src={b['source']} bottom={f(b['bottom_s'],2)} | group score={f(g['score'])} conf={g['conf']} src={g['source']} suppl={g['supplemented']} int={g['interrupted']} q={f(g['quality'])} bottom={f(g['bottom_s'],2)}")
print('\n--- resolved_fp ---')
for r in fp_rows:
    if r['cat']=='resolved_fp':
        b=r['base']; g=r['group']
        print(f"{r['clip']} rep{r['rep_idx']} | base score={f(b['score'])} src={b['source']} | group score={f(g['score'])} src={g['source']} suppl={g['supplemented']}")
print('\n--- fp_persist ---')
for r in fp_rows:
    if r['cat']=='fp_persist':
        b=r['base']; g=r['group']
        print(f"{r['clip']} rep{r['rep_idx']} | base score={f(b['score'])} | group score={f(g['score'])} conf={g['conf']} src={g['source']} suppl={g['supplemented']}")
print('\n--- gained/lost TP ---')
for r in fp_rows:
    if r['cat'] in ('gained_tp','lost_tp'):
        b=r['base']; g=r['group']
        print(f"{r['clip']} rep{r['rep_idx']} {r['cat']} | base score={f(b['score'])} | group score={f(g['score'])} src={g['source']} suppl={g['supplemented']}")

out = Path(r'C:/Users/L/WorkBuddy/2026-12-20-16-00-00/analysis/fp_single_val_rows.json')
out.write_text(json.dumps(dict(rows=allrows, cats=dict(cat), changes=fp_rows), ensure_ascii=False, indent=1), encoding='utf-8')
print('\nsaved', out)
