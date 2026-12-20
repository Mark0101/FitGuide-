"""Event-level pairing of base vs group forward_lean across single/mix and val/test."""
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

def replay_detail(src, extra, labels, mix, methods=('base','group')):
    a = read(src); q = read(extra)
    assert q['signature'].item() == signature(src)
    t,b,c,p,ptr,hidden = [a[n] for n in ['t','box','c','pose','ptr','hidden']]
    side = bool(a['side'].item())
    players = {m: Grouped(labels[0]['view'], m) for m in methods}
    used_labels = [r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s']) <= float(a['duration'])+.006]
    started=False
    normal = {m: {k: [] for k in TASKS} for m in methods}
    wrong = {m: Counter() for m in methods}
    for i, sec in enumerate(t):
        sl = slice(ptr[i], ptr[i+1]); box, col, pose = b[sl], c[sl], p[sl]
        init = None
        if not started:
            init = seed(box, pose, mix, side)
            if init is None: continue
            started = True
        def valid(j): return pose_ok(pose[j])
        def extra_at(name): return query(q, name, i)
        for m, tr in players.items():
            events = tr.observe(float(sec), box, col, pose, valid, extra_at, init)
            bad = bool(mix and tr.box is not None and (hidden[i] or (center(tr.box)[0]>=360)!=side))
            for e in events:
                for k, v in e.get('results', {}).items():
                    if bad: wrong[m][k] += int(v['hit'])
                    else: normal[m][k].append(e)
    return normal, wrong, used_labels

def match_detail(events, labels, task):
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
    return out, extras

by = defaultdict(list)
for r in csv.DictReader(open(CALIB/'labels_raw.csv', encoding='utf-8-sig')): by[r['clip_id']].append(r)

ALL = {}
for kind in ('single','mix'):
    for split in ('val','test'):
        rows=[]; extras_tot={'base':0,'group':0}; wrong_tot={'base':0,'group':0}
        for key, other, side_flag in cases(CALIB, split, kind):
            labels = by[key]
            normal, wrong, used = replay_detail(cache_file(SRC,kind,key), cache_file(EXTRA,kind,key), labels, kind=='mix')
            for m in ('base','group'):
                wrong_tot[m]+=wrong[m]['forward_lean']
                det, extras = match_detail(normal[m]['forward_lean'], used, 'forward_lean')
                extras_tot[m]+=len(extras)
                for d in det:
                    e=d['event']; row=dict(clip=key, method=m, rep_idx=d['rep_idx'], y=d['y'], hit=d['hit'])
                    if e is not None:
                        r=e['results']['forward_lean']
                        row.update(bottom_s=e['bottom_s'], emitted_s=e['emitted_s'], score=r['score'], conf=r['confidence'],
                                   source=e.get('source'), supplemented=e.get('supplemented',False), interrupted=e.get('interrupted'))
                    rows.append(row)
        # pair
        base={ (r['clip'],r['rep_idx']):r for r in rows if r['method']=='base' }
        group={ (r['clip'],r['rep_idx']):r for r in rows if r['method']=='group' }
        cat=Counter(); fp_list=[]; tp_gain=[]; tp_loss=[]
        for k in sorted(base):
            b,g=base[k],group[k]; y=b['y']; bh=1 if b['hit']==1 else 0; gh=1 if g['hit']==1 else 0
            if y==1: c={(0,0):'pos_miss_both',(1,1):'tp_both',(0,1):'gained_tp',(1,0):'lost_tp'}[(bh,gh)]
            else: c={(0,0):'tn_both',(1,1):'fp_persist',(0,1):'new_fp',(1,0):'resolved_fp'}[(bh,gh)]
            cat[c]+=1
            if c in ('new_fp','fp_persist','resolved_fp'): fp_list.append((k[0],k[1],c,b.get('score'),g.get('score'),g.get('conf'),g.get('source'),g.get('supplemented')))
            if c=='gained_tp': tp_gain.append((k[0],k[1],b.get('score'),g.get('score'),g.get('conf'),g.get('source'),g.get('supplemented')))
            if c=='lost_tp': tp_loss.append((k[0],k[1]))
        # breakdown of group TP/FP by low & supplemented
        gt=[r for r in rows if r['method']=='group']
        tp_low=sum(1 for r in gt if r['y']==1 and r['hit']==1 and r.get('low') is None)
        # compute hit events counts by conf etc
        def hitrows(rs): return [r for r in rs if r['y']==0 and r['hit']==1]
        def trows(rs): return [r for r in rs if r['y']==1 and r['hit']==1]
        g_fp=hitrows(gt); g_tp=trows(gt)
        print('='*20, kind, split, 'extras', extras_tot, 'wrong', wrong_tot)
        print('  cats:', dict(cat))
        print('  group TP',len(g_tp),'low_conf',sum(1 for r in g_tp if r.get('conf')=='低'),'suppl',sum(1 for r in g_tp if r.get('supplemented')))
        print('  group FP',len(g_fp),'low_conf',sum(1 for r in g_fp if r.get('conf')=='低'),'suppl',sum(1 for r in g_fp if r.get('supplemented')))
        from collections import Counter as C2
        print('  FP clips:', dict(C2(x[0] for x in fp_list)))
        print('  new_fp:', [(x[0],x[1],round(x[3],2) if x[3] else None, round(x[4],2) if x[4] else None, x[5],x[6]) for x in fp_list if x[2]=='new_fp'])
        print('  gained_tp:', [(x[0],x[1], round(x[2],2) if x[2] else None, round(x[3],2) if x[3] else None, x[4],x[5]) for x in tp_gain])
        print('  lost_tp:', tp_loss)
        ALL[f'{kind}_{split}']=dict(cats=dict(cat), extras=extras_tot, wrong=wrong_tot,
                                    group_tp_low=sum(1 for r in g_tp if r.get('conf')=='低'),
                                    group_tp_suppl=sum(1 for r in g_tp if r.get('supplemented')),
                                    group_fp_low=sum(1 for r in g_fp if r.get('conf')=='低'),
                                    group_fp_suppl=sum(1 for r in g_fp if r.get('supplemented')),
                                    fp=[list(x) for x in fp_list], tp_gain=[list(x) for x in tp_gain])
Path('fp_all_summary.json').write_text(json.dumps(ALL, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
