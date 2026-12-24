"""Replay frozen R5 history lock from cached candidates, output only anonymous aggregates."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, json, csv, sys, hashlib

HERE = Path(__file__).resolve().parent
LOCK = HERE.parent / 'lock'
sys.path.insert(0, str(LOCK))
from evidence import cache_file, cases
from squat_mix import Trial, TASKS, match, summary, pose_ok, center, np
from verified import VerifiedStation

SHIFTS_MS = (-267,-133,0,133,267)


def replay(path, labels, mix):
    with np.load(path, allow_pickle=False) as z:
        t, ptr, hidden, b, c, p = (z[k] for k in ('t', 'ptr', 'hidden', 'box', 'c', 'pose'))
        side = bool(z['side'].item())
        duration = float(z['duration'])
    tr = Trial('station', labels[0]['view'])
    labels = [r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s']) <= duration + .006]
    sel = tr.tr = VerifiedStation()
    started = False
    status = []
    for i, sec in enumerate(t):
        inds = slice(ptr[i],ptr[i+1])
        boxes, colors, poses = b[inds], c[inds], p[inds]
        def valid(k):
            return pose_ok(poses[k])
        target = [k for k in range(len(boxes)) if not mix or (center(boxes[k])[0] >= 360) == side]
        seed = None
        if not started:
            possible = [k for k in target if valid(k)]
            if possible:
                started = True
                seed = max(possible, key=lambda k: boxes[k,3] - boxes[k,1])
        if started and mix:
            tr.step(float(sec),boxes,colors,valid,poses,seed,side,bool(hidden[i]))
        elif started:
            if seed is not None:
                j = seed
                sel.start(sec, boxes, colors, j, poses[j])
            else:
                j = sel.step(sec,boxes,colors,valid,poses)
            tr.add(tr.fb.update(float(sec),poses[j] if j >= 0 else None,sel.generation,
                                sel.state not in ('missing','locked')))
        # A reason code describes one observation, not a causal claim about the entire repetition.
        if hidden[i]:
            state = 'masked'
        elif sel.state == 'locked':
            state = 'wrong_side' if tr.last_wrong else 'ok'
        elif not target:
            state = 'no_box'
        elif not any(valid(k) for k in target):
            state = 'pose_fail'
        else:
            state = {'missing':'zone_reject','low_pose':'pose_fail',
                     'uncertain':'appearance_or_feet','ambiguous':'ambiguous',
                     'expired':'expired','confirming':'confirming'}[sel.state]
            if state=='zone_reject':
                dx = abs(center(boxes)[:,0]-sel.position[0])/sel.height
                dy = abs(boxes[:,3]-sel.initial_bottom)/sel.height
                candidates = [k for k in target if valid(k)]
                chosen = min(candidates,key=lambda k:max(dx[k]/.30,dy[k]/.23))
                x, y = dx[chosen]>=.30, dy[chosen]>=.23
                assert x or y
                state += '_xy' if x and y else '_x' if x else '_y'
        status.append(state)
    result = tr.finish(labels)[1]
    eligible = [r for r in labels if r['descent_start_s'] and r['unclear']=='0'
                and all(r[k] in ('0','1') for k in TASKS)]
    flags = {}
    for task in TASKS:
        # Recover the assignment mask with the same one-to-one matching as the original.
        flags[task] = match([dict(e,results={task:dict(e['results'][task],hit=True)})
                             for e in tr.events[task]],labels,task)['pred']
        assert sum(flags[task]) == result[task]['matched']
        assert len(flags[task]) == len(eligible)
    rows = []
    for j, r in enumerate(eligible):
        a,bottom,end,z = [float(r[k]) for k in ('descent_start_s','bottom_start_s',
                                                 'bottom_end_s','ascent_end_s')]
        assert a <= bottom <= end <= z
        mid = .5*(bottom+end)
        # Original labels are rounded to 0.01s; ties are assigned to the bottom interval.
        bins = dict(down=(t>=a-.006)&(t<bottom-.006),
                    bottom=(t>=bottom-.006)&(t<=end+.006),
                    up=(t>end+.006)&(t<=z+.006),
                    near=abs(t-mid)<=.20)
        reason = {k:Counter(status[q] for q in np.flatnonzero(v)) for k,v in bins.items()}
        for offset in SHIFTS_MS:
            active = abs(t-(mid+offset/1000.))<=.20
            reason[offset] = Counter(status[q] for q in np.flatnonzero(active))
        assert sum(reason['near'].values()) > 0
        cls = {k:('negative' if r[k]=='0' else 'hit' if result[k]['pred'][j] else
                  'no_flag' if flags[k][j] else 'no_event') for k in TASKS}
        rows.append((r['subject_id'],r['view'],r['phase_source'],reason,cls))
    return result, rows


def phases(rows):
    out = {}
    for name in ('down','bottom','up','near'):
        counts = sum((r[3][name] for r in rows),Counter())
        total = sum(counts.values())
        out[name] = dict(samples=total,counts=dict(sorted(counts.items())),
                         lock_rate=round(counts['ok']/total,5) if total else None)
    return out


def concentration(rows):
    ids = Counter(r[0] for r in rows)
    hits = sorted(ids.values(),reverse=True)
    return dict(reps=len(rows),subjects=len(ids),largest_subject=sum(hits[:1]),largest_two=sum(hits[:2]),
                views=dict(sorted(Counter(r[1] for r in rows).items())))


def task_report(rows, task):
    rows = [r for r in rows if r[4][task]!='negative']
    missed = [r for r in rows if r[4][task]!='hit']
    silent = [r for r in missed if r[4][task]=='no_event']
    unavailable = [r for r in silent if not r[3]['near']['ok']]
    # Mutually exclusive rep-level partition: first report artificial masking, then candidate availability.
    causes = Counter()
    for r in unavailable:
        c = r[3]['near']
        if c['masked']:
            reason = 'touches_mask'
        elif set(c)=={'no_box'}:
            reason = 'no_box_throughout'
        elif set(c)<={'pose_fail','no_box'}:
            reason = 'all_candidates_fail_pose'
        else:
            reason = 'some_valid_candidate_rejected'
        causes[reason] += 1
    groups = dict(positives=rows,misses=missed,no_event=silent,no_event_no_lock_near=unavailable)
    shifted = {}
    for offset in SHIFTS_MS:
        windows = [r[3][offset] for r in silent]
        shifted[str(offset)] = dict(no_samples=sum(not w for w in windows),
                                    no_lock=sum(bool(w) and not w['ok'] for w in windows),
                                    no_box_throughout=sum(set(w)=={'no_box'} for w in windows))
    assert shifted['0']['no_lock']==len(unavailable)
    views = {}
    for view in ('side','diagonal'):
        subset = [r for r in rows if r[1]==view]
        views[view] = dict(positives=len(subset),subjects=len(set(r[0] for r in subset)),
                           **Counter(r[4][task] for r in subset))
    return dict(by_view=views,shifted_no_event=shifted,concentration={k:concentration(v) for k,v in groups.items()},
                lost_cases=dict(sorted(causes.items())),phase_counts={k:phases(v) for k,v in groups.items()})


def run(a):
    data = defaultdict(list)
    with (a.calib/'labels_raw.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            data[row['clip_id']].append(row)
    expected = json.loads((LOCK/'guard_scores.json').read_text(encoding='utf8'))
    prior = json.loads((LOCK/'error_budget.json').read_text(encoding='utf8'))
    report = {}
    for kind in ('mix','single'):
        report[kind] = {}
        for split in ('val','test'):
            parts = [replay(cache_file(a.cache,kind,k),data[k],kind=='mix')
                     for k,_,_ in cases(a.calib,split,kind)]
            rows = [r for _,cases_ in parts for r in cases_]
            block = dict(clips=len(parts),all_reps=concentration(rows),all_phases=phases(rows),
                         phase_sources=dict(Counter(r[2] for r in rows)))
            for task in TASKS:
                metric = summary([result[task] for result,_ in parts])
                ref = expected[kind][split]['verified'][task]
                for field in ('n','matched','positives','tp','fp','extra','fn'):
                    assert metric[field]==ref[field],(task,field)
                item = block[task] = task_report(rows,task)
                c = item['concentration']
                assert c['misses']['reps']==metric['fn']
                assert sum(item['lost_cases'].values())==c['no_event_no_lock_near']['reps']
                if kind=='mix':
                    original = prior[split][task]['breakdown']
                    assert c['no_event_no_lock_near']['reps']==original.get('no_event_no_lock_near_bottom',0)
                    assert c['no_event']['reps']==original['no_event']
                print(kind,split,task,c['positives'],c['misses'],item['lost_cases'],flush=True)
            report[kind][split] = block
    files = [Path(__file__), LOCK/'station.py',LOCK/'verified.py',LOCK/'guard_scores.json',LOCK/'error_budget.json']
    report['sha256'] = {p.relative_to(HERE.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf8')


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    for k in ('calib','cache','output'):
        ap.add_argument(k,type=Path)
    run(ap.parse_args())
