# -*- coding: utf-8 -*-
"""Per-person external breakdown of R7 adaptive modes + event-level pairing against the v11 15 Hz log.

Reuses the cached public detections/poses (work/r7_public) built by R7 adaptive/cache_external.py and
the exact scoring code of R7 adaptive/benchmark.py & timing.py. Nothing in the R7 archive is modified.
"""
import argparse, json, sys, types, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HOME = Path(__file__).resolve().parent
LAB = HOME.parent / 'r7' / 'FitGuide-Squat-R7-Lab'
sys.path.insert(0, 'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs')
sys.path.insert(0, str(LAB / 'adaptive'))

import benchmark as B  # noqa: E402
from cache_external import ROOT, key  # noqa: E402
from timing import truth, pair, TASKS  # noqa: E402

MODES = ('7.5', '12', '15', 'carry_12', 'carry_15', 'file_12', 'file_15')


def task_events(events, task):
    if task == 'whole_squat':
        return [e for e in events if 'invalid_score' in e]
    return [e for e in events if task in (e.get('results') or {})]


def flag_of(e, task):
    if task == 'whole_squat':
        return bool(e.get('flag'))
    return bool(e['results'][task]['hit'])


def match_task(times, events, task, tol=0.001):
    """Same one-to-one match as timing.pair: event bottom inside [start-.001, end+.001]."""
    cands = task_events(events, task)
    pairs = sorted((abs(e['bottom_s'] - b), j, i) for i, (a, b, c) in enumerate(times)
                   for j, e in enumerate(cands) if a - tol <= e['bottom_s'] <= c + tol)
    used, linked = set(), {}
    for err, j, i in pairs:
        if j in used or i in linked:
            continue
        used.add(j)
        linked[i] = (err, cands[j])
    return cands, linked


def pair_modes(a, b, tol=0.15):
    """Greedy one-to-one pairing of two event lists by bottom_s distance."""
    cands = sorted((abs(x['bottom_s'] - y['bottom_s']), i, j) for i, x in enumerate(a) for j, y in enumerate(b)
                   if abs(x['bottom_s'] - y['bottom_s']) <= tol)
    ua, ub, out = set(), set(), []
    for d, i, j in cands:
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); out.append((i, j, d))
    return out, [i for i in range(len(a)) if i not in ua], [j for j in range(len(b)) if j not in ub]


def run(a):
    cv2 = B.cv2
    cv2.setNumThreads(1)
    a.dig = key(ROOT / 'models/rtmdet_nano_end2end.onnx') + key(ROOT / 'focus/detector.py') + key(ROOT / 'rtmpose.py')
    a.pose = key(ROOT / 'models/rtmpose_m_end2end.onnx')
    scores = {}
    with ThreadPoolExecutor(a.workers) as pool:
        for f in as_completed([pool.submit(B.one, a, i) for i in range(1, 21)]):
            idx, r, n = f.result()
            scores[idx] = r
            print('clip', idx, 'done', flush=True)
    return scores


def per_person(scores, root):
    rows = {}
    for idx in range(1, 21):
        name = 'side_person' + str(idx)
        times = truth(root, name)
        r = scores[idx]
        rec = {}
        for m in MODES:
            ev = r[m]['events']
            st = r[m]['states']
            tot = sum(st.values())
            rec[m] = {'events': {t: len(task_events(ev, t)) for t in TASKS},
                      'lock_rate': round(st.get('locked', 0) / max(1, tot), 4),
                      'samples': tot, 'seeds': r[m]['seeds'], 'provisional': r[m]['provisional'],
                      'init_failed': st.get('initialization_failed', 0),
                      'matched': {}, 'flags': {}, 'five_of_five': {}, 'extra': {}, 'within_200ms': {}}
            for t in TASKS:
                cands, linked = match_task(times, ev, t)
                rec[m]['matched'][t] = len(linked)
                rec[m]['five_of_five'][t] = len(linked) == 5
                rec[m]['flags'][t] = sum(flag_of(e, t) for e in cands)
                rec[m]['extra'][t] = len(cands) - len(linked)
                rec[m]['within_200ms'][t] = sum(err <= .20 for err, _ in linked.values())
        rows[name] = rec
    return rows


def v11_summary(v11, root, prefix='side_person'):
    """v11 log is {clip: {events:[...]}}; the main file is the v11 15 Hz run."""
    out = {}
    for idx in range(1, 21):
        name = prefix + str(idx)
        ev = v11[name]['events'] if isinstance(v11[name], dict) else v11[name]
        times = truth(root, name)
        rec = {'events': {}, 'matched': {}, 'flags': {}, 'extra': {}, 'within_200ms': {}}
        for t in TASKS:
            cands, linked = match_task(times, ev, t)
            rec['events'][t] = len(cands)
            rec['matched'][t] = len(linked)
            rec['flags'][t] = sum(flag_of(e, t) for e in cands)
            rec['extra'][t] = len(cands) - len(linked)
            rec['within_200ms'][t] = sum(err <= .20 for err, _ in linked.values())
        out[name] = rec
    return out


def pairing(scores, v11, root, tol=0.15):
    """Event-level comparison R7 modes vs v11 15 Hz, per person and task."""
    out = {}
    for idx in range(1, 21):
        name = 'side_person' + str(idx)
        ev11 = v11[name]['events'] if isinstance(v11[name], dict) else v11[name]
        rec = {}
        for m in MODES:
            ev = scores[idx][m]['events']
            rec[m] = {}
            for t in TASKS:
                A = task_events(ev11, t)
                B = task_events(ev, t)
                pairs, only_a, only_b = pair_modes(A, B, tol)
                flips = Counter()
                for i, j, d in pairs:
                    ha, hb = flag_of(A[i], t), flag_of(B[j], t)
                    flips[('hit' if ha else 'neg') + '->' + ('hit' if hb else 'neg')] += 1
                rec[m][t] = {'v11': len(A), 'mode': len(B), 'both': len(pairs), 'only_v11': len(only_a),
                             'only_mode': len(only_b), 'flips': dict(flips),
                             'only_v11_t': [round(A[i]['bottom_s'], 2) for i in only_a],
                             'only_mode_t': [round(B[j]['bottom_s'], 2) for j in only_b]}
        out[name] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('cache', type=Path)
    ap.add_argument('v11', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--reuse', action='store_true', help='reuse raw_scores.json if present')
    a = ap.parse_args()
    raw = a.output.with_name('external_person_raw.json')
    if a.reuse and raw.exists():
        scores = {int(k): v for k, v in json.loads(raw.read_text(encoding='utf-8')).items()}
    else:
        t = time.time()
        scores = run(a)
        print('elapsed', round(time.time() - t, 1), flush=True)
        raw.write_text(json.dumps({str(k): v for k, v in scores.items()}), encoding='utf-8')
    v11 = json.loads(a.v11.read_text(encoding='utf-8'))
    per = per_person(scores, a.root)
    v11s = v11_summary(v11, a.root)
    pair15 = pairing(scores, v11, a.root, tol=0.15)
    pair08 = pairing(scores, v11, a.root, tol=0.08)
    out = {'per_person': per, 'v11_15hz': v11s, 'pairing_tol_0.15': pair15, 'pairing_tol_0.08': pair08}
    a.output.write_text(json.dumps(out, indent=1), encoding='utf-8')

    # console summaries: task-level totals and per-person key columns
    for label, src in (('R7', per), ('v11', v11s)):
        for t in TASKS:
            tot = {m: (sum(x[m]['events'][t] for x in src.values()) if label == 'R7' else sum(x['events'][t] for x in src.values()),
                       sum(x[m]['matched'][t] for x in src.values()) if label == 'R7' else sum(x['matched'][t] for x in src.values()),
                       sum(x[m]['flags'][t] for x in src.values()) if label == 'R7' else sum(x['flags'][t] for x in src.values()))
                   for m in (MODES if label == 'R7' else ['v11'])}
            print(label, t, {k: v for k, v in tot.items()})
    print('\nper-person (events/matched/flags, task forward_lean | shallow_depth; provisional/lock):')
    for name in sorted(per, key=lambda s: int(s.replace('side_person', ''))):
        p = per[name]
        cols = []
        for m in ('7.5', '12', 'carry_12', 'file_12', 'file_15'):
            c = p[m]
            cols.append(f"{m}:L{c['events']['forward_lean']}/{c['matched']['forward_lean']}/{c['flags']['forward_lean']}"
                        f" S{c['events']['shallow_depth']}/{c['matched']['shallow_depth']}/{c['flags']['shallow_depth']}"
                        f" lock{c['lock_rate']:.2f} prov{c['provisional']}")
        print(name, '|', ' || '.join(cols))
    print('\npairing carry_12 vs v11 (lean, shallow):')
    for name in sorted(pair15, key=lambda s: int(s.replace('side_person', ''))):
        c = pair15[name]['carry_12']
        print(name, 'lean', c['forward_lean'], '| shallow', {k: v for k, v in c['shallow_depth'].items() if k != 'only_v11_t' and k != 'only_mode_t'})
    print('\npairing file_15 vs v11 (sanity):')
    for name in sorted(pair15, key=lambda s: int(s.replace('side_person', ''))):
        c = pair15[name]['file_15']
        print(name, 'lean', {k: v for k, v in c['forward_lean'].items() if 'only' not in k}, '| shallow', {k: v for k, v in c['shallow_depth'].items() if 'only' not in k})


if __name__ == '__main__':
    main()
