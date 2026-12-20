# -*- coding: utf-8 -*-
"""Carry-mode swap safety regression using the real R7 Adaptive engine on cached single-person evidence.

Protocol follows r7/.../base/lock/swap.py: target clip = first 8 clean frames, then 15 frames of donor
(different subject, same view) shifted onto the target's foot position, or target itself (control).
Detections are replayed at the fixed 7.5 Hz cache cadence; box scores are synthetic because the cached
evidence stores boxes only:
  strong_* : every box scored .90 (baseline path; carry is never eligible because a strong box exists)
  weak_*   : every box scored .35 (the exact condition carry is designed for: target inside the zone
             but detection score drops below .40 for a few frames)
For each arm and mode (safe=solo carry=False, carry=solo carry=True) we count accepted frames
(state=='locked') from frame 8 on, which is the leakage (swap_donor) or liveness (control_target) rate.
"""
import argparse, json, sys, itertools
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path(__file__).resolve().parent
LAB = HOME.parent / 'r7' / 'FitGuide-Squat-R7-Lab'
LIB = 'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs'
sys.path.insert(0, LIB)
sys.path.insert(0, str(LAB / 'adaptive'))
sys.path.insert(0, str(LAB / 'base' / 'lock'))

import numpy as np
import engine as eng
from swap import read, episode, shifted
from evidence import cases, cache_file
from station import feet

LOOKUP = {}
NET = {'lookup': LOOKUP}


def key_of(box):
    return np.asarray(box, dtype='f').reshape(4).tobytes()


def fake_clothes(frame, box):
    return LOOKUP[key_of(box)]['c']


class FakeNet:
    def estimate(self, frame, boxes):
        out = [LOOKUP[key_of(b)]['p'] for b in boxes]
        return np.asarray(out, dtype='f'), None


class FakeFrame:
    def __init__(self, h, w):
        self.shape = (int(h), int(w), 3)


eng.clothes = fake_clothes
import detector as _det_mod  # noqa: E402
_det_mod.clothes = fake_clothes


def load_episodes(calib, cache):
    data = {}
    dims = {}
    for split in ('val', 'test'):
        for k, _, _ in cases(calib, split, 'single'):
            path = cache_file(cache, 'single', k)
            if not path.exists():
                continue
            rows = read(path)
            e = episode(rows)
            with np.load(path, allow_pickle=False) as z:
                dims[k] = tuple(int(x) for x in z['dims'])  # (w, h)
            if e is not None:
                data[k] = (split, e)
    return data, dims


def make_frames(seq, score, h, w, t0=0.):
    """One cache row -> (t, det[n,5], lookup) with synthetic score."""
    frames = []
    for i, (b, c, p) in enumerate(seq):
        det = np.concatenate([np.asarray(b, dtype='f'), np.full((len(b), 1), float(score), dtype='f')], axis=1)
        lookup = {key_of(row[:4]): {'c': np.asarray(c[j], dtype='f'), 'p': np.asarray(p[j], dtype='f')}
                  for j, row in enumerate(det)}
        frames.append((t0 + i / 7.5, det, lookup))
    return frames


def replay(seq, view, h, w, carry, score, click):
    """Drive the real Adaptive engine through one replay; returns accepted-frame flags per step."""
    LOOKUP.clear()
    net = FakeNet()
    E = eng.Adaptive(net, view, None, solo=True, fast=12, carry=carry)
    frame = FakeFrame(h, w)
    locked = []
    states = []
    for i, (t, det, lookup) in enumerate(seq):
        LOOKUP.clear()
        LOOKUP.update(lookup)
        pt = click if i == 0 else None
        try:
            E.step(t, frame, pt, det=det)
        except ValueError as exc:
            if i == 0:
                return None, str(exc)
            raise
        states.append(E.state)
        locked.append(E.state == 'locked')
    return {'locked': locked, 'states': states, 'provisional': E.provisional,
            'seeds': E.weak_seeds}, None


def click_point(seq, w, h):
    b = seq[0][0][0][:4]
    return (float((b[0] + b[2]) / 2. / w), float((b[1] + b[3]) / 2. / h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('calib', type=Path)
    ap.add_argument('cache', type=Path)
    ap.add_argument('output', type=Path)
    a = ap.parse_args()
    data, dims = load_episodes(a.calib, a.cache)
    keys = sorted(data)
    # height fraction of the single box in each clean episode frame
    frac = [float((b[0][3] - b[0][1]) / dims[k][1]) for k in keys for b, c, p in data[k][1]]
    res = {'episodes': len(keys), 'box_height_frac': {'min': min(frac), 'median': float(np.median(frac)), 'max': max(frac)},
           'box_height_frac_ge_0.22': sum(x > .22 for x in frac), 'frames': len(frac), 'splits': {}}
    for split in ('val', 'test'):
        skeys = [k for k in keys if data[k][0] == split]
        out = {'clips': len(skeys), 'pairs': 0, 'arms': {}}
        arms = {}
        for score_tag, score in (('strong', .90), ('weak', .35)):
            for whose in ('target', 'donor'):
                for mode, carry in (('safe', False), ('carry', True)):
                    arms[(score_tag, whose, mode)] = Counter()
        for key in skeys:
            seq_t = data[key][1]
            view = key.split('_')[-1]
            w, h = dims[key]
            click = click_point(seq_t, w, h)
            head = seq_t[:8]
            tail_self = seq_t[8:]
            # donors: different subject, same view
            donors = [o for o in skeys if o.split('_squat_')[0] != key.split('_squat_')[0]
                      and o.split('_')[-1] == view and o != key]
            for other in donors:
                seq_d = data[other][1]
                offset = feet(seq_t[7][2][0]) - feet(seq_d[8][2][0])
                tail_donor = list(shifted(seq_d[8:], offset))
                out['pairs'] += 1
                for score_tag, score in (('strong', .90), ('weak', .35)):
                    for whose, tail in (('target', tail_self), ('donor', tail_donor)):
                        frames = (make_frames(list(head), .90, h, w)
                                  + make_frames(list(tail), score, h, w, t0=8 / 7.5))
                        for mode, carry in (('safe', False), ('carry', True)):
                            r, err = replay(frames, view, h, w, carry, score, click)
                            c = arms[(score_tag, whose, mode)]
                            if r is None:
                                c['init_fail'] += 1
                                continue
                            acc = r['locked'][8:]
                            c['frames'] += len(acc)
                            c['acc'] += sum(acc)
                            c['pairs'] += 1
                            c['any'] += int(any(acc))
                            c['provisional'] += r['provisional']
                            if sum(acc):
                                c['first_acc_frame'] = min(j for j, x in enumerate(acc) if x)
                                c['last_acc_frame'] = max(j for j, x in enumerate(acc) if x)
                            st = Counter(r['states'][8:])
                            for kk, vv in st.items():
                                c['state_' + kk] += vv
        for (score_tag, whose, mode), c in arms.items():
            d = dict(c)
            d['acc_rate'] = round(c['acc'] / max(1, c['frames']), 4)
            d['pairs_any_rate'] = round(c['any'] / max(1, c['pairs']), 4)
            out['arms'][f'{score_tag}_{whose}_{mode}'] = d
        res['splits'][split] = out
    a.output.write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
