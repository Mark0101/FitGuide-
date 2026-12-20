# -*- coding: utf-8 -*-
"""Safety regression for appearance-gate changes: synthetic same-spot substitution (lock/swap.py protocol).

usage: R6_VARIANT=orig|v5 python gate_safety.py <calib> <cache> <out.json>
orig = R6 VerifiedStation as shipped; v5 = R6_GATE (trusted-set similarity) + R6_SIM_FLOOR (0.55).
"""
import os, sys, json, types
from collections import Counter
from pathlib import Path

LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab"
sys.path.insert(0, LIB)
sys.path.insert(0, LAB + "/lock")

variant = os.environ.get("R6_VARIANT", "orig")
V = set(variant.split("+"))
if "gate" in V:
    import station as _st_mod
    _gsrc = open(LAB + "/lock/station.py", encoding="utf-8").read()
    _old = "        if min(look,short)>(.43 if lost else .62) or look>.74:return self.pause('uncertain')"
    _cap = os.environ.get("R6_LOOK_CAP", ".74")
    _new = ("        gate=self.similarity(c[j]) if hasattr(self,'trusted') else 1.-look\n"
            "        if gate<(.57 if lost else .66) or look>" + _cap + ":return self.pause('uncertain')")
    assert _old in _gsrc
    _gsrc = _gsrc.replace(_old, _new)
    _ns = {"__file__": LAB + "/lock/station.py", "__name__": "station_patched"}
    exec(compile(_gsrc, LAB + "/lock/station.py", "exec"), _ns)
    _st_mod.Station.step = _ns["Station"].step
def _knee_angle(pose):
    def ang(a, b, c):
        ar = 848. / 478.
        v1 = np.array([(a[0] - b[0]) * ar, a[1] - b[1]]); v2 = np.array([(c[0] - b[0]) * ar, c[1] - b[1]])
        n = np.linalg.norm(v1) * np.linalg.norm(v2)
        if n < 1e-6: return None
        return float(np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1, 1))))
    ks = []
    for h, k, a in ((11, 13, 15), (12, 14, 16)):
        if pose[h, 2] >= .25 and pose[k, 2] >= .25 and pose[a, 2] >= .25:
            v = ang(pose[h], pose[k], pose[a])
            if v is not None: ks.append(v)
    return min(ks) if ks else None
if "ctx" in V or "knee" in V:
    import station as _st_mod
    import verified as _ver_mod
    _gsrc = open(LAB + "/lock/station.py", encoding="utf-8").read()
    _old = "        if min(look,short)>(.43 if lost else .62) or look>.74:return self.pause('uncertain')"
    _gsrc = _gsrc.replace(_old, "        if look>.80:return self.pause('uncertain')")
    _ns = {"__file__": LAB + "/lock/station.py", "__name__": "station_patched"}
    exec(compile(_gsrc, LAB + "/lock/station.py", "exec"), _ns)
    _st_mod.Station.step = _ns["Station"].step
    _feet = _st_mod.feet
    def _ctx_step(self, t, b, c, valid, poses):
        if self.quarantine and self.state not in ('expired','unselected','confirming'):
            self.state = 'uncertain'
        mismatch = False
        hmax = max(getattr(self, '_h_max', 0.0), self.height)
        self._h_max = hmax
        def allowed(j):
            nonlocal mismatch
            if not valid(j):
                return False
            sim = self.similarity(c[j])
            if sim >= 0.66:
                mismatch = False; return True
            h = float(b[j][3] - b[j][1])
            knee = _knee_angle(poses[j])
            in_squat = (knee is not None and knee < 132.) if "knee" in V else (h < .82 * hmax)
            if in_squat and sim >= 0.40 and len(b) == 1:
                foot = _feet(poses[j])
                if foot is not None and float(np.linalg.norm(foot - self.position)) / self.height < .06:
                    mismatch = False; return True
            mismatch = True; return False
        j = _st_mod.Station.step(self, t, b, c, allowed, poses)
        if self.state == 'expired':
            self.trusted.clear()
        elif j >= 0:
            self.trusted.append(c[j].copy())
            self.quarantine = False
            self._h_max = max(float(b[j][3] - b[j][1]), getattr(self, '_h_max', 0.0))
        elif mismatch or self.state in ('ambiguous','uncertain'):
            self.quarantine = True
            self.pause('uncertain' if mismatch else self.state)
        return j
    _ver_mod.VerifiedStation.step = _ctx_step
if "floor" in V:
    import verified as _ver_mod
    _orig_sim = _ver_mod.VerifiedStation.similarity
    _fl = float(os.environ.get("R6_FLOOR_VAL", "0.55"))
    def _sim2(self, c, _o=_orig_sim, _f=_fl):
        return min(1.0, float(_o(self, c)) * (0.66 / _f))
    _ver_mod.VerifiedStation.similarity = _sim2

import numpy as np
from evidence import cases, cache_file
from swap import read, episode, clean, shifted
from station import feet, SameBottom
from observe import pose_ok
from verified import VerifiedStation, ConsensusStation


def run(seq, start=8):
    st = VerifiedStation()
    cnt = Counter()
    for i, (b, c, p) in enumerate(seq):
        t = i / 7.5
        if i == 0:
            st.start(t, b, c, 0, p[0]); k = 0
        else:
            k = st.step(t, b, c, lambda q: pose_ok(p[q]), p)
        if i >= start:
            if k >= 0:
                cnt["acc"] += 1
                cnt["acc_any"] = 1
            cnt["frames"] += 1
            cnt["state_" + st.state] += 1
        if st.state == "expired":
            cnt["prompt"] = 1
            break
    return cnt


def main():
    calib = Path(sys.argv[1]); cache = Path(sys.argv[2]); out = Path(sys.argv[3])
    data = {}
    for split in ("val", "test"):
        for key, _, _ in cases(calib, split, "single"):
            rows = read(cache_file(cache, "single", key))
            e = episode(rows)
            if e is not None:
                data[key] = (split, e)
    res = {"variant": variant, "eligible": len(data), "splits": {}}
    for split in ("val", "test"):
        keys = [k for k, (s, _) in data.items() if s == split]
        ctrl = Counter(); swap = Counter(); pairs = 0; any_pair = 0
        for key in keys:
            seq = data[key][1]
            start = seq[:8]
            ctrl.update(run(start + seq[8:], 8))
            view = key.split("_")[-1]
            donors = [o for o in keys if o.split("_squat_")[0] != key.split("_squat_")[0] and o.split("_")[-1] == view and o != key]
            for other in donors[:8]:
                donor = data[other][1]
                offset = feet(seq[7][2][0]) - feet(donor[8][2][0])
                r = run(start + list(shifted(donor[8:], offset)), 8)
                swap.update(r)
                pairs += 1
                any_pair += int(r.get("acc_any", 0))
        res["splits"][split] = {
            "clips": len(keys),
            "control_frames": dict(ctrl),
            "swap_frames": dict(swap),
            "donor_pairs": pairs,
            "donor_pairs_any_accept": any_pair,
            "swap_accept_rate": round(swap["acc"] / max(1, swap["frames"]), 4),
            "control_accept_rate": round(ctrl["acc"] / max(1, ctrl["frames"]), 4),
        }
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["splits"], indent=1))


if __name__ == "__main__":
    main()
