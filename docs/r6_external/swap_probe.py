# -*- coding: utf-8 -*-
"""Probe raw trusted-similarity trajectories after a synthetic same-spot swap (donor) vs self-return."""
import sys, os
from pathlib import Path
LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab"
sys.path.insert(0, LIB)
sys.path.insert(0, LAB + "/lock")
import numpy as np
from evidence import cases, cache_file
from swap import read, episode, shifted
from station import feet
from observe import pose_ok
from verified import VerifiedStation

calib = Path(sys.argv[1]); cache = Path(sys.argv[2])
rows = []
for split in ("val", "test"):
    data = {}
    for key, _, _ in cases(calib, split, "single"):
        e = episode(read(cache_file(cache, "single", key)))
        if e is not None:
            data[key] = e
    keys = list(data)
    for key in keys:
        seq = data[key]; start = seq[:8]
        view = key.split("_")[-1]
        donors = [o for o in keys if o.split("_squat_")[0] != key.split("_squat_")[0] and o.split("_")[-1] == view and o != key][:8]
        for other in donors:
            donor = data[other]
            offset = feet(seq[7][2][0]) - feet(donor[8][2][0])
            st = VerifiedStation()
            seq2 = start + list(shifted(donor[8:], offset))
            sims = []
            for i, (b, c, p) in enumerate(seq2):
                t = i / 7.5
                if i == 0:
                    st.start(t, b, c, 0, p[0]); continue
                s_raw = float(st.similarity(c[0])) if len(b) else None
                st.step(t, b, c, lambda q: pose_ok(p[q]), p)
                if i >= 8:
                    sims.append(None if s_raw is None else round(s_raw, 3))
            rows.append(dict(split=split, key=key, donor=other, sims=sims[:5], final=st.state))

import statistics as stt
for split in ("val", "test"):
    v = [r["sims"][0] for r in rows if r["split"] == split and r["sims"] and r["sims"][0] is not None]
    print(split, "pairs", len(v), "first-post-swap sim: median %.3f p10 %.3f p25 %.3f p75 %.3f max %.3f" % (
        stt.median(v), np.percentile(v, 10), np.percentile(v, 25), np.percentile(v, 75), max(v)))
    acc = [r for r in rows if r["split"] == split and r["sims"] and r["sims"][0] is not None and r["final"] == "locked"]
    print("   pairs ending locked:", len(acc), "their first sims:", [r["sims"][0] for r in acc])
print("sample trajectories (val):")
for r in [x for x in rows if x["split"] == "val"][:10]:
    print(" ", r["donor"][:14], r["sims"], r["final"])
