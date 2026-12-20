# -*- coding: utf-8 -*-
"""Half-body appearance similarity: can upper/lower clothing split separate posture change from person swap?"""
import sys
from pathlib import Path
LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab"
sys.path.insert(0, LIB)
sys.path.insert(0, LAB + "/lock")
import numpy as np
from evidence import cases, cache_file
from swap import read, episode, shifted
from station import feet

calib = Path(sys.argv[1]); cache = Path(sys.argv[2])

def cos(a, b):
    return float(a @ b) / 2.

res = []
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
        c_hist = np.stack([c[0] for _, c, _ in start]).reshape(8, 2, 128)
        donors = [o for o in keys if o.split("_squat_")[0] != key.split("_squat_")[0] and o.split("_")[-1] == view and o != key][:8]
        for other in donors:
            donor = data[other]
            dc = np.stack([c[0] for _, c, _ in donor[8:12]]).reshape(4, 2, 128)
            # both shapes (n, 2, 128)
            for half, name in ((0, "upper"), (1, "lower"), (None, "full")):
                if half is None:
                    oh = c_hist.reshape(8, 256); dh = dc.reshape(-1, 256)
                else:
                    oh = c_hist[:, half, :]; dh = dc[:, half, :]
                # similarity like VerifiedStation: max over trusted of (h@c)/2
                s = (dh @ oh.T).max(axis=1) / 2.
                res.append(dict(split=split, key=key, donor=other, half=name, s=[round(float(x), 3) for x in s]))

import statistics as stt
for half in ("upper", "lower", "full"):
    for split in ("val", "test"):
        v = [r["s"][0] for r in res if r["half"] == half and r["split"] == split]
        print("%-5s %-4s n=%d first-frame sim median %.3f p10 %.3f p25 %.3f p75 %.3f max %.3f  >0.66: %d" % (
            half, split, len(v), stt.median(v), np.percentile(v, 10), np.percentile(v, 25), np.percentile(v, 75), max(v), sum(1 for x in v if x >= .66)))
