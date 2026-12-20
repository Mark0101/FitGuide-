# -*- coding: utf-8 -*-
"""What actually separates user-labelled forward_lean=1 from =0 reps? Per-rep features from R5 pose cache."""
import sys, csv, glob, os, statistics as st
from pathlib import Path
import numpy as np

LAB = Path(r"C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab")
sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB / "lock")); sys.path.insert(0, str(LAB / "focus"))
from evaluate import read
from squat_live import frame

SRC = Path(r"C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r5_pose/single")
CALIB = Path(r"C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib")
rows = list(csv.DictReader(open(CALIB / "labels_raw.csv", encoding="utf-8-sig")))
lab = {(r["clip_id"], int(r["rep_idx"])): r for r in rows}

FEATS = ["thigh", "lean", "shin", "knee", "hip", "hipdrop", "knee_thigh", "knee_body", "lean_shin", "knee_hip"]
OUT = []

files = sorted(glob.glob(str(SRC / "*.npz")))
print("cache clips:", len(files))
for fp in files:
    clip = os.path.splitext(os.path.basename(fp))[0]
    try:
        a = read(Path(fp))
    except Exception as e:
        print("read fail", clip, e); continue
    t, ptr, pose = a["t"], a["ptr"], a["pose"]
    T, F = [], []
    for i, ti in enumerate(t):
        P = pose[ptr[i]:ptr[i + 1]]
        for j in range(len(P)):
            f = frame(P[j])
            if f is not None:
                T.append(ti); F.append(f)
    if not T:
        continue
    T = np.array(T); F = np.array(F)
    for k in range(len(T) and 0, 0):
        pass
    reps = sorted({k[1] for k in lab if k[0] == clip})
    for rid in reps:
        r = lab[(clip, rid)]
        try:
            b0, b1 = float(r["bottom_start_s"]), float(r["bottom_end_s"])
            d0, a1 = float(r["descent_start_s"]), float(r["ascent_end_s"])
        except ValueError:
            continue
        mb = (T >= b0 - 0.13) & (T <= b1 + 0.13)
        mt = ((T >= d0 - 0.60) & (T <= d0 - 0.03)) | ((T >= a1 + 0.06) & (T <= a1 + 0.65))
        if mb.sum() == 0:
            continue
        f = np.median(F[mb], axis=0)
        lean_top = float(np.median(F[mt, 1])) if mt.sum() > 0 else np.nan
        rec = {"clip": clip, "rep": rid, "tag": r["tag_source"], "fl": r["forward_lean"], "quality": r["quality"],
               "view": r["view"], "subject": r["subject_id"], "n_b": int(mb.sum())}
        for name, v in zip(FEATS[:10], f[:10]):
            rec[name] = float(v)
        rec["dlean"] = rec["lean"] - lean_top if np.isfinite(lean_top) else np.nan
        rec["lean_m03thigh"] = rec["lean"] - 0.3 * rec["thigh"]
        OUT.append(rec)

print("reps with features:", len(OUT))
def auc(pos, neg):
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    # rank with ties average
    ranks = {}; i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        rk = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks.setdefault(allv[k][0], []).append(rk)
        i = j + 1
    r1 = sum(np.mean(ranks[v]) for v in pos)
    n1, n0 = len(pos), len(neg)
    return (r1 - n1 * (n1 + 1) / 2) / (n1 * n0)

user = [r for r in OUT if r["tag"] == "user" and r["fl"] in ("0", "1")]
pos = [r for r in user if r["fl"] == "1"]; neg = [r for r in user if r["fl"] == "0"]
print("\nuser-labelled reps:", len(user), "FL=1:", len(pos), "FL=0:", len(neg))
print("  FL=1 clips:", len(set(r["clip"] for r in pos)), "subjects:", len(set(r["subject"] for r in pos)))
keys = FEATS + ["dlean", "lean_m03thigh"]
print("\nfeature      FL1 median (IQR)        FL0 median (IQR)        AUC   dir")
for k in keys:
    p = [r[k] for r in pos if np.isfinite(r[k])]; n = [r[k] for r in neg if np.isfinite(r[k])]
    if len(p) < 3 or len(n) < 3: continue
    a = auc(p, n)
    print("%-12s %6.1f (%5.1f-%5.1f)   %6.1f (%5.1f-%5.1f)   %.2f  %s" % (
        k, st.median(p), np.percentile(p, 25), np.percentile(p, 75),
        st.median(n), np.percentile(n, 25), np.percentile(n, 75), a, "1>0" if a >= .5 else "0>1"))

# within-subject AUC for subjects having both classes
print("\nwithin-subject AUC (subjects with both classes):")
subs = sorted(set(r["subject"] for r in user))
for s in subs:
    p = [r[k] for r in pos if r["subject"] == s]; n = [r[k] for r in neg if r["subject"] == s]
    if len(p) >= 2 and len(n) >= 2:
        line = "  %s n1=%d n0=%d " % (s, len(p), len(n))
        for k in ["lean", "knee", "lean_shin", "knee_hip", "dlean", "lean_m03thigh"]:
            pp = [r[k] for r in pos if r["subject"] == s and np.isfinite(r[k])]
            nn = [r[k] for r in neg if r["subject"] == s and np.isfinite(r[k])]
            if len(pp) >= 2 and len(nn) >= 2:
                line += "%s %.2f  " % (k, auc(pp, nn))
        print(line)

# dataset good clips reference
ds = [r for r in OUT if r["tag"] == "dataset"]
print("\ndataset(good) reps with features:", len(ds))
for k in ["lean", "knee", "dlean", "lean_shin", "knee_hip", "lean_m03thigh"]:
    v = [r[k] for r in ds if np.isfinite(r[k])]
    print("  %-12s med %.1f (p25 %.1f, p75 %.1f)" % (k, st.median(v), np.percentile(v, 25), np.percentile(v, 75)))

import json
json.dump(OUT, open(r"C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/fl_label_features.json", "w"), indent=1)
print("\nwrote fl_label_features.json")
