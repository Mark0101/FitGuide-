# -*- coding: utf-8 -*-
"""Per-rep relative trunk lean (bottom vs standing-top) for 026 good/bad and 009 good, from R5 pose cache."""
import sys, csv
from pathlib import Path
import numpy as np

LAB = Path(r"C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab")
sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB / "lock")); sys.path.insert(0, str(LAB / "focus"))
from evaluate import read
from recover_cache import cache_file
from squat_live import frame

SRC = Path(r"C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r5_pose")
CALIB = Path(r"C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib")
rows = list(csv.DictReader(open(CALIB / "labels_raw.csv", encoding="utf-8-sig")))
CLIPS = ["subject_026_squat_good_diagonal", "subject_026_squat_bad_diagonal", "subject_009_squat_good_diagonal"]
OUT = {}

for clip in CLIPS:
    a = read(cache_file(SRC, "single", clip))
    t, ptr, pose = a["t"], a["ptr"], a["pose"]
    rs = sorted([r for r in rows if r["clip_id"] == clip], key=lambda r: int(r["rep_idx"]))

    # feature matrix per sampled frame
    T, F = [], []
    for i, ti in enumerate(t):
        sl = slice(ptr[i], ptr[i + 1])
        P = pose[sl]
        for j in range(len(P)):
            f = frame(P[j])
            if f is not None:
                T.append(ti); F.append(f)
    T = np.array(T); F = np.array(F)

    recs = []
    for k, r in enumerate(rs):
        b0, b1 = float(r["bottom_start_s"]), float(r["bottom_end_s"])
        d0 = float(r["descent_start_s"]); a1 = float(r["ascent_end_s"])
        # bottom window
        mb = (T >= b0 - 0.13) & (T <= b1 + 0.13)
        # standing-top windows: just before descent and just after ascent
        mt = ((T >= d0 - 0.60) & (T <= d0 - 0.03)) | ((T >= a1 + 0.06) & (T <= a1 + 0.65))
        if mb.sum() == 0 or mt.sum() == 0:
            recs.append((int(r["rep_idx"]), r["forward_lean"], r["tag_source"], np.nan, np.nan, np.nan, int(mb.sum()), int(mt.sum())))
            continue
        lean_b = float(np.median(F[mb, 1])); knee_b = float(np.median(F[mb, 3])); thigh_b = float(np.median(F[mb, 0]))
        lean_t = float(np.median(F[mt, 1]))
        recs.append((int(r["rep_idx"]), r["forward_lean"], r["tag_source"], round(lean_b, 1), round(lean_t, 1), round(knee_b, 1), int(mb.sum()), int(mt.sum())))

    print("\n===", clip, "FL labels:", sorted(set(r["forward_lean"] for r in rs)), "tag:", sorted(set(r["tag_source"] for r in rs)))
    print(" rep  lab  lean_bottom  lean_top  dLean  knee_bottom  n_bot n_top")
    for x in recs:
        print("  %2d   %s   %6s     %6s   %6s    %6s     %2d   %2d" % (
            x[0], x[1], x[3], x[4], (round(x[3] - x[4], 1) if np.isfinite(x[3]) and np.isfinite(x[4]) else "nan"), x[5], x[6], x[7]))

    good = [x for x in recs if np.isfinite(x[3]) and np.isfinite(x[4])]
    if len(good) >= 2:
        lb = np.array([x[3] for x in good]); lt = np.array([x[4] for x in good]); dl = lb - lt; kb = np.array([x[5] for x in good])
        print("  n=%d  lean_bottom med %.1f (%.1f-%.1f) | dLean med %.1f (%.1f-%.1f) | knee_bottom med %.1f" % (
            len(good), np.median(lb), lb.min(), lb.max(), np.median(dl), dl.min(), dl.max(), np.median(kb)))
        OUT[clip] = {"n": len(good), "lean_bottom": lb.tolist(), "lean_top": lt.tolist(), "dlean": dl.tolist(), "knee_bottom": kb.tolist(),
                     "reps": [x[0] for x in good]}

import json
json.dump(OUT, open(r"C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/rel_lean_026.json", "w"), indent=1)
print("\nwrote rel_lean_026.json")
