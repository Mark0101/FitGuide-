# -*- coding: utf-8 -*-
"""Zoomed comparison sheet of bottom frames: good vs bad posture."""
import csv, os
import numpy as np
import cv2

ROOT = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib"
OUT = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/frames"
rows = {}
with open(ROOT + "/labels_raw.csv", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        rows.setdefault(r["clip_id"], []).append(r)

SEL = [
    ("subject_026_squat_good_diagonal", "4", "026 good r4"),
    ("subject_026_squat_good_diagonal", "8", "026 good r8"),
    ("subject_026_squat_good_diagonal", "10", "026 good r10"),
    ("subject_026_squat_bad_diagonal", "4", "026 bad r4"),
    ("subject_026_squat_bad_diagonal", "10", "026 bad r10"),
    ("subject_009_squat_good_diagonal", "3", "009 good r3 (new FP)"),
]
cells = []
for cid, ridx, label in SEL:
    r = [x for x in rows[cid] if x["rep_idx"] == ridx][0]
    t = 0.5 * (float(r["bottom_start_s"]) + float(r["bottom_end_s"]))
    vc = cv2.VideoCapture(ROOT + "/videos_squat/" + cid + ".mp4")
    vc.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, fr = vc.read(); vc.release()
    crop = fr[300:940, 0:500]
    crop = cv2.resize(crop, (380, 486))
    cv2.rectangle(crop, (0, 0), (250, 26), (0, 0, 0), -1)
    cv2.putText(crop, label, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cells.append(crop)
sheet = np.zeros((2 * 486, 3 * 380, 3), np.uint8)
for i, c in enumerate(cells):
    rr, cc = divmod(i, 3)
    sheet[rr * 486:(rr + 1) * 486, cc * 380:(cc + 1) * 380] = c
out = OUT + "/compare_zoom.png"
cv2.imwrite(out, sheet)
print("wrote", out, sheet.shape)
