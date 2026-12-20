# -*- coding: utf-8 -*-
"""Extract bottom-of-squat frames for visual review (no model scores drawn)."""
import csv, os, sys
import numpy as np
import cv2

ROOT = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib"
csv_path = ROOT + "/labels_raw.csv"
vid_dir = ROOT + "/videos_squat"
OUT = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/frames"
os.makedirs(OUT, exist_ok=True)

rows = {}
with open(csv_path, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        rows.setdefault(r["clip_id"], []).append(r)

CLIPS = ["subject_026_squat_good_diagonal", "subject_026_squat_bad_diagonal", "subject_009_squat_good_diagonal"]

def grab(vc, t):
    vc.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, fr = vc.read()
    return fr if ok else None

for cid in CLIPS:
    path = vid_dir + "/" + cid + ".mp4"
    vc = cv2.VideoCapture(path)
    fps = vc.get(cv2.CAP_PROP_FPS)
    W = int(vc.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(vc.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(cid, "fps", round(fps, 2), "size", W, H, "reps", len(rows[cid]), flush=True)
    thumbs = []
    for r in rows[cid]:
        bs = float(r["bottom_start_s"]); be = float(r["bottom_end_s"])
        t = 0.5 * (bs + be)
        fr = grab(vc, t)
        if fr is None:
            print("  miss", r["rep_idx"], t); continue
        scale = 360.0 / H
        sm = cv2.resize(fr, (int(W * scale), 360))
        lab = "r%s t=%.2f" % (r["rep_idx"], t)
        cv2.rectangle(sm, (0, 0), (150, 26), (0, 0, 0), -1)
        cv2.putText(sm, lab, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(sm)
    vc.release()
    # grid: up to 4 per row, auto cell size
    n = len(thumbs)
    cols = 4 if n > 6 else 3
    rows_n = (n + cols - 1) // cols
    th, tw = thumbs[0].shape[:2]
    sheet = np.zeros((rows_n * th, cols * tw, 3), np.uint8)
    for i, im in enumerate(thumbs):
        rr, cc = divmod(i, cols)
        sheet[rr * th:(rr + 1) * th, cc * tw:(cc + 1) * tw] = im
    out = OUT + "/" + cid + "_bottom.png"
    cv2.imwrite(out, sheet)
    print("  wrote", out, sheet.shape, flush=True)
