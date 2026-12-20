# -*- coding: utf-8 -*-
import sys, json
LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab"
sys.path.insert(0, LIB); sys.path.insert(0, LAB + "/lock"); sys.path.insert(0, LAB + "/focus")
import numpy as np, cv2
from observe import ROOT, load
from detector import detect, split
net = load(ROOT / "models")
VID = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib/videos_squat/"
for clip in ["subject_026_squat_good_diagonal", "subject_026_squat_bad_diagonal", "subject_009_squat_good_diagonal"]:
    vc = cv2.VideoCapture(VID + clip + ".mp4"); ok, fr = vc.read(); vc.release()
    h, w = fr.shape[:2]
    det = detect(net, fr); strong, weak = split(det, h)
    print(clip, w, h, "ndet", len(det), "nstrong", len(strong))
    for row in det[np.argsort(-det[:, 4])][:4]:
        print("   box", [round(float(v), 1) for v in row[:4]], "score", round(float(row[4]), 2))
