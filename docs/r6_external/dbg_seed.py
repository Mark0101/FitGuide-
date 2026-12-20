# -*- coding: utf-8 -*-
import sys
LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab"
sys.path.insert(0, LIB)
sys.path.insert(0, LAB + "/lock")
sys.path.insert(0, LAB + "/focus")
import numpy as np, cv2
from observe import ROOT, load
from detector import detect, split
from target import point_seed

net = load(ROOT / 'models')
PTS = {2: (0.503, 0.421), 5: (0.502, 0.410), 11: (0.512, 0.388), 12: (0.515, 0.337), 13: (0.490, 0.376), 14: (0.493, 0.364)}
for i, (px, py) in PTS.items():
    path = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/squat_repo/squat_dataset_publication-main/data/raw/side/side_person%d.mp4" % i
    vc = cv2.VideoCapture(path)
    ok, fr = vc.read(); vc.release()
    h, w = fr.shape[:2]
    det = detect(net, fr)
    strong, weak = split(det, h)
    print("person", i, "frame", w, h, "ndet", len(det), "nstrong", len(strong))
    for row in det[np.argsort(-det[:, 4])][:4]:
        print("   box", [round(float(v), 1) for v in row[:4]], "score", round(float(row[4]), 2))
    pt = np.array([px * w, py * h])
    seed = point_seed(strong, pt)
    print("   point", pt.round(1), "seed", seed, "strong_boxes", len(strong))
