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
for i in [2, 5, 11, 12, 13, 14]:
    path = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/squat_repo/squat_dataset_publication-main/data/raw/side/side_person%d.mp4" % i
    vc = cv2.VideoCapture(path)
    ok, fr = vc.read(); vc.release()
    h, w = fr.shape[:2]
    det = detect(net, fr)
    strong, weak = split(det, h)
    print("person", i, "nstrong", len(strong))
    for row in strong:
        x1, y1, x2, y2 = row
        print("   strong box", [round(float(v), 1) for v in row], "center", round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1))
    # look for grid points inside exactly one strong box
    cands = []
    for gx in np.linspace(0.2, 0.8, 25):
        for gy in np.linspace(0.2, 0.8, 25):
            pt = np.array([gx * w, gy * h])
            if point_seed(strong, pt) is not None:
                cands.append((round(gx, 3), round(gy, 3)))
    print("   candidate points:", cands[:6], "n", len(cands))
