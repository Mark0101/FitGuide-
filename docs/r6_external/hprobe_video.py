# -*- coding: utf-8 -*-
"""Per-frame upper/lower clothing similarity along a real clip (person16), vs anchor at t0."""
import sys, os
LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab"
sys.path.insert(0, LIB)
sys.path.insert(0, LAB)
sys.path.insert(0, LAB + "/lock")
import numpy as np
from pathlib import Path
from extract_rtm import load, cv2
from observe import observe

video = sys.argv[1]
net = load(Path(LAB + "/models"))
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
step = max(1, int(round(fps / 7.5)))
anchor = None
i = 0
print("t, nbox, box_h, full, upper, lower")
while True:
    ok = cap.grab()
    if not ok:
        break
    if i % step:
        i += 1
        continue
    ok, fr = cap.retrieve()
    if not ok:
        break
    b, c = observe(net, fr)
    t = i / fps
    if len(b):
        j = int(np.argmax(b[:, 3] - b[:, 1]))
        if anchor is None:
            anchor = c[j].copy()
            print("t=%.2f box h=%.0f anchor" % (t, b[j, 3] - b[j, 1]))
        else:
            cc = c[j].reshape(2, 128)
            aa = anchor.reshape(2, 128)
            u = float(cc[0] @ aa[0]) / 2.
            l = float(cc[1] @ aa[1]) / 2.
            f = float(c[j] @ anchor) / 2.
            print("t=%.2f n=%d h=%.0f full=%.3f upper=%.3f lower=%.3f" % (t, len(b), b[j, 3] - b[j, 1], f, u, l))
    else:
        print("t=%.2f n=0" % t)
    i += 1
