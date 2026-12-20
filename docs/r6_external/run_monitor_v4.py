# -*- coding: utf-8 -*-
"""v4 candidate = v2 patch + optional higher sampling rate (R6_FPS=15) via patched live.run (in memory)."""
import sys, runpy, os, types

LIB = "C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/libs"
LAB = "C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab"
sys.path.insert(0, LIB)
sys.path.insert(0, LAB + "/focus")
sys.path.insert(0, LAB + "/lock")

import numpy as np
import detector as _det
import target as _tgt


def _iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1]); ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _containment(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1]); ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    sa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1])); sb = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(sa, sb)


def _same_person(a, b):
    return _iou(a, b) > 0.5 or _containment(a, b) > 0.6


def split2(det, h):
    if len(det) == 0:
        return np.empty((0, 4), "f"), np.empty((0, 5), "f")
    order = np.argsort(-det[:, 4])
    kept = []
    for i in order:
        s = float(det[i, 4]); box = det[i, :4]
        if s > 0.40 and (box[3] - box[1]) > 0.22 * h:
            if any(_same_person(box, k) for k in kept):
                continue
            kept.append(box)
    if not kept:
        for i in order:
            s = float(det[i, 4]); box = det[i, :4]
            if s >= 0.28 and (box[3] - box[1]) > 0.22 * h:
                kept.append(box)
                break
    strong = np.asarray(kept, dtype="f").reshape(-1, 4)
    weak = np.asarray([det[i] for i in order if float(det[i, 4]) <= 0.40], dtype="f").reshape(-1, 5)
    return strong, weak


def point_seed2(boxes, point):
    p = np.asarray(point, dtype=float)
    if p.shape != (2,) or not np.isfinite(p).all() or len(boxes) == 0:
        return None
    keep = [i for i in range(len(boxes)) if (boxes[i][0] <= p[0] <= boxes[i][2]) and (boxes[i][1] <= p[1] <= boxes[i][3])]
    if not keep:
        return None
    clusters = []
    for idx in keep:
        placed = False
        for cl in clusters:
            if any(_same_person(boxes[idx], boxes[j]) for j in cl):
                cl.append(idx); placed = True; break
        if not placed:
            clusters.append([idx])
    if len(clusters) != 1:
        return None
    cl = clusters[0]
    return int(max(cl, key=lambda j: (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1])))


_det.split = split2
_tgt.point_seed = point_seed2

_FLOOR = os.environ.get("R6_SIM_FLOOR")
if _FLOOR:
    import verified as _ver
    _floor = float(_FLOOR)
    _orig_sim = _ver.VerifiedStation.similarity

    def _sim2(self, c):
        return min(1.0, float(_orig_sim(self, c)) * (0.66 / _floor))

    _ver.VerifiedStation.similarity = _sim2

_FPS = os.environ.get("R6_FPS")
if _FPS and float(_FPS) != 7.5:
    _src = open(LAB + "/lock/live.py", encoding="utf-8").read()
    _src = _src.replace("1/7.5", "1/" + str(float(_FPS)))
    _mod = types.ModuleType("live")
    _mod.__file__ = LAB + "/lock/live.py"
    exec(compile(_src, _mod.__file__, "exec"), _mod.__dict__)
    sys.modules["live"] = _mod

video, view, px, py, report = sys.argv[1:6]
sys.argv = ["monitor.py", "--video", video, "--view", view, "--point", px, py, "--report", report]
runpy.run_path(LAB + "/focus/monitor.py", run_name="__main__")
