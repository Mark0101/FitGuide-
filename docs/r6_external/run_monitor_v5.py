# -*- coding: utf-8 -*-
"""v5 = v4 (dedupe + seed rescue + optional sim floor + optional fps) + lock-state cause diagnostics when R6_DIAG=1."""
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

if os.environ.get("R6_GATE") == "1":
    # posture-tolerant appearance gate: judge by the 30-frame trusted set, keep anchor as hard cap
    import station as _st_mod
    _gsrc = open(LAB + "/lock/station.py", encoding="utf-8").read()
    _old = "        if min(look,short)>(.43 if lost else .62) or look>.74:return self.pause('uncertain')"
    assert _old in _gsrc
    _new = ("        gate=self.similarity(c[j]) if hasattr(self,'trusted') else 1.-look\n"
            "        if gate<(.57 if lost else .66) or look>" + os.environ.get('R6_LOOK_CAP', '.74') + ":return self.pause('uncertain')")
    _gsrc = _gsrc.replace(_old, _new)
    _ns = {"__file__": LAB + "/lock/station.py", "__name__": "station_patched"}
    exec(compile(_gsrc, LAB + "/lock/station.py", "exec"), _ns)
    _st_mod.Station.step = _ns["Station"].step
    sys.stderr.write("[gate] Station.step patched=%s\n" % ("gate=self.similarity" in _gsrc))


def _knee_angle(pose):
    def ang(a, b, c):
        ar = 848. / 478.
        v1 = np.array([(a[0] - b[0]) * ar, a[1] - b[1]]); v2 = np.array([(c[0] - b[0]) * ar, c[1] - b[1]])
        n = np.linalg.norm(v1) * np.linalg.norm(v2)
        if n < 1e-6: return None
        return float(np.degrees(np.arccos(np.clip(v1 @ v2 / n, -1, 1))))
    ks = []
    for h, k, a in ((11, 13, 15), (12, 14, 16)):
        if pose[h, 2] >= .25 and pose[k, 2] >= .25 and pose[a, 2] >= .25:
            v = ang(pose[h], pose[k], pose[a])
            if v is not None: ks.append(v)
    return min(ks) if ks else None

if os.environ.get("R6_GATE") in ("2", "3"):
    # v6 candidate: trusted-set appearance gate + squat-context tolerance (no global floor relaxation)
    import station as _st_mod
    import verified as _ver_mod
    _gsrc = open(LAB + "/lock/station.py", encoding="utf-8").read()
    _old = "        if min(look,short)>(.43 if lost else .62) or look>.74:return self.pause('uncertain')"
    assert _old in _gsrc
    _gsrc = _gsrc.replace(_old, "        if look>.80:return self.pause('uncertain')")
    _ns = {"__file__": LAB + "/lock/station.py", "__name__": "station_patched"}
    exec(compile(_gsrc, LAB + "/lock/station.py", "exec"), _ns)
    _st_mod.Station.step = _ns["Station"].step
    _feet = _st_mod.feet
    _dbg = os.environ.get("R6_DBG") == "1"

    def _ctx_step(self, t, b, c, valid, poses):
        if self.quarantine and self.state not in ('expired','unselected','confirming'):
            self.state = 'uncertain'
        mismatch = False
        hmax = max(getattr(self, '_h_max', 0.0), self.height)
        self._h_max = hmax

        def allowed(j):
            nonlocal mismatch
            if not valid(j):
                return False
            sim = self.similarity(c[j])
            if sim >= 0.66:
                mismatch = False; return True
            h = float(b[j][3] - b[j][1])
            knee = _knee_angle(poses[j])
            in_squat = (knee is not None and knee < 132.) if os.environ.get("R6_GATE") == "3" else (h < .82 * hmax)
            if in_squat and sim >= 0.40 and len(b) == 1:
                foot = _feet(poses[j])
                if foot is not None and float(np.linalg.norm(foot - self.position)) / self.height < .06:
                    mismatch = False; return True
            if _dbg:
                sys.stderr.write("[allowed-reject] t=%.2f sim=%.3f h=%.0f hmax=%.0f nb=%d\n" % (t, sim, h, hmax, len(b)))
            mismatch = True; return False

        j = _st_mod.Station.step(self, t, b, c, allowed, poses)
        if self.state == 'expired':
            self.trusted.clear()
        elif j >= 0:
            self.trusted.append(c[j].copy())
            self.quarantine = False
            self._h_max = max(float(b[j][3] - b[j][1]), getattr(self, '_h_max', 0.0))
        elif mismatch or self.state in ('ambiguous','uncertain'):
            self.quarantine = True
            self.pause('uncertain' if mismatch else self.state)
        return j

    _ver_mod.VerifiedStation.step = _ctx_step

_FLOOR = os.environ.get("R6_SIM_FLOOR")
if _FLOOR:
    import verified as _ver
    _floor = float(_FLOOR)
    _orig_sim = _ver.VerifiedStation.similarity

    def _sim2(self, c):
        return min(1.0, float(_orig_sim(self, c)) * (0.66 / _floor))

    _ver.VerifiedStation.similarity = _sim2

if os.environ.get("R6_ADAPT") == "1":
    # adaptive densification: sample at 15 Hz only while the target is locked and crouching (box much shorter than standing)
    _src = open(LAB + "/lock/live.py", encoding="utf-8").read()
    _head = """import os
_HMAX = [0.0]
_HLAST = [0.0]
_UNC = [0]
def _gap(session, args):
    b = getattr(session, 'box', None)
    if b is not None:
        h = float(b[3] - b[1])
        _HLAST[0] = h
        if h > _HMAX[0]: _HMAX[0] = h
    st = getattr(session, 'state', '')
    _UNC[0] = 0 if st == 'locked' else _UNC[0] + 1
    lim = int(os.environ.get('R6_ADAPT_UNC', '0'))
    if lim and _UNC[0] > lim:
        return 1 / 7.5
    if _HMAX[0] > 0 and 0 < _HLAST[0] < float(os.environ.get('R6_ADAPT_T', '.90')) * _HMAX[0]:
        return 1. / float(os.environ.get('R6_ADAPT_HZ', '15'))
    return 1 / 7.5
"""
    _src = _src.replace('from runtime import TargetSession,load,cv2,np,ROOT', 'from runtime import TargetSession,load,cv2,np,ROOT\n' + _head)
    _src = _src.replace("if point is not None:target=t+1/7.5", "if point is not None:target=t+_gap(session,args)")
    _src = _src.replace("elif live and t>=target+1/7.5:target=t+1/7.5", "elif live and t>=target+_gap(session,args):target=t+_gap(session,args)")
    _src = _src.replace("else:target+=1/7.5", "else:target+=_gap(session,args)")
    assert "_gap(session,args)" in _src and _src.count("_gap(session,args)") >= 4
    _mod = types.ModuleType("live")
    _mod.__file__ = LAB + "/lock/live.py"
    exec(compile(_src, _mod.__file__, "exec"), _mod.__dict__)
    sys.modules["live"] = _mod

_FPS = os.environ.get("R6_FPS")
if _FPS and float(_FPS) != 7.5:
    _src = open(LAB + "/lock/live.py", encoding="utf-8").read()
    _src = _src.replace("1/7.5", "1/" + str(float(_FPS)))
    _mod = types.ModuleType("live")
    _mod.__file__ = LAB + "/lock/live.py"
    exec(compile(_src, _mod.__file__, "exec"), _mod.__dict__)
    sys.modules["live"] = _mod

if os.environ.get("R6_DIAG") == "1":
    import station as _st
    import verified as _ver
    _DIAG = open(os.environ.get("R6_DIAG_OUT", LAB + "/../diag_lock.jsonl"), "w", encoding="utf-8")

    _diag_orig = _ver.VerifiedStation.step

    def _diag_step(self, t, b, c, valid, poses):
            if getattr(self, "trusted", None) is None:
                return _diag_orig(self, t, b, c, valid, poses)
            detail = {}
            # ---- replicate Station.step decision points, recording the cause ----
            if self.state in ('expired', 'unselected'):
                return _diag_orig(self, t, b, c, valid, poses)
            dt = t - self.time
            h = self.height
            dx = np.abs(_st.center(b)[:, 0] - self.position[0]) / h if len(b) else np.array([])
            ref = self.initial_bottom if self.align_bottom else self.position[1]
            dy = np.abs(b[:, 3] - ref) / h if len(b) else np.array([])
            zone = np.flatnonzero((dx < .30) & (dy < .23)) if len(b) else np.array([])
            detail.update(n_boxes=int(len(b)), n_zone=int(len(zone)), dt=round(float(dt), 3))
            if len(b) and len(zone) != 1:
                detail['boxes'] = [[round(float(x), 1) for x in bb] for bb in b]
                detail['zone'] = [int(z) for z in zone]
            if len(zone) == 1:
                j = int(zone[0])
                if valid(j):
                    pose = poses[j]
                    foot = _st.feet(pose)
                    detail['foot_dist'] = None if foot is None else round(float(np.linalg.norm(foot - self.position) / h), 3)
                    sim = self.similarity(c[j])
                    detail['sim_eff'] = round(float(sim), 3)
                    detail['sim_raw'] = round(float(np.max(np.asarray(self.trusted) @ c[j]) / 2.), 3)
                    detail['look'] = round(1 - float(c[j] @ self.anchor) / 2, 3)
                    detail['short'] = round(1 - float(c[j] @ self.memory) / 2, 3)
                    detail['lost'] = bool(dt > .31 or _st.overlap(self.box, b)[j] < .18 or self.state in ('uncertain', 'ambiguous', 'confirming'))
                else:
                    detail['valid'] = False
            j = _diag_orig(self, t, b, c, valid, poses)
            if j < 0:
                detail['t'] = round(float(t), 3)
                detail['reason'] = self.state
                detail['quarantine'] = bool(getattr(self, 'quarantine', False))
                _DIAG.write(__import__('json').dumps(detail) + "\n")
                _DIAG.flush()
            return j

    _ver.VerifiedStation.step = _diag_step

if os.environ.get("R6_THIN") == "1":
    # keep 15 Hz sampling for tracking/phase, but score features on a ~7.5 Hz grid of rows (original operating point)
    import lean.lean_stream as _ls2
    import shared.stream as _ss2
    _GAP = 1. / 7.5

    def _thin(seq, anchor_t, key):
        if len(seq) <= 3:
            return seq
        out = {}
        for p in seq:
            cell = int(round(p[key] / _GAP))
            d = abs(p[key] - anchor_t)
            if cell not in out or d < abs(out[cell][key] - anchor_t):
                out[cell] = p
        return [out[k] for k in sorted(out)]

    _enc = _ls2.encode
    def _enc_thin(rows, standing, mode):
        tp = max(rows, key=lambda r: r[2])[0]
        return _enc(_thin(rows, tp, 0), standing, mode)
    _ls2.encode = _enc_thin

    _desc = _ss2.describe
    def _desc_thin(rows, standing, index):
        at = rows[index][0]
        th = _thin(rows, at, 0)
        idx = min(range(len(th)), key=lambda j: abs(th[j][0] - at))
        return _desc(th, standing, idx)
    _ss2.describe = _desc_thin

if os.environ.get("R6_STABLE") == "1":
    # keep scorer streams across short re-lock token changes (stable stream id), instead of recreating the whole Session
    import runtime as _rt_mod

    def _up_stable(self, t, pose, token, unsafe=False):
        G = float(os.environ.get("R6_STABLE_GAP", "0.55"))
        if pose is None:
            if self.last is None or t - self.last > G:
                self.clear()
            self.lost = True
            return []
        gap = self.lost or (self.token is not None and self.token != token)
        fresh = self.scorer is None or self.last is None or not 0 < t - self.last <= G
        if fresh:
            self.scorer = _rt_mod.Session(None, self.view, _rt_mod.ROOT / 'quality_weights.json', True, 'shared')
            self.sid = 0
        self.last = t
        self.token = token
        self.lost = False
        if gap:
            self.downgrade_until = t + .6
        events = self.scorer.score(t, pose, self.sid)
        return [self.tag(e, t) for e in events]

    _rt_mod.Feedback.update = _up_stable

if os.environ.get("R6_DROP") == "1":
    # tolerate short mid-squat pose dropouts: hold accumulated rows instead of finishing an interrupted event at once
    import math as _math
    import lean.lean_stream as _ls
    _DROP_S = float(os.environ.get("R6_DROP_S", "0.35"))

    def _push_drop(self, t, pose, track_id):
        t = float(t)
        if not _math.isfinite(t): raise ValueError("timestamp must be finite")
        if self.view not in ("side", "diagonal") or track_id is None:
            self.reset(); return
        if self.track != track_id or self.prev is not None and (t <= self.prev or t - self.prev > .55):
            self.reset(); self.track = track_id
        x = _ls.describe(pose)
        if x is None:
            if self.mode == "gap" and len(self.rows) >= 3 and max(r[2] for r in self.rows) > 37:
                if getattr(self, 'drop', None) is None:
                    self.drop = t
                if t - self.drop < _DROP_S:
                    return
                rows = self.rows; self.rows = []; self.drop = None; self.lock = True
                if t - self.last >= .72:
                    return self.finish(t, rows, True)
            return
        self.drop = None
        self.prev = t
        if x[0] < 18 and x[3] > 145 and x[1] < 26 and x[10] > 0:
            self.ref = (self.ref + [x])[-10:]
        signal = x[0] if self.mode == "thigh" else .50 * x[0] + .30 * (180. - x[3]) + .20 * x[1]
        if self.lock:
            if signal < 24: self.lock = False
            return
        if not self.rows and signal < 19: return
        self.rows.append((t, x, signal))
        if t - self.rows[0][0] > 6:
            self.reset(); return
        top = max(r[2] for r in self.rows)
        if signal > max(12, top - 14): return
        rows = self.rows
        self.rows = []
        self.lock = signal > 24
        if top < 27 or len(rows) < 3 or t - self.last < .72: return
        return self.finish(t, rows, False)

    _ls.LeanStream.push = _push_drop

if os.environ.get("R6_QDBG") == "1":
    import quality_live as _ql
    _QDBG = open(os.environ.get("R6_QDBG_OUT", LAB + "/../qdbg.log"), "w", encoding="utf-8")

    def _qpush(self, t, p, num):
        pre = "phase=%s rows=%d top=%s armed=%s" % (self.detector.phase, len(self.detector.rows), getattr(self.detector, 'top', None), getattr(self.detector, 'armed', None))
        if self.id != num or (self.previous is not None and not 0 < t - self.previous <= .55):
            _QDBG.write("t=%.2f RESET id %s->%s prev_gap=%s pending=%s %s\n" % (t, self.id, num, None if self.previous is None else round(t - self.previous, 2), bool(self.pending), pre))
            self.pending = None; self.history = []; self.detector.reset()
        self.previous = t; self.id = num
        e = self.detector.push(t, p, num)
        x = _ql.frame(p)
        result = None
        if self.pending:
            event, top = self.pending
            if e or t - event['bottom_s'] >= 1.55 or (top and x is not None and x[0] > min(a[0] for a in top) + 12):
                result = self.finish(t)
                _QDBG.write("t=%.2f FINISH bottom=%s from_pending=%.2f -> %s\n" % (t, None if result is None else round(result['bottom_s'], 2), event['bottom_s'], 'EVENT' if result else 'dropped'))
            elif x is not None: top.append(x)
        if e:
            self.pending = (e, [] if x is None else [x])
            _QDBG.write("t=%.2f SQEVENT bottom=%.2f q=%.2f %s\n" % (t, e['bottom_s'], e['quality'], pre))
        elif not self.pending:
            _QDBG.write("t=%.2f push x=%s %s\n" % (t, None if x is None else round(x[0], 1), pre))
        _QDBG.flush()
        return result

    _ql.Quality.push = _qpush

if os.environ.get("R6_RESAMP") == "1":
    # rate-invariant scoring: resample LeanStream rows onto a 1/7.5 s grid anchored at the 15 Hz peak, then encode
    import lean.lean_stream as _lsr
    _orig_enc_r = _lsr.encode
    _GR = 1. / 7.5

    def _enc_resamp(rows, standing, mode):
        if not rows:
            return _orig_enc_r(rows, standing, mode)
        k = max(range(len(rows)), key=lambda j: rows[j][2])
        tp = rows[k][0]
        k0 = int((rows[0][0] - tp) / _GR) - 1
        k1 = int((rows[-1][0] - tp) / _GR) + 1
        out = []
        for m in range(k0, k1 + 1):
            tt = tp + m * _GR
            j = min(range(len(rows)), key=lambda j: abs(rows[j][0] - tt))
            if abs(rows[j][0] - tt) <= 0.45 / 7.5:
                if not out or out[-1] is not rows[j]:
                    out.append(rows[j])
        if len(out) >= 3:
            rows = out
        return _orig_enc_r(rows, standing, mode)

    _lsr.encode = _enc_resamp

if os.environ.get("R6_SCORE75") == "1":
    # keep 15 Hz tracking/phase sampling, but feed scorer streams on a ~7.5 Hz grid (original calibration operating point)
    import runtime as _rt75
    _orig_up75 = _rt75.Feedback.update
    _SP = float(os.environ.get("R6_SCORE75_S", "0.115"))

    def _up75(self, t, pose, token, unsafe=False):
        if (pose is not None and self.last is not None and not self.lost
                and (self.token is None or self.token == token) and 0 <= t - self.last < _SP):
            return []
        return _orig_up75(self, t, pose, token, unsafe)

    _rt75.Feedback.update = _up75

if os.environ.get("R6_PRIMARY") in ("weak", "local", "group"):
    import group as _grp
    _PRI = os.environ["R6_PRIMARY"]
    _OrigGrouped = _grp.Grouped

    def _G2(view, method, _o=_OrigGrouped, _p=_PRI):
        return _o(view, _p if method == 'base' else method)

    _grp.Grouped = _G2

video, view, px, py, report = sys.argv[1:6]
sys.argv = ["monitor.py", "--video", video, "--view", view, "--point", px, py, "--report", report]
runpy.run_path(LAB + "/focus/monitor.py", run_name="__main__")
