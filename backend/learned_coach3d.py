"""Optional learned 3D squat coach for the live pipeline (FocusPose3D v5 core).

This is an ADD-ON to the existing rule-based coaches (``form_engine`` /
``realtime_coach``). It is off by default and never replaces them. When enabled,
it consumes the MediaPipe Full33 landmarks the backend already extracts, lifts
them to a biomechanically-constrained 3D skeleton with ``focus_bio.npz``, and
emits form-compatible observations.

Honesty contract (keep in sync with LEARNED_COACH.md):
* The vendored model is a research candidate, NOT calibrated on real users.
* The geometric checks here are the biomechanical signal (bone rigidity, joint
  limits, symmetry, foot contact) that the v5 lifter was trained to improve.
  They are observations, not clinical scores or validated error detection.
  A "no issue" result never means the movement was correct.
* The MediaPipe frontend has no real-user correction evidence in the shipped
  CFRep evaluation (all abstained). Treat every issue as a prompt to review,
  and surface ``notice`` in the UI.
"""
from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import focus3d
from .focus3d.pipeline import predict, read_npz

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "focus3d"
DEFAULT_MODEL = MODEL_DIR / "focus_bio.npz"

VERSION = "focus3d-bio-live-1.0"
NOTICE = ("学习式三维观察（研究版）：只提供骨架几何提示，未用真人视频标定；"
          "MediaPipe 前端无真人纠错证据。没提示不代表动作正确。")

# MediaPipe Full33 index -> COCO17 (same contract used to train the model).
COCO = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
FPS = 20
MIN_SCORE = 0.05
MIN_VIS = 0.55
# FocusPose3D was trained on MediaPipe landmarks scaled so the long image edge
# is ~720 px (prepare() rejects torsos shorter than 4 units). The backend hands
# us normalised [0,1] landmarks, so rescale to that pixel frame before lifting.
REF_W, REF_H = 720.0, 560.0

# Geometric reference angles (degrees), from the squat form spec. Not medical limits.
TOP_KNEE = 170.0
BOTTOM_KNEE = 95.0
KNEE_LOCKOUT = 162.0
ASYM_WARN, ASYM_FAIL = 9.0, 26.0
TORSO_WARN, TORSO_FAIL = 45.0, 72.0
# Common-error thresholds, sourced from public squat coaching guides
# (see docs/深蹲常见错误_案例与判据.md). Prototype values, NOT calibrated limits.
VALGUS_WARN = 0.06       # knee moves inward vs ankle, in torso units (front view)
HEEL_LIFT_WARN = 0.22    # toe-to-heel vertical gap, in torso units (side view)
SHALLOW_PHASE = 0.55     # peak squat phase below this = too shallow
LOCKOUT_MIN = 158.0      # knee angle at top below this = not standing fully
# View gating: frontal score >= FRONT_VIEW means "front", <= SIDE_VIEW means "side".
FRONT_VIEW, SIDE_VIEW = 0.62, 0.40

# COCO17 landmark indices (post-map): 0 nose, 5/6 shoulder L/R, 11/12 hip,
# 13/14 knee, 15/16 ankle. The lifted pose is camera-frame, hip-centred,
# torso-normalised (x=left/right, y=up/down, z=front/back).
COCO_NAMES = (
    "nose", "eye_l", "eye_r", "ear_l", "ear_r",
    "shoulder_l", "shoulder_r", "elbow_l", "elbow_r",
    "wrist_l", "wrist_r", "hip_l", "hip_r",
    "knee_l", "knee_r", "ankle_l", "ankle_r",
)
SQUAT_CLASS = "深蹲"


def _angle(a, b, c):
    u, v = a - b, c - b
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-7 or nv < 1e-7:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))


def _clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def map_full33_to_coco17(landmarks):
    """Full33 (x,y,vis) -> COCO17 (17,3) [x, y, confidence].

    ``landmarks`` is the same list the backend already builds in ``infer()``.
    Missing/low-visibility joints stay zero, matching training preprocessing.
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (33, 3):
        raise ValueError("landmarks 应为 33x3")
    out = np.zeros((17, 3), np.float32)
    for j, src in enumerate(COCO):
        x, y, v = pts[src]
        if 0.0 <= x < 1.0 and 0.0 <= y < 1.0 and MIN_SCORE <= v <= 1.0:
            # Rescale normalised coords to the training pixel frame; visibility
            # is kept as-is (the lifter applies its own 0.34 visibility gate).
            out[j] = x * REF_W, y * REF_H, v
    return out


class LearnedSquatCoach:
    """Rolling-window learned squat observer, form-payload compatible.

    Call ``update(landmarks, world, t)`` once per analysed camera frame. The
    backend samples at ~20 Hz; this object owns the sliding window and only
    re-runs the lift on its cadence. ``world`` (Full33) is reserved for future
    calibrated use; the current model is trained on image-plane COCO17.
    """

    def __init__(self, *, model=None, window_seconds=6.0, update_every=2,
                 standard=None, min_action_confidence=0.35):
        path = Path(model) if model else DEFAULT_MODEL
        self.model = read_npz(path)
        self.base_backend = "mediapipe"
        self.window = max(2, int(round(window_seconds * FPS)))
        self.update_every = max(1, int(update_every))
        self.min_action_conf = float(min_action_confidence)
        self.xy = deque()          # [17,3] frames
        self.app = deque()         # [16] torso colour placeholder (unused in single mode)
        self.frame_abs = deque()
        self.abs_start = 0
        self.updates = 0
        self.infer_ms = []
        self._result = None
        self._status = "waiting"
        self._last_issues = []
        self._last_geo = {}
        self._events = []
        self._emitted = set()
        self._standard = None
        if standard:
            self._standard = focus3d.coach.load(Path(standard))
        # Phase / rep tracking driven by the lifted knee angle.
        self._angle_ema = None
        self._phase = 0.0
        self._prev_phase = 0.0
        self._peak_phase = 0.0
        self._bottom_done = False
        self._reps = []
        self._rep_start = None

    # ------------------------------------------------------------------ public
    def reset(self):
        self.xy.clear(); self.app.clear(); self.frame_abs.clear()
        self.abs_start = 0; self.updates = 0; self._result = None
        self._angle_ema = None; self._phase = self._prev_phase = self._peak_phase = 0.0
        self._bottom_done = False; self._reps = []
        self._rep_start = None
        self._last_issues = []; self._last_geo = {}
        self._status = "waiting"

    def update(self, landmarks, world, t, view=None):
        """Consume one frame; return a form-compatible payload.

        ``view`` is the backend's frontal score (1 = facing camera, 0 = side),
        used to gate view-specific checks (valgus needs front, depth needs side).
        """
        self._view = view
        frame = map_full33_to_coco17(landmarks)
        self.xy.append(frame)
        self.app.append(np.zeros(16, np.float32))
        self.frame_abs.append(int(round(float(t) * FPS)))
        if len(self.xy) > self.window + 4:
            drop = len(self.xy) - self.window
            for _ in range(drop):
                self.xy.popleft(); self.app.popleft(); self.frame_abs.popleft()
            self.abs_start += drop
        due = (len(self.xy) <= 8) or (len(self.xy) % self.update_every == 0)
        if due and len(self.xy) >= 8:
            self._infer()
        # Per-frame geometry from the most recent lifted pose (cheap, no re-infer).
        self._last_frame = map_full33_to_coco17(landmarks)
        pose = self._latest_pose()
        geo = self._geometry(pose, self._last_frame)
        self._last_geo = geo
        if geo.get("knee_angle") is not None:
            self._phase_track(geo["knee_angle"], t)
        issues = self._issues(geo)
        self._last_issues = issues
        status = "attention" if issues else "observing" if self._result else "waiting"
        return self._payload(status, geo, issues)

    def summary(self):
        return {
            "provider": "focus3d-bio-live", "model_version": VERSION,
            "calibrated": False, "notice": NOTICE,
            "updates": self.updates,
            "inference_ms_median": round(float(np.median(self.infer_ms)), 2) if self.infer_ms else None,
            "reps": list(self._reps), "events": list(self._events),
            "action": self._action_name(),
        }

    # ----------------------------------------------------------------- private
    def _prepare(self):
        xy = np.asarray(self.xy, np.float32)       # [T,17,3]
        app = np.asarray(self.app, np.float32)     # [T,16]
        data = dict(
            xy=xy[:, None, None],
            app=app[:, None, None],
            seed_idx=np.asarray([0]),
            fps=np.asarray(FPS),
            backend=np.asarray(self.base_backend),
        )
        from .focus3d.single_subject import center_single
        return center_single(data)

    def _infer(self):
        # The lifter requires a clear first frame (>=6 joints, >=3 torso).
        # A rolling window may start on a partially-occluded frame; skip this
        # update and let the next one anchor on a good frame instead of raising.
        first = np.asarray(self.xy[0])
        torso_idx = [0, 1, 5, 6, 11, 12]  # COCO slots: nose/eyes/shoulders/hips
        if (first[..., 2] >= 0.05).sum() < 6 or (first[torso_idx, 2] >= 0.05).sum() < 3:
            return
        data = self._prepare()
        t0 = time.perf_counter()
        try:
            result = predict(data, self.model, mode="nearest")
        except (ValueError, FloatingPointError, IndexError):
            # Malformed / degenerate frame: never break the live request path.
            return
        self.infer_ms.append((time.perf_counter() - t0) * 1000.0)
        self._result = result
        self.updates += 1
        # Optional standard-based stage review.
        if self._standard is not None:
            try:
                report = focus3d.coach.review(result, self._standard)
            except Exception:
                report = None
            if report:
                for row in report.get("rows", []):
                    key = (row.get("start"), row.get("end"))
                    if key in self._emitted:
                        continue
                    if row.get("grade") not in ("轻微差异", "明显差异"):
                        continue
                    self._emitted.add(key)
                    self._events.append({
                        "grade": row["grade"], "message": row.get("message"),
                        "tip": row.get("tip"), "confidence": row.get("confidence"),
                        "stages": row.get("stages", []),
                    })
        # Action must be squat with enough confidence to trust the lift.
        act, conf = self._action()
        self._squat_ok = (act == SQUAT_CLASS and conf >= self.min_action_conf)

    def _action(self):
        if not self._result:
            return None, 0.0
        try:
            prob = self._result["window_probs"][-1]
            j = int(np.argmax(prob))
            return str(self._result["window_action"][-1]), float(prob[j])
        except Exception:
            return None, 0.0

    def _action_name(self):
        a, c = self._action()
        return a if a and c >= self.min_action_conf else "不确定"

    def _latest_pose(self):
        if not self._result:
            return None
        try:
            return np.asarray(self._result["pose"])
        except Exception:
            return None

    def _geometry(self, pose, frame=None):
        """Compute biomechanical geometry from lifted 3D pose + raw COCO17 frame.

        3D pose supplies angles / torso / depth; the 2D frame supplies valgus
        and heel cues (x = left-right, y = up-down in image space).
        """
        out = {"knee_angle": None, "asymmetry": None, "torso_incline": None,
               "depth_ratio": None, "foot_contact": None, "valgus": None,
               "heel_lift": None, "view": getattr(self, "_view", None),
               "visible": {"knee": False, "ankle": False}, "pose_valid": False}
        if pose is None or len(pose) == 0:
            return out
        p = pose[-1]
        if p.shape != (17, 3) or not np.isfinite(p).all():
            return out
        l_knee = _angle(p[11], p[13], p[15])
        r_knee = _angle(p[12], p[14], p[16])
        knees = [a for a in (l_knee, r_knee) if a is not None]
        if knees:
            out["knee_angle"] = float(sum(knees) / len(knees))
            out["pose_valid"] = True
            if l_knee is not None and r_knee is not None:
                out["asymmetry"] = abs(l_knee - r_knee)
        # Torso incline from shoulder midpoint -> hip midpoint vs vertical.
        sh = (p[5] + p[6]) / 2
        hip = (p[11] + p[12]) / 2
        d = sh - hip
        horiz = math.hypot(float(d[0]), float(d[2]))
        vert = abs(float(d[1]))
        if horiz or vert:
            out["torso_incline"] = math.degrees(math.atan2(horiz, vert))
        scale = float(np.linalg.norm(sh - hip))
        if scale > 1e-5:
            depth = max(float(p[11][1]), float(p[12][1])) - max(float(p[13][1]), float(p[14][1]))
            out["depth_ratio"] = depth / scale
        ankles = [float(p[15][1]), float(p[16][1])]
        out["foot_contact"] = min(ankles) - float(hip[1])

        # 2D-frame cues (only when that joint chain is visible and scaled).
        if frame is not None and frame.shape == (17, 3) and scale > 1e-5:
            vis = frame[:, 2]
            knee_ok = vis[13] >= 0.55 and vis[14] >= 0.55
            ankle_ok = vis[15] >= 0.55 and vis[16] >= 0.55
            out["visible"]["knee"] = bool(knee_ok)
            out["visible"]["ankle"] = bool(ankle_ok)
            # Valgus: a knee collapsing inward sits closer to the body midline
            # than its own ankle. Normalise by the 2D torso width (same units).
            if knee_ok and ankle_ok:
                mid_x = float((frame[11, 0] + frame[12, 0]) / 2)
                torso_px = float(np.linalg.norm(frame[5, :2] - frame[6, :2]))
                if torso_px < 1e-5:
                    torso_px = float(np.linalg.norm(frame[11, :2] - frame[12, :2]))
                vals = []
                if torso_px > 1e-5:
                    for k, a in ((13, 15), (14, 16)):  # (knee, ankle) per leg
                        knee_d = frame[k, 0] - mid_x
                        ankle_d = frame[a, 0] - mid_x
                        inward = abs(ankle_d) - abs(knee_d)  # >0 = knee inside ankle
                        vals.append(inward / torso_px)
                    out["valgus"] = max(vals) if vals else None
        return out

    def _phase_track(self, angle_deg, t):
        if self._angle_ema is None:
            self._angle_ema = angle_deg
        else:
            a = 1 - math.exp(-0.2 / 0.12)
            self._angle_ema += a * (angle_deg - self._angle_ema)
        span = max(1e-6, TOP_KNEE - BOTTOM_KNEE)
        self._prev_phase = self._phase
        self._phase = _clamp((TOP_KNEE - self._angle_ema) / span)
        self._peak_phase = max(self._peak_phase, self._phase)
        reversal = self._phase < self._prev_phase - 0.02 and self._peak_phase >= 0.1
        deep = self._phase >= 0.82
        if not self._bottom_done and (deep or reversal):
            self._bottom_done = True
            self._rep_start = t
        if self._bottom_done and (self._phase <= 0.08 and t - (self._rep_start or t) > 0.15):
            self._reps.append({"end": round(float(t), 2), "peak_phase": round(self._peak_phase, 2)})
            self._bottom_done = False
            self._peak_phase = 0.0

    def _issues(self, geo):
        """Map measured geometry to the common squat errors from public guides.

        Each emitted issue carries ``common_error`` + ``view_required`` so the
        UI can explain what was seen. View gating prevents a front-view frame
        from being judged on depth, or a side-view frame on knee valgus.
        """
        issues = []
        if not geo.get("pose_valid") or not getattr(self, "_squat_ok", False):
            return issues

        def add(code, title, text, value, severity="warn", common_error=None, view_required=None):
            issues.append({"code": code, "title": title, "text": text,
                           "value": round(value, 1) if isinstance(value, (int, float)) else value,
                           "severity": severity, "review": True,
                           "common_error": common_error, "view_required": view_required})

        view = geo.get("view")
        front_ok = view is not None and view >= FRONT_VIEW
        side_ok = view is None or view <= SIDE_VIEW  # unknown view still allows side cues

        # 1. Knee valgus (膝盖内扣) — needs front view + visible knee/ankle.
        valgus = geo.get("valgus")
        if front_ok and geo.get("visible", {}).get("knee") and geo.get("visible", {}).get("ankle") \
                and valgus is not None and valgus >= VALGUS_WARN:
            add("valgus", "膝盖向内扣", "膝盖对准脚尖方向，轻轻向外推，别向内夹",
                valgus, "warn", "knee_valgus", "front")

        # 2. Too shallow (只蹲四分之一) — side view, judged at the bottom.
        if side_ok and self._peak_phase >= 0.1:
            if self._peak_phase < SHALLOW_PHASE and self._phase <= 0.25 and len(self._reps) > 0:
                add("depth", "下蹲幅度偏浅", "至少蹲到大腿接近与地面平行",
                    self._peak_phase, "warn", "shallow_depth", "side")

        # 3. Torso collapse / 塌腰 (下背弓起) — side view.
        torso = geo.get("torso_incline")
        if side_ok and torso is not None and torso >= TORSO_WARN:
            add("torso", "上身过度前倾/塌腰", "收紧核心、挺胸，保持背部中立",
                torso, "warn" if torso < TORSO_FAIL else "critical", "rounding", "side")

        # 4. Not standing fully (没有完全站直) — top of a finished rep.
        knee = geo.get("knee_angle")
        if side_ok and knee is not None and knee < LOCKOUT_MIN and self._phase <= 0.08 \
                and len(self._reps) > 0:
            add("lockout", "顶部没有站直", "起身时髋部完全伸开、膝盖伸直再停一下",
                knee, "info", "incomplete_lockout", "side")

        # 5. Asymmetry (两侧不同步) — any view, both knees visible.
        asym = geo.get("asymmetry")
        if asym is not None and asym >= ASYM_WARN:
            add("symmetry", "两侧膝角不同", "两侧下蹲幅度尽量一致，注意对称发力",
                asym, "warn" if asym < ASYM_FAIL else "critical", "asymmetry", "any")

        return issues

    def _payload(self, status, geo, issues):
        issues.sort(key=lambda i: (0 if i["severity"] == "critical" else 1 if i["severity"] == "warn" else 2))
        knee = geo.get("knee_angle")
        angle = round(knee, 1) if knee is not None else None
        return {
            "version": VERSION,
            "status": status,
            "message": ("几何提示，建议复核" if issues else
                        "已接入学习式三维观察" if self._result else "等待足够的骨架帧"),
            "issues": issues[:1],
            "angle": angle,
            "reference_angle": TOP_KNEE,
            "phase": "bottom" if self._phase >= 0.8 else "descent" if self._phase >= 0.15 else "top",
            "phase_label": {0: "准备姿势", 1: "下蹲", 2: "底部"}.get(
                0 if self._phase < 0.15 else 2 if self._phase >= 0.8 else 1),
            "progress": round(self._phase, 3),
            "attempts_completed": len(self._reps),
            "attempts_assessed": 0,
            "calibrated": False,
            "learned": True,
            "action": self._action_name(),
            "notice": NOTICE,
        }
