"""Real-time form coach: phase-aware checkpoints + windowed violation detectors.

One call per analysed frame. Pure stdlib (math only) so it fits the 145 ms frame
budget next to MediaPipe and can be unit-tested without the pose model.

Integration inside backend/pose_engine.py::

    from .form_engine import FormCoach, load_spec
    self.coach = FormCoach(load_spec("squat"))

    # inside analyze(), right after extract_measurement(...)
    payload["form"] = coach.update(world, visibility, frontal, timestamp,
                                   rep_index=motion.repetitions)

Design notes
------------
* Phase comes from the primary joint angle, so the coach never fights the
  existing rep counter; ``rep_index`` is used for labelling only.
* Two families of checks:
    - ``at`` in {"bottom", "lockout"} -> scored once per rep at that checkpoint.
      "bottom" fires either on reaching ``bottom_phase`` or on the first reversal
      of the angle curve, so a half-squat is still judged (that is exactly the
      case a coach must not miss).
    - ``at`` == "any" -> a metric condition that must persist for ``window``
      frames with ``min_hits`` hits before it becomes an issue.
* Feedback arbitration: severity -> priority, per-code cooldown, one voice cue
  per rep, global voice gap. The user hears at most one correction at a time.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

MIN_VIS = 0.55
SPEC_DIR = Path(__file__).resolve().parent / "form_specs"

SIDE = {
    "left": dict(shoulder=11, hip=23, knee=25, ankle=27, heel=29, toe=31),
    "right": dict(shoulder=12, hip=24, knee=26, ankle=28, heel=30, toe=32),
}

PHASE_NAMES = ((0.08, "准备姿势"), (0.35, "下蹲"), (0.80, "接近底部"), (1.01, "底部"))
SEVERITY_SCORE = {"critical": 3, "warn": 2, "info": 1}
SEVERITY_PENALTY = {"critical": 22, "warn": 12, "info": 6}


def load_spec(exercise: str) -> dict:
    with (SPEC_DIR / f"{exercise}.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def _clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _p(world, index):
    return (float(world[index][0]), float(world[index][1]), float(world[index][2]))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2)


def angle(a, b, c):
    """Interior angle at ``b`` in degrees, or None when degenerate."""
    u, v = _sub(a, b), _sub(c, b)
    nu, nv = _norm(u), _norm(v)
    if nu < 1e-7 or nv < 1e-7:
        return None
    cos = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def _lean_from_vertical(a, b):
    """Tilt of vector a->b away from the vertical axis, in degrees."""
    d = _sub(b, a)
    plan = math.hypot(d[0], d[2])
    return math.degrees(math.atan2(plan, abs(d[1]))) if (plan or d[1]) else 0.0


class FormCoach:
    """Stateful per-session form judge. One instance per live session."""

    def __init__(self, spec, min_vis=MIN_VIS, ema_tau=0.12, voice_gap=2.2, issue_ttl=1.6):
        self.spec = spec
        self.checks = spec.get("checks", {})
        self.min_vis = min_vis
        self.ema_tau = ema_tau
        self.voice_gap = voice_gap
        self.issue_ttl = issue_ttl
        self.top_angle = float(spec["primary"]["top"])
        self.bottom_angle = float(spec["primary"]["bottom"])
        self.bottom_phase = float(spec["primary"].get("bottom_phase", 0.9))
        self.lockout_phase = float(spec["primary"].get("lockout_phase", 0.08))
        # Someone who never fully straightens the knees (a very common standing
        # posture) would otherwise hold the rep open forever and score nothing,
        # while the rep counter has already counted it. Settle for a dwell
        # below ``finalize_phase`` instead of waiting for a perfect lockout.
        self.finalize_phase = float(spec["primary"].get("finalize_phase", 0.25))
        self.finalize_dwell = float(spec["primary"].get("finalize_dwell", 0.35))
        self.max_rep_seconds = float(spec["primary"].get("max_rep_seconds", 8.0))
        self.finalize_angle = self.top_angle - self.finalize_phase * (self.top_angle - self.bottom_angle)
        self._reset_state()

    def _reset_state(self):
        self._angle = None
        self._last_t = None
        self.phase = 0.0
        self.prev_phase = 0.0
        self.peak_phase = 0.0
        self.rep_checks = {}
        self.rep_bad = {}
        self.rep_frames = 0
        self.rep_started = None
        self.bottom_at = None
        self.bottom_done = False
        self.settle_angle = None
        self.settle_at = None
        self.rep_index = 0
        self.last_rep = None
        self.finished = False
        self.windows = {code: deque(maxlen=int(c.get("window", 6)))
                        for code, c in self.checks.items() if c.get("at") == "any"}
        self.fired_at = {}
        self.voiced = set()
        self.active = {}
        self.last_voice_at = -1e9

    def reset(self):
        self._reset_state()

    # ---------------------------------------------------------------- public
    def update(self, world, visibility, frontal, t, rep_index=None):
        """Judge one frame.

        world      : 33x3 world landmarks (numpy array or list of triples)
        visibility : 33 image-plane confidences (0..1)
        frontal    : 0..1, 1 == facing the camera; None when unknown
        rep_index  : caller's rep counter, used for labelling only
        """
        if rep_index is not None and rep_index > self.rep_index:
            self.rep_index = rep_index
        self.finished = False

        if world is None or len(world) < 33:
            return self._payload(None, [], score=None,
                                 pose_hint="走到画面中间，保持全身入镜")

        metrics, seen = self._metrics(world, visibility)
        hint = self._pose_hint(metrics, seen, frontal, visibility)
        if "primary" not in metrics:
            return self._payload(None, [], score=None, pose_hint=hint)

        self._tick(metrics["primary"], t)
        issues = self._checkpoints(metrics, t) + self._continuous(metrics, t, frontal)
        issues.sort(key=lambda i: (i["priority"], -i["severity_score"]))
        self._decay(t)

        score = self.last_rep["score"] if (self.finished and self.last_rep["score"] is not None) else self._live_score()
        payload = self._payload(
            self.phase, issues,
            score=score,
            metrics={k: round(v, 2) for k, v in metrics.items() if isinstance(v, float)},
            phase_name=self._phase_name(),
            view=self._view(frontal),
            pose_hint=hint,
        )
        voice = self._voice(t)
        if voice:
            payload["cue"] = voice
        if self.finished:
            payload["rep"] = self.last_rep
        return payload

    # --------------------------------------------------------------- metrics
    def _metrics(self, world, visibility):
        seen = {}
        m = {}
        knee, hip_ang, torso, travel, heel, valgus, depth = [], [], [], [], [], [], []

        for side, idx in SIDE.items():
            chain = (idx["hip"], idx["knee"], idx["ankle"])
            if min(float(visibility[i]) for i in chain) < self.min_vis:
                seen[side] = False
                continue
            seen[side] = True
            p_hip, p_knee, p_ankle = (_p(world, idx[k]) for k in ("hip", "knee", "ankle"))
            k = angle(p_hip, p_knee, p_ankle)
            if k is not None:
                knee.append(k)
            if min(float(visibility[i]) for i in (idx["shoulder"], idx["hip"], idx["knee"])) >= self.min_vis:
                h = angle(_p(world, idx["shoulder"]), p_hip, p_knee)
                if h is not None:
                    hip_ang.append(h)
                torso.append(_lean_from_vertical(_p(world, idx["shoulder"]), p_hip))
            if min(float(visibility[i]) for i in (idx["knee"], idx["ankle"], idx["heel"], idx["toe"])) >= self.min_vis:
                p_heel, p_toe = _p(world, idx["heel"]), _p(world, idx["toe"])
                travel.append(p_knee[0] - p_ankle[0])
                heel.append(p_toe[1] - p_heel[1])
                valgus.append(abs(p_ankle[0]) - abs(p_knee[0]))
                depth.append(p_hip[1] - p_knee[1])

        shoulders = [_p(world, SIDE[s]["shoulder"]) for s in SIDE if seen.get(s)]
        hips = [_p(world, SIDE[s]["hip"]) for s in SIDE if seen.get(s)]
        if not shoulders or not hips or not knee:
            return m, seen

        top = _mid(shoulders[0], shoulders[1]) if len(shoulders) > 1 else shoulders[0]
        base = _mid(hips[0], hips[1]) if len(hips) > 1 else hips[0]
        scale = _norm(_sub(top, base))
        if not 0.1 < scale < 1.2:
            scale = max(0.2, _norm(_sub(hips[0], _p(world, SIDE["left"]["knee"]))))

        m["primary"] = sum(knee) / len(knee)
        m["knee_angle"] = m["primary"]
        m["rom"] = max(0.0, self.top_angle - m["primary"])
        if hip_ang:
            m["hip_angle"] = sum(hip_ang) / len(hip_ang)
        if torso:
            m["torso_incline"] = sum(torso) / len(torso)
        if travel:
            m["knee_travel"] = max(travel) / scale
            m["heel_lift"] = max(heel) / scale
            m["valgus"] = max(valgus) / scale
            m["depth_ratio"] = max(depth) / scale
        if len(knee) == 2:
            m["asymmetry"] = abs(knee[0] - knee[1])
        return m, seen

    # ----------------------------------------------------------------- phase
    def _tick(self, primary, t):
        dt = 0.2 if self._last_t is None else max(1e-3, t - self._last_t)
        self._last_t = t
        alpha = 1 - math.exp(-dt / self.ema_tau)
        self._angle = primary if self._angle is None else self._angle + alpha * (primary - self._angle)
        self.prev_phase = self.phase
        span = max(1e-6, self.top_angle - self.bottom_angle)
        self.phase = _clamp((self.top_angle - self._angle) / span)
        self.peak_phase = max(self.peak_phase, self.phase)
        if self.rep_started is None and self.phase > 0.10:
            self.rep_started = t

    def _phase_name(self):
        for limit, name in PHASE_NAMES:
            if self.phase < limit:
                return name
        return "底部"

    @staticmethod
    def _view(frontal):
        if frontal is None:
            return None
        return "正向" if frontal >= 0.83 else "斜向" if frontal >= 0.5 else "侧向"

    def _pose_hint(self, metrics, seen, frontal, visibility=None):
        need = self.spec.get("required_view", "side")
        if not any(seen.values()):
            torso_conf = 1.0
            if visibility is not None:
                torso_conf = min(float(visibility[i]) for i in (11, 12, 23, 24))
            if torso_conf >= self.min_vis:
                return "膝盖或脚踝被遮挡：退后一点或换个角度，别让器械挡住"
            return "后退半步，让髋、膝、踝都在画面里"
        if "primary" not in metrics:
            return "关键关节被遮挡：侧身站好，别让器械挡住膝盖"
        if need == "side" and frontal is not None and frontal >= 0.72:
            return "请侧身对镜头，正面看不出下蹲深度"
        if need == "front" and frontal is not None and frontal < 0.5:
            return "请正对镜头，侧面看不出膝盖是否内扣"
        return None

    # ----------------------------------------------------------- checkpoints
    def _checkpoints(self, metrics, t):
        out = []
        reversal = self.phase < self.prev_phase - 0.02 and self.peak_phase >= 0.10
        deep = self.phase >= self.bottom_phase

        if not self.bottom_done and (deep or reversal):
            self.bottom_done = True
            self.bottom_at = t
            self.settle_angle = self.settle_at = None
            out += self._eval("bottom", metrics)

        if not self.bottom_done:
            return out

        since_bottom = t - (self.bottom_at or t)
        if self.phase <= self.lockout_phase and since_bottom > 0.15:
            out += self._eval("lockout", metrics)
            self._finalize(t)
        elif since_bottom > self.max_rep_seconds:
            # The person stalled, walked out or turned away. Score what was
            # observed instead of dropping the rep on the floor.
            self._finalize(t)
        elif metrics["primary"] >= self.finalize_angle:
            # Stood up without locking out. The settle test runs on the raw
            # angle: the smoothed phase keeps creeping for half a second after
            # the body has already stopped, which would postpone the verdict
            # past the pause the person actually takes between reps.
            raw = metrics["primary"]
            if self.settle_angle is None or raw > self.settle_angle + 1.0:
                self.settle_angle, self.settle_at = raw, t
            elif t - self.settle_at >= self.finalize_dwell:
                out += self._eval("lockout", metrics)
                self._finalize(t)
        else:
            self.settle_angle = self.settle_at = None
        return out

    def _eval(self, stage, metrics):
        out = []
        for code, chk in self.checks.items():
            if chk.get("at") != stage:
                continue
            s = self._score(chk, metrics.get(chk["metric"]))
            if s is None:
                continue
            self.rep_checks[code] = min(self.rep_checks.get(code, 1.0), s)
            if s < 0.55:
                out.append(self._issue(code, chk, metrics.get(chk["metric"])))
        return out

    def _continuous(self, metrics, t, frontal):
        out = []
        self.rep_frames += 1
        for code, chk in self.checks.items():
            if chk.get("at") != "any":
                continue
            window = self.windows[code]
            # A check that cannot be evaluated right now (wrong camera view, or
            # the phase where it does not apply) must not keep the verdicts it
            # collected earlier, or turning back to the camera re-fires an
            # issue on the very first frame.
            if chk.get("view") == "front" and (frontal is None or frontal < 0.62):
                window.clear()
                continue
            if chk.get("view") == "side" and frontal is not None and frontal >= 0.72:
                window.clear()
                continue
            if chk.get("min_phase") is not None and self.phase < chk["min_phase"]:
                window.clear()
                continue
            s = self._score(chk, metrics.get(chk["metric"]))
            bad = s is not None and s < 0.6
            window.append(bad)
            if bad:
                self.rep_bad[code] = self.rep_bad.get(code, 0) + 1
            if sum(1 for b in window if b) >= int(chk.get("min_hits", max(2, window.maxlen - 1))):
                out.append(self._issue(code, chk, metrics.get(chk["metric"])))
        return out

    # --------------------------------------------------------------- scoring
    @staticmethod
    def _score(chk, value):
        if value is None:
            return None
        direction = chk.get("dir", "gte")
        if direction in ("gte", "lte"):
            good, fail = float(chk["good"]), float(chk["fail"])
            if abs(good - fail) < 1e-9:
                ok = value >= good if direction == "gte" else value <= good
                return 1.0 if ok else 0.0
            s = (value - fail) / (good - fail) if direction == "gte" else (fail - value) / (fail - good)
            return _clamp(s)
        low, high = float(chk["good"][0]), float(chk["good"][1])
        soft = max(1e-6, float(chk.get("soft", 0.2)))
        if low <= value <= high:
            return 1.0
        gap = low - value if value < low else value - high
        return _clamp(1 - gap / soft)

    def _issue(self, code, chk, value):
        issue = {
            "code": code,
            "text": chk.get("text", code),
            "severity": chk.get("severity", "warn"),
            "severity_score": SEVERITY_SCORE.get(chk.get("severity", "warn"), 2),
            "priority": int(chk.get("priority", 5)),
            "metric": chk.get("metric"),
            "value": round(value, 1) if isinstance(value, float) else None,
            "voice": chk.get("voice", code),
        }
        self.active[code] = (self._last_t if self._last_t is not None else 0.0, issue)
        return issue

    def _decay(self, t):
        for code in [c for c, (at, _) in self.active.items() if t - at > self.issue_ttl]:
            del self.active[code]

    def _live_score(self):
        penalty = 0.0
        for _, issue in self.active.values():
            penalty += SEVERITY_PENALTY[issue["severity"]]
        depth = self.rep_checks.get("depth")
        if depth is not None:
            penalty += (1 - depth) * 18
        if self.phase < 0.12 and not self.active:
            penalty *= 0.4
        return int(round(_clamp(100 - penalty, 0, 100)))

    def _finalize(self, t):
        total = weight = 0.0
        scores = []
        for code, chk in self.checks.items():
            if chk.get("at") == "any":
                ratio = self.rep_bad.get(code, 0) / max(1, self.rep_frames)
                s = _clamp(1 - ratio / float(chk.get("fail_ratio", 0.35)))
            else:
                s = self.rep_checks.get(code)
            if s is None:
                continue
            w = float(chk.get("weight", 1.0))
            total += s * w
            weight += w
            scores.append(s)

        if weight:
            mean = total / weight
            score = int(round(100 * (0.65 * mean + 0.35 * min(scores))))
        else:
            score = None

        issues = [c for c, s in self.rep_checks.items() if s < 0.55]
        issues += [c for c in self.rep_bad if self.rep_bad[c] / max(1, self.rep_frames) > 0.2]
        self.last_rep = {
            "index": self.rep_index,
            "score": score,
            "level": self._level(score),
            "issues": sorted(set(issues), key=lambda c: self.checks[c].get("priority", 5)),
            "duration": round(t - self.rep_started, 2) if self.rep_started else None,
            "checks": {k: round(v, 2) for k, v in self.rep_checks.items()},
        }
        self.finished = True
        self.rep_checks, self.rep_bad, self.rep_frames = {}, {}, 0
        self.rep_started = None
        self.bottom_at = None
        self.bottom_done = False
        self.settle_angle = None
        self.settle_at = None
        self.peak_phase = 0.0
        self.voiced.clear()
        self.fired_at.clear()

    @staticmethod
    def _level(score):
        if score is None:
            return None
        return "good" if score >= 85 else "warn" if score >= 70 else "bad"

    # ----------------------------------------------------------------- voice
    def _voice(self, t):
        for issue in sorted(self.active.values(), key=lambda x: (x[1]["priority"], -x[1]["severity_score"])):
            issue = issue[1]
            code = issue["code"]
            chk = self.checks.get(code, {})
            if code in self.voiced:
                continue
            if t - self.fired_at.get(code, -1e9) < float(chk.get("cooldown", 4.0)):
                continue
            if t - self.last_voice_at < self.voice_gap:
                continue
            self.fired_at[code] = t
            self.voiced.add(code)
            self.last_voice_at = t
            return {"code": issue["voice"], "text": issue["text"]}
        return None

    def _payload(self, phase, issues, score=None, **extra):
        payload = {
            "score": score,
            "level": self._level(score),
            "issues": issues,
            "phase": round(phase, 2) if phase is not None else None,
            "active": list(self.active),
        }
        payload.update(extra)
        return payload
