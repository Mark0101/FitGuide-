"""Shared live/video rule coach. Results are observations, never clinical scores.

One instance per Motion. All thresholds are prototype references. A complete
visible cycle is required before clearing a check; missing data never passes it.
"""
from __future__ import annotations

import math
from collections import Counter
from .coach_config import RULES

VERSION = "pose-rules-1.2"
NOTICE = ("规则试用版：只查幅度、下放速度、双臂同步和上身倾斜，阈值还没用真人视频标定过；"
          "没提示不代表动作全对。")
RANGE_ADVICE = {
    "squat": "再往下蹲一点，蹲到大腿接近水平",
    "deadlift": "站直一点，髋部完全伸开再停一下",
    "bench_press": "再往下放一点，肘部弯到接近 90°",
    "dumbbell_lateral_raise": "手臂再抬高一点，抬到与肩同高",
    "pull_up": "再往上拉一点，肘部弯到接近 90°",
}
TITLES = {"range": "幅度差一点", "tempo": "放得太快了", "arms": "两边不同步", "torso": "上身晃了"}
ADVICE = {"tempo": "慢一点放下来，数两秒再到底",
          "arms": "两边一起用力，别一只手快一只手慢",
          "torso": "先稳住上身，再做动作"}
PRIORITY = ("torso", "arms", "range", "tempo")
PHASE_NAMES = {
    "squat": {"eccentric": "控制下蹲", "concentric": "起身站立"},
    "deadlift": {"eccentric": "下放还原", "concentric": "伸髋站起"},
    "bench_press": {"eccentric": "控制下放", "concentric": "向上推起"},
    "dumbbell_lateral_raise": {"eccentric": "控制回落", "concentric": "向两侧抬臂"},
    "pull_up": {"eccentric": "控制下放", "concentric": "向上拉起"},
}


class RealtimeCoach:
    def __init__(self, exercise, config):
        self.exercise, self.config = exercise, config
        self.sign = 1 if config["reverse"] else -1
        self.span = abs(config["turn"] - config["start"])
        # "Home" is judged on the smoothed angle, which only approaches the
        # start angle asymptotically and never crosses it. A real person stands
        # back at the start angle instead of overshooting it, so a zero
        # tolerance never closes a cycle. Allow a small band instead.
        self.tol = max(1.5, .04*self.span)
        # Entering an attempt must not depend on a fixed degree count: a half
        # squat only travels ~6 degrees on some joints.
        self.entry = max(4.5, .11*self.span)
        # Depth is judged on the raw angle. The filter lags in proportion to
        # speed, so a smooth value systematically understates how deep a fast,
        # correct rep actually went.
        self.range_slack = max(3.0, .06*self.span)
        self.attempts, self.events = [], []
        self.active_issues = {}
        self.last_voice = -100.
        self.code_voice = {}
        self.total = self.visible = 0
        self.last_t = None
        self.last_valid = None
        self.smooth = None
        self.pending = None
        self.home_at = None
        self.armed = False
        self.baseline_torso = None
        self.holds = {}
        self.ready_since = None
        self.phase = "waiting"
        self.progress = 0.

    def interrupt(self, t, reason="画面变化或关键点中断"):
        if self.pending:
            self._finish(t, complete=False, reason=reason)
        self.smooth = None
        self.last_valid = None
        self.home_at = None
        self.armed = False
        self.baseline_torso = None
        self.holds.clear()
        self.active_issues.clear()
        self.phase, self.progress = "waiting", 0.

    def _issue(self, code, t, value, extra=None):
        issue = {"code": code, "title": TITLES[code], "text": RANGE_ADVICE[self.exercise] if code == "range" else ADVICE[code],
                 "timestamp": round(t, 3), "value": round(value, 2), "severity": "review"}
        if extra:
            issue.update(extra)
        self.active_issues[code] = (t, issue)
        if self.pending and code not in self.pending["issues"]:
            self.pending["issues"][code] = issue
            self.events.append({**issue, "attempt": len(self.attempts)+1})
        return issue

    def _hold_issue(self, code, bad, t, value, duration=.45):
        if not bad:
            self.holds.pop(code, None)
            return
        self.holds.setdefault(code, t)
        if t-self.holds[code] >= duration:
            self._issue(code, t, value)

    def _finish(self, t, complete, reason=""):
        p = self.pending
        if not p:
            return
        coverage = p["valid"] / max(1, p["frames"])
        assessable = complete and coverage >= RULES.coverage and p["valid"] >= 5 and p["max_gap"] <= RULES.assessment_gap
        tempo_assessable = False
        return_start = p["return_start"] if p["return_start"] is not None else p["peak_at"]
        if assessable:
            if p["raw_peak"] < self.span-self.range_slack:
                self._issue("range", p["peak_at"], p["raw_peak_angle"], {"reference_angle": self.config["turn"]})
            eccentric = (p["peak_at"]-p["start"] if self.exercise in {"squat", "bench_press"}
                         else t-return_start)
            eccentric_frames = p["peak_frame"] if self.exercise in {"squat", "bench_press"} else p["valid"]-p["return_frame"]
            # A rep that never travelled far enough has no meaningful speed;
            # reporting "too fast" on top of "not deep enough" only adds noise.
            tempo_assessable = (eccentric_frames >= 3 and p["max_gap"] <= RULES.tempo_gap
                                and "range" not in p["issues"])
            if eccentric < RULES.fast_lowering_seconds and tempo_assessable:
                self._issue("tempo", t, eccentric)
        else:
            eccentric = None
        checks = [{"code": "range", "status": "uncertain" if not assessable else "review" if "range" in p["issues"] else "not_triggered"},
                  {"code": "tempo", "status": "uncertain" if not tempo_assessable else "review" if "tempo" in p["issues"] else "not_triggered"}]
        if self.exercise in {"bench_press", "dumbbell_lateral_raise", "pull_up"}:
            checks.append({"code": "arms", "status": "review" if "arms" in p["issues"] else
                           "not_triggered" if assessable and p["arm_visible"] >= max(3, p["valid"]*.6) else "uncertain"})
        if self.exercise in {"dumbbell_lateral_raise", "pull_up"}:
            checks.append({"code": "torso", "status": "review" if "torso" in p["issues"] else
                           "not_triggered" if assessable and p["torso_visible"] >= max(3, p["valid"]*.6) else "uncertain"})
        outgoing = max(0., p["peak_at"]-p["start"])
        returning = max(0., t-return_start)
        concentric = returning if self.exercise in {"squat", "bench_press"} else outgoing
        status = "uncertain" if not assessable else "review" if p["issues"] else "not_triggered"
        self.attempts.append({"index": len(self.attempts)+1, "start_seconds": round(p["start"], 3),
            "peak_seconds": round(p["peak_at"], 3), "end_seconds": round(t, 3),
            "duration_seconds": round(max(0, t-p["start"]), 2), "complete": complete,
            "status": status, "label": "无法完整评价" if status == "uncertain" else "有项目需复核" if status == "review" else "本次未触发已检查规则",
            "reason": reason or ("有效关键点不足" if not assessable else ""),
            "pose_coverage": round(coverage, 3), "peak_angle": round(p["raw_peak_angle"], 1),
            "reference_angle": self.config["turn"], "eccentric_seconds": round(eccentric, 2) if eccentric is not None else None,
            "concentric_seconds": round(concentric, 2) if assessable else None,
            "turn_hold_seconds": round(max(0., return_start-p["peak_at"]), 2) if assessable else None,
            "eccentric_label": PHASE_NAMES[self.exercise]["eccentric"],
            "concentric_label": PHASE_NAMES[self.exercise]["concentric"],
            "checks": checks, "issues": list(p["issues"].values())})
        self.pending = None
        self.holds.clear()

    def update(self, value, t, confidence=1., delta=None, torso=None, frontal=None):
        if self.last_t is not None and t <= self.last_t:
            return self.payload(t, "waiting", "等待新的画面")
        gap = self.last_t is not None and t-self.last_t > RULES.gap_seconds
        self.last_t = t
        self.total += 1
        if gap:
            self.interrupt(t, "帧间隔过长，无法判断这一段动作")
        if value is None or not math.isfinite(value) or confidence < RULES.visibility:
            if self.pending:
                self.pending["frames"] += 1
            if self.last_valid is not None and t-self.last_valid > RULES.gap_seconds:
                self.interrupt(t, "关键关节持续遮挡")
            self.active_issues.clear()
            self.holds.clear()
            return self.payload(t, "unobservable", "所需关节未完整可见，暂缓纠正")
        self.visible += 1
        dt = .15 if self.last_valid is None else max(.001, t-self.last_valid)
        self.last_valid = t
        alpha = 1-math.exp(-dt/RULES.smoothing_seconds)
        self.smooth = value if self.smooth is None else self.smooth+alpha*(value-self.smooth)
        progress = self.sign*(self.smooth-self.config["start"])
        raw = self.sign*(value-self.config["start"])
        self.progress = max(0., min(1., progress/self.span))
        home = progress <= self.tol
        if self.pending:
            p = self.pending
            p["frames"] += 1
            p["valid"] += 1
            p["max_gap"] = max(p["max_gap"], dt)
            if raw > p["raw_peak"]:
                p.update(raw_peak=raw, raw_peak_angle=value)
            if progress > p["peak"]:
                p.update(peak=progress, peak_angle=self.smooth, returning=False, return_start=None)
                # Tiny filter convergence during a hold must not move the
                # phase boundary forward on every frame.
                if progress-p["peak_anchor"] >= 1.5:
                    p.update(peak_anchor=progress, peak_at=t, peak_frame=p["valid"])
                if p["raw_peak"] >= self.span-self.range_slack and "range" in p["issues"]:
                    p["issues"].pop("range")
                    self.active_issues.pop("range", None)
                    self.events = [e for e in self.events if not (e["code"] == "range" and e["attempt"] == len(self.attempts)+1)]
            if self.exercise in {"bench_press", "dumbbell_lateral_raise", "pull_up"} and delta is not None:
                p["arm_visible"] += 1
                self._hold_issue("arms", delta >= RULES.arm_difference, t, delta, RULES.arm_hold_seconds)
            else:
                self.holds.pop("arms", None)
                self.active_issues.pop("arms", None)
            if (self.exercise in {"dumbbell_lateral_raise", "pull_up"} and torso is not None and
                    self.baseline_torso is not None and frontal is not None and frontal >= .7):
                p["torso_visible"] += 1
                self._hold_issue("torso", torso-self.baseline_torso >= RULES.torso_change, t, torso-self.baseline_torso, RULES.torso_hold_seconds)
            else:
                self.holds.pop("torso", None)
                self.active_issues.pop("torso", None)
            if p["return_start"] is None and p["peak"]-progress > 2:
                p["return_start"], p["return_frame"] = p["last_sample"], p["valid"]-1
            p["last_sample"] = t
            # A sustained reversal permits a shallow attempt to be reviewed live.
            if p["peak"]-progress > 7 and p["raw_peak"] < self.span-self.range_slack and t-p["peak_at"] >= .18:
                self._issue("range", t, p["raw_peak_angle"], {"reference_angle": self.config["turn"]})
            if p["peak"]-progress > 7 and t-p["peak_at"] >= .18:
                p["returning"] = True
            outgoing_phase = "eccentric" if self.exercise in {"squat", "bench_press"} else "concentric"
            self.phase = ("concentric" if outgoing_phase == "eccentric" else "eccentric") if p["returning"] else outgoing_phase
            if not p["returning"] and p["raw_peak"] >= self.span-self.range_slack and t-p["peak_at"] >= .25:
                self.phase = "turn"
            if home:
                self.home_at = t if self.home_at is None else self.home_at
                if t-self.home_at >= .15-1e-9 and t-p["start"] >= .5:
                    self._finish(self.home_at, complete=True)
                    self.armed = True
                    self.phase = "ready"
            elif progress > 2*self.tol:
                # Only a real departure from the start pose resets the dwell
                # timer; jitter inside the band must not cost a counted rep.
                self.home_at = None
            if self.pending and t-p["start"] > 15:
                self.interrupt(t, "动作持续超过 15 秒，请核对动作选择与起始姿势")
        elif home:
            self.phase = "ready" if self.armed else "waiting"
            self.home_at = t if self.home_at is None else self.home_at
            if t-self.home_at >= .18:
                self.armed = True
                self.phase = "ready"
                if torso is not None:
                    self.baseline_torso = torso if self.baseline_torso is None else .8*self.baseline_torso+.2*torso
        elif self.armed and progress > self.entry:
            self.pending = {"start": max(0., t-min(dt, .2)), "peak": progress, "peak_anchor": progress, "peak_angle": self.smooth,
                "raw_peak": raw, "raw_peak_angle": value,
                "peak_at": t, "peak_frame": 1, "valid": 1, "frames": 1, "arm_visible": 0, "torso_visible": 0,
                "returning": False, "return_start": None, "return_frame": 1, "last_sample": t, "issues": {}, "max_gap": dt}
            self.phase = "eccentric" if self.exercise in {"squat", "bench_press"} else "concentric"
            self.home_at = None
            self.armed = False
            self.active_issues.clear()
        status = "attention" if any(t-at <= 2.5 for at, _ in self.active_issues.values()) else "observing" if self.pending else "ready" if self.armed else "waiting"
        text = "请按提示调整下一次动作" if status == "attention" else "正在检查动作" if self.pending else "起始姿势已确认" if self.armed else "先回到所选动作的起始姿势"
        return self.payload(t, status, text)

    def payload(self, t, status, text):
        issues = sorted([v for at, v in self.active_issues.values() if t-at <= 2.5], key=lambda i: PRIORITY.index(i["code"]))
        if status == "unobservable":
            issues = []
        result = {"version": VERSION, "status": status, "message": text, "issues": issues,
                  "angle": round(self.smooth, 1) if self.smooth is not None and status != "unobservable" else None,
                  "reference_angle": self.config["turn"], "attempts_completed": sum(a["complete"] for a in self.attempts),
                  "attempts_assessed": sum(a["complete"] and a["status"] != "uncertain" for a in self.attempts),
                  "phase": "unobservable" if status == "unobservable" else self.phase,
                  "phase_label": "等待关键点" if status == "unobservable" else
                    {"waiting": "确认起始姿势", "ready": "准备就绪", "turn": "转折位置", **PHASE_NAMES[self.exercise]}[self.phase],
                  "progress": round(self.progress, 3) if status != "unobservable" else None,
                  "current_attempt": len(self.attempts)+1 if self.pending else None,
                  "calibrated": False}
        for issue in issues:
            code = issue["code"]
            if code in {"range", "tempo", "arms"} and t-self.last_voice >= 4 and t-self.code_voice.get(code, -100) >= 6:
                self.last_voice = t
                self.code_voice[code] = t
                result["cue"] = {"code": code, "text": issue["text"]}
                break
        return result

    def summary(self):
        counts = Counter(e["code"] for e in self.events)
        findings = [{"code": c, "title": TITLES[c], "advice": RANGE_ADVICE[self.exercise] if c == "range" else ADVICE[c],
                     "status": "error_detected", "timestamps": [e["timestamp"] for e in self.events if e["code"] == c],
                     "evidence_count": n} for c, n in counts.items()]
        focus = (max(counts, key=lambda code: (counts[code], -PRIORITY.index(code))) if counts else None)
        next_focus = ({"code": focus, "title": TITLES[focus], "text": RANGE_ADVICE[self.exercise] if focus == "range" else ADVICE[focus],
                       "evidence_count": counts[focus]} if focus else
                      {"code": "visibility", "title": "先录到完整往返", "text": "保持所需关节入镜，从起始位开始并还原，再查看逐次复盘。", "evidence_count": 0}
                      if not self.attempts or any(a["status"] == "uncertain" for a in self.attempts) else
                      {"code": "continue", "title": "保持当前可控节奏", "text": "已检查规则未触发提示。下一组继续对照示范，复核尚未覆盖的动作细节。", "evidence_count": 0})
        return {"provider": "local-pose-rules", "model_version": VERSION, "calibrated": False, "next_focus": next_focus,
                "notice": NOTICE, "attempts": self.attempts.copy(), "findings": findings, "events": self.events.copy(),
                "frames_analyzed": self.total, "pose_coverage": round(self.visible/max(1, self.total), 3),
                "complete_attempts": sum(a["complete"] for a in self.attempts),
                "assessed_attempts": sum(a["complete"] and a["status"] != "uncertain" for a in self.attempts),
                "review_attempts": sum(a["status"] == "review" for a in self.attempts),
                "uncertain_attempts": sum(a["status"] == "uncertain" for a in self.attempts)}
