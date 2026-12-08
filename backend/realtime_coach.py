"""Shared live/video rule coach. Results are observations, never clinical scores.

One instance per Motion. All thresholds are prototype references. A complete
visible cycle is required before clearing a check; missing data never passes it.
"""
from __future__ import annotations

import math
from collections import Counter

VERSION = "pose-rules-1.0"
NOTICE = ("规则试用版：只检查角度幅度、下放速度和可见的双臂同步/躯干变化，"
          "参考阈值尚未用标注视频验证；没提示不代表动作完全正确。")
RANGE_ADVICE = {
    "squat": "再往下蹲一点",
    "deadlift": "先站直，把髋顶出去",
    "bench_press": "再放低一点",
    "dumbbell_lateral_raise": "再往上抬一点",
    "pull_up": "再往上拉一点",
}
TITLES = {"range": "幅度差一点", "tempo": "放得太快了", "arms": "两边不同步", "torso": "上身晃了"}
ADVICE = {"tempo": "慢一点放下来",
          "arms": "两边一起用力",
          "torso": "背挺直，别往前趴"}


class RealtimeCoach:
    def __init__(self, exercise, config):
        self.exercise, self.config = exercise, config
        self.sign = 1 if config["reverse"] else -1
        self.span = abs(config["turn"] - config["start"])
        # EMA 是指数收敛，永远不会精确回到起始角，故"回到起始位"必须给容差，
        # 否则 home 恒为 False：一次都结束不了、计数始终为 0。
        self.tol = max(1.5, .04*self.span)
        # 进动作的门槛按幅度比例给，半蹲（约 0.13 个幅度）也要能计入，
        # 记不到的次数比误判更伤体验。
        self.entry = max(4.5, .11*self.span)
        # EMA 在折返点会滞后 3~4°，峰值永远差一点点到不了参考角，
        # 幅度判定必须留出这个余量，否则"蹲到位"也会被判幅度不足。
        self.range_slack = max(2*self.tol, .1*self.span)
        self.raw_slack = max(3.0, .06*self.span)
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
        assessable = complete and coverage >= .8 and p["valid"] >= 5 and p["max_gap"] <= .5
        tempo_assessable = False
        deep = p["raw_peak"] >= self.span - self.raw_slack
        if assessable:
            if not deep:
                self._issue("range", p["raw_peak_at"], p["raw_peak_angle"], {"reference_angle": self.config["turn"]})
            eccentric = (p["peak_at"]-p["start"] if self.exercise in {"squat", "bench_press"}
                         else t-p["peak_at"])
            eccentric_frames = p["peak_frame"] if self.exercise in {"squat", "bench_press"} else p["valid"]-p["peak_frame"]
            # 幅度都没到，行程太短，速度没法可信评估，不叠加第二条提示。
            tempo_assessable = deep and eccentric_frames >= 3 and p["max_gap"] <= .3
            if eccentric < .4 and tempo_assessable:
                self._issue("tempo", t, eccentric)
        else:
            eccentric = None
        checks = [{"code": "range", "status": "uncertain" if not assessable else "review" if "range" in p["issues"] else "not_triggered"},
                  {"code": "tempo", "status": "uncertain" if not tempo_assessable else "review" if "tempo" in p["issues"] else "not_triggered"}]
        if self.exercise in {"bench_press", "dumbbell_lateral_raise", "pull_up"}:
            checks.append({"code": "arms", "status": "review" if "arms" in p["issues"] else
                           "not_triggered" if assessable and p["arm_visible"] >= max(3, p["valid"]*.6) else "uncertain"})
        status = "uncertain" if not assessable else "review" if p["issues"] else "not_triggered"
        self.attempts.append({"index": len(self.attempts)+1, "start_seconds": round(p["start"], 3),
            "peak_seconds": round(p["peak_at"], 3), "end_seconds": round(t, 3),
            "duration_seconds": round(max(0, t-p["start"]), 2), "complete": complete,
            "status": status, "label": "无法完整评价" if status == "uncertain" else "有项目需复核" if status == "review" else "本次未触发已检查规则",
            "reason": reason or ("有效关键点不足" if not assessable else ""),
            "pose_coverage": round(coverage, 3), "peak_angle": round(p["raw_peak_angle"], 1),
            "reference_angle": self.config["turn"], "eccentric_seconds": round(eccentric, 2) if eccentric is not None else None,
            "checks": checks, "issues": list(p["issues"].values())})
        self.pending = None
        self.holds.clear()

    def update(self, value, t, confidence=1., delta=None, torso=None, frontal=None):
        if self.last_t is not None and t <= self.last_t:
            return self.payload(t, "waiting", "等待新的画面")
        gap = self.last_t is not None and t-self.last_t > .75
        self.last_t = t
        self.total += 1
        if gap:
            self.interrupt(t, "帧间隔过长，无法判断这一段动作")
        if value is None or not math.isfinite(value) or confidence < .65:
            if self.pending:
                self.pending["frames"] += 1
            if self.last_valid is not None and t-self.last_valid > .75:
                self.interrupt(t, "关键关节持续遮挡")
            self.active_issues.clear()
            self.holds.clear()
            return self.payload(t, "unobservable", "所需关节未完整可见，暂缓纠正")
        self.visible += 1
        dt = .15 if self.last_valid is None else max(.001, t-self.last_valid)
        self.last_valid = t
        alpha = 1-math.exp(-dt/.1)
        self.smooth = value if self.smooth is None else self.smooth+alpha*(value-self.smooth)
        progress = self.sign*(self.smooth-self.config["start"])
        # 幅度看原始角度：EMA 在折返点的滞后跟速度成正比，蹲得越快压得越低，
        # 用平滑值判幅度会把"标准但利落"的动作误判成幅度不足。
        raw = self.sign*(value-self.config["start"])
        home = progress <= self.tol
        if self.pending:
            p = self.pending
            p["frames"] += 1
            p["valid"] += 1
            p["max_gap"] = max(p["max_gap"], dt)
            if raw > p["raw_peak"]:
                p.update(raw_peak=raw, raw_peak_angle=value, raw_peak_at=t)
            if progress > p["peak"]:
                p.update(peak=progress, peak_angle=self.smooth, peak_at=t, peak_frame=p["valid"])
            if p["raw_peak"] >= self.span - self.raw_slack:
                p["deep"] = True
                if "range" in p["issues"]:
                    p["issues"].pop("range")
                    self.active_issues.pop("range", None)
                    self.events = [e for e in self.events if not (e["code"] == "range" and e["attempt"] == len(self.attempts)+1)]
            if self.exercise in {"bench_press", "dumbbell_lateral_raise", "pull_up"} and delta is not None:
                p["arm_visible"] += 1
                self._hold_issue("arms", delta >= 28, t, delta)
            else:
                self.holds.pop("arms", None)
            if (self.exercise in {"dumbbell_lateral_raise", "pull_up"} and torso is not None and
                    self.baseline_torso is not None and frontal is not None and frontal >= .7):
                self._hold_issue("torso", torso-self.baseline_torso >= 18, t, torso-self.baseline_torso, .55)
            else:
                self.holds.pop("torso", None)
            # A sustained reversal permits a shallow attempt to be reviewed live.
            if p["raw_peak"]-raw > 7 and not p["deep"] and t-p["raw_peak_at"] >= .18:
                self._issue("range", t, p["raw_peak_angle"], {"reference_angle": self.config["turn"]})
            if home:
                self.home_at = t if self.home_at is None else self.home_at
                if t-self.home_at >= .15-1e-9 and t-p["start"] >= .5:
                    self._finish(self.home_at, complete=True)
                    self.armed = True
            elif progress > 2*self.tol:
                # 只有明显离开起始位才清零；一两帧噪声抖出去不该让计数卡住。
                self.home_at = None
            if self.pending and t-p["start"] > 15:
                self.interrupt(t, "动作持续超过 15 秒，请核对动作选择与起始姿势")
        elif home:
            self.home_at = t if self.home_at is None else self.home_at
            if t-self.home_at >= .18:
                self.armed = True
                if torso is not None:
                    self.baseline_torso = torso if self.baseline_torso is None else .8*self.baseline_torso+.2*torso
        elif self.armed and progress > self.entry:
            self.pending = {"start": max(0., t-min(dt, .2)), "peak": progress, "peak_angle": self.smooth,
                "peak_at": t, "peak_frame": 1, "valid": 1, "frames": 1, "arm_visible": 0, "issues": {}, "max_gap": dt,
                "raw_peak": raw, "raw_peak_angle": value, "raw_peak_at": t, "deep": raw >= self.span - self.raw_slack}
            self.home_at = None
            self.armed = False
            self.active_issues.clear()
        status = "attention" if any(t-at <= 2.5 for at, _ in self.active_issues.values()) else "observing" if self.pending else "ready" if self.armed else "waiting"
        text = "请按提示调整下一次动作" if status == "attention" else "正在检查动作" if self.pending else "起始姿势已确认" if self.armed else "先回到所选动作的起始姿势"
        return self.payload(t, status, text)

    def payload(self, t, status, text):
        issues = [v for at, v in self.active_issues.values() if t-at <= 2.5]
        if status == "unobservable":
            issues = []
        result = {"version": VERSION, "status": status, "message": text, "issues": issues,
                  "angle": round(self.smooth, 1) if self.smooth is not None and status != "unobservable" else None,
                  "reference_angle": self.config["turn"], "attempts_completed": sum(a["complete"] for a in self.attempts),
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
        return {"provider": "local-pose-rules", "model_version": VERSION, "calibrated": False,
                "notice": NOTICE, "attempts": self.attempts.copy(), "findings": findings, "events": self.events.copy(),
                "frames_analyzed": self.total, "pose_coverage": round(self.visible/max(1, self.total), 3),
                "complete_attempts": sum(a["complete"] for a in self.attempts),
                "review_attempts": sum(a["status"] == "review" for a in self.attempts),
                "uncertain_attempts": sum(a["status"] == "uncertain" for a in self.attempts)}
