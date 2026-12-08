"""Monocular pose inference and stateful exercise analysis."""
from __future__ import annotations

import math
import threading
import time
import uuid
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field

from .realtime_coach import RealtimeCoach

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None

EXERCISES = {
    "squat": dict(name="深蹲", equipment=["杠铃", "深蹲架"], joint="knee", start=153, turn=110, reverse=False),
    "deadlift": dict(name="硬拉", equipment=["杠铃"], joint="hip", start=118, turn=158, reverse=True),
    "bench_press": dict(name="卧推", equipment=["杠铃", "卧推凳"], joint="elbow", start=149, turn=105, reverse=False),
    "dumbbell_lateral_raise": dict(name="哑铃侧平举", equipment=["哑铃"], joint="shoulder", start=34, turn=67, reverse=True),
    "pull_up": dict(name="引体向上", equipment=["单杠"], joint="elbow", start=148, turn=99, reverse=False),
}
CHAINS = dict(knee=(24,26,28), hip=(12,24,26), elbow=(12,14,16), shoulder=(24,12,14))
MIN_VIS = 0.55
GAP = 0.75
TIPS = {
    "tempo": "放慢回程，保持控制",
    "arms": "试着让左右手臂同步",
    "range": "调整动作幅度，先回到起始位",
}
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
cv2.setNumThreads(1)


def rotate(frame, rotation):
    return cv2.rotate(frame, ROTATIONS[rotation]) if rotation else frame


def angle(a, b, c):
    u, v = np.asarray(a) - b, np.asarray(c) - b
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / norm, -1, 1)))) if norm > 1e-7 else None


def extract_measurement(points, visibility, joint, previous_side=None, frontal=None):
    """Select a visible chain; use both when measurements agree."""
    available = {}
    for side, offset in (("left", -1), ("right", 0)):
        idx = [i + offset for i in CHAINS[joint]]
        confidence = float(min(visibility[i] for i in idx))
        if not math.isfinite(confidence) or confidence < MIN_VIS or not np.isfinite(points[idx]).all():
            continue
        value = angle(*points[idx])
        if value is not None:
            available[side] = (value, confidence)
    if not available:
        return None, 0., None, None
    best = max(available, key=lambda s: available[s][1])
    if previous_side in available and available[best][1] - available[previous_side][1] < .16:
        best = previous_side
    value, confidence = available[best]
    delta = None
    if len(available) == 2:
        a, b = available.values()
        if abs(a[0] - b[0]) < 20:
            value = (a[0]*a[1] + b[0]*b[1]) / (a[1]+b[1])
        if min(a[1], b[1]) >= .75 and frontal is not None and frontal > .68:
            delta = abs(a[0] - b[0])
    return value, confidence, best, delta


@dataclass
class Motion:
    exercise: str
    source: str = "live"
    owner: str = "local"
    duration_override: float | None = None
    stage: str = "waiting"
    phase: str = "找到起始姿势"
    repetitions: int = 0
    last_seen: float | None = None
    last_input: float | None = None
    smooth: float | None = None
    side: str | None = None
    hold_key: str = ""
    hold_at: float = 0.
    onset: float | None = None
    turned: float = 0.
    asym_since: float | None = None
    last_cue: float = -100.
    durations: list[float] = field(default_factory=list)
    feedback: Counter = field(default_factory=Counter)
    sampled: int = 0
    visible: int = 0
    created: float = field(default_factory=time.monotonic)
    updated: float = field(default_factory=time.monotonic)
    rotation: int | None = None
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    ended: bool = False
    coach: RealtimeCoach = field(init=False, repr=False)
    view_axis: object = field(default=None, repr=False)
    view_time: float | None = None
    unstable_until: float = 0.

    def __post_init__(self):
        self.coach = RealtimeCoach(self.exercise, EXERCISES[self.exercise])

    def reset_partial(self):
        self.coach.interrupt(self.last_input or 0.)
        self.stage, self.phase, self.hold_key = "waiting", "找到起始姿势", ""
        self.smooth = self.side = self.onset = self.asym_since = None

    def _hold(self, key, ok, t, duration=.105):
        if not ok:
            self.hold_key = ""
            return False
        if self.hold_key != key:
            self.hold_key, self.hold_at = key, t
            return False
        return t - self.hold_at >= duration

    def step(self, value, t, delta=None):
        if self.last_input is not None and t <= self.last_input:
            return None
        self.last_input = t
        self.sampled += 1
        if self.last_seen is not None and t - self.last_seen > GAP:
            self.reset_partial()
        if value is None:
            self.hold_key, self.asym_since = "", None
            self.phase = "等待关键点重新入镜"
            return None
        dt = t - self.last_seen if self.last_seen is not None else .2
        self.last_seen = t
        self.visible += 1
        alpha = 1 - math.exp(-max(.015, dt)/.095)
        self.smooth = value if self.smooth is None else self.smooth + alpha*(value-self.smooth)
        cfg = EXERCISES[self.exercise]
        sign = 1 if cfg["reverse"] else -1
        progress = sign*(self.smooth-cfg["start"])
        end = sign*(cfg["turn"]-cfg["start"])
        home, turning = progress <= 0, progress >= end
        deadlift = self.exercise == "deadlift"
        cue = None
        if self.stage == "waiting":
            if self._hold("home", home, t):
                self.stage, self.hold_key = "ready", ""
            self.phase = "准备就绪" if self.stage == "ready" else "找到起始姿势"
        elif self.stage == "ready":
            if progress > 7:
                self.stage, self.onset, self.hold_key = "out", t, ""
                self.phase = "推起 / 拉起" if deadlift or cfg["reverse"] or self.exercise == "pull_up" else "下放"
            else:
                self.phase = "准备就绪"
        elif self.stage == "out":
            self.phase = "动作进行中"
            if self._hold("turn", turning, t):
                self.turned, self.hold_key, self.stage = t, "", "return"
                self.phase = "回到起始位"
                if deadlift:
                    self._count(t)
            elif home and self.onset is not None and t-self.onset > .35:
                self.stage, self.onset, self.hold_key = "ready", None, ""
                cue = "range"
        elif self.stage == "return":
            self.phase = "回到起始位"
            if self._hold("finish", home, t) and self.onset is not None and t-self.onset >= .45:
                if not deadlift:
                    self._count(t)
                if t-self.turned < .30:
                    cue = "tempo"
                self.stage, self.onset, self.hold_key = "ready", None, ""
                self.phase = "完成一次"
        if self.exercise in {"bench_press", "dumbbell_lateral_raise", "pull_up"} and self.stage in {"out", "return"} and delta is not None and delta >= 28:
            if self.asym_since is None:
                self.asym_since = t
            if t-self.asym_since >= .45:
                cue = cue or "arms"
        else:
            self.asym_since = None
        if cue and t-self.last_cue > 4:
            self.last_cue = t
            self.feedback[cue] += 1
            return cue
        return None

    def _count(self, t):
        self.repetitions += 1
        if self.onset is not None:
            self.durations.append(t-self.onset)

    def summary(self):
        with self.lock:
            coaching = self.coach.summary()
            return dict(exercise=self.exercise, exercise_name=EXERCISES[self.exercise]["name"],
                        repetitions=self.repetitions, phase=self.phase,
                        valid_frames=self.visible, frames_analyzed=self.sampled,
                        pose_coverage=round(self.visible/max(1,self.sampled), 2),
                        average_rep_seconds=round(float(np.mean(self.durations)), 2) if self.durations else None,
                        feedback_summary=[{"code": f["code"], "text": f["advice"], "count": f["evidence_count"]} for f in coaching["findings"]],
                        coaching=coaching,
                        duration_seconds=round(self.duration_override if self.duration_override is not None else self.last_input or 0, 1))


class PoseEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.sessions_lock = threading.Lock()
        self.sessions = {}
        self.pose = None
        if mp:
            self.pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                                min_detection_confidence=.55, enable_segmentation=False)

    @property
    def available(self):
        return self.pose is not None

    def new(self, exercise, source="live", owner="local"):
        t = time.monotonic()
        with self.sessions_lock:
            self.sessions = {k:v for k,v in self.sessions.items() if t-v.updated < 1800}
            if len(self.sessions) >= 256:
                del self.sessions[min(self.sessions, key=lambda k: self.sessions[k].updated)]
            sid = uuid.uuid4().hex
            self.sessions[sid] = Motion(exercise, source, owner)
        return sid

    def session(self, sid, owner=None):
        with self.sessions_lock:
            motion = self.sessions.get(sid)
            if motion and owner is not None and motion.owner != owner:
                return None
            if motion and time.monotonic()-motion.updated >= 1800:
                del self.sessions[sid]
                return None
            return motion

    def infer(self, frame):
        h, w = frame.shape[:2]
        if max(h,w)>768:
            ratio = 768/max(h,w)
            frame = cv2.resize(frame, (max(1, int(w*ratio)), max(1, int(h*ratio))), interpolation=cv2.INTER_AREA)
        with self.lock:
            result = self.pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.pose_world_landmarks or not result.pose_landmarks:
            return None, None, None
        image = result.pose_landmarks.landmark
        world = np.array([(p.x,p.y,p.z) for p in result.pose_world_landmarks.landmark])
        vis = [p.visibility if .015 < p.x < .985 and .015 < p.y < .985 else 0 for p in image]
        axis = world[12]-world[11]
        norm = float(np.linalg.norm(axis))
        frontal = float(np.linalg.norm(axis[:2])/norm) if norm > 1e-7 and min(vis[11],vis[12]) >= .55 else None
        return world, vis, frontal

    def analyze(self, frame, exercise, motion=None, timestamp=0., rotation=0, reset=False):
        with motion.lock if motion else nullcontext():
            if motion:
                if motion.ended or (motion.last_input is not None and timestamp <= motion.last_input):
                    return None
                if reset or (motion.rotation is not None and rotation != motion.rotation):
                    motion.reset_partial()
                motion.rotation = rotation
                motion.updated = time.monotonic()
            world, visibility, frontal = self.infer(rotate(frame, rotation))
            value, confidence, side, delta = (extract_measurement(world, visibility, EXERCISES[exercise]["joint"],
                                                                 motion.side if motion else None, frontal)
                                              if world is not None else (None, 0., None, None))
            torso = None
            if motion and world is not None and np.isfinite(world).all():
                if min(visibility[i] for i in (11,12)) >= .65:
                    axis = world[12]-world[11]
                    norm = np.linalg.norm(axis)
                    if norm > 1e-7:
                        axis = axis/norm
                        if motion.view_axis is not None and motion.view_time is not None and timestamp-motion.view_time < .5:
                            change = np.degrees(np.arccos(np.clip(np.dot(axis,motion.view_axis),-1,1)))
                            if change > 40:
                                motion.reset_partial()
                                motion.unstable_until = timestamp+.55
                        motion.view_axis, motion.view_time = axis, timestamp
                if min(visibility[i] for i in (11,12,23,24)) >= .75:
                    vector = (world[11]+world[12]-world[23]-world[24])/2
                    if .15 <= np.linalg.norm(vector) <= 1.2:
                        torso = float(np.degrees(np.arctan2(np.linalg.norm(vector[[0,2]]),abs(vector[1]))))
            # A large discontinuity when the visible body side changes can look
            # like a completed movement. Re-arm at the starting pose instead.
            if (motion and side and motion.side and side != motion.side and
                    motion.smooth is not None and abs(value-motion.smooth) > 28):
                motion.reset_partial()
                motion.unstable_until = timestamp+.55
            unstable = bool(motion and timestamp < motion.unstable_until)
            if unstable:
                value, confidence, side, delta = None, 0., None, None
            event = motion.step(value, timestamp, delta) if motion else None
            form = motion.coach.update(value, timestamp, confidence, delta, torso, frontal) if motion else None
            if motion and side is not None:
                motion.side = side
            hint = ("镜头或身体朝向变化，稳定后回到起始姿势" if unstable else "关键关节未完整入镜，后退一点或转到斜侧面" if value is None
                    else "已识别姿态")
            return dict(detected=value is not None, exercise=exercise, exercise_name=EXERCISES[exercise]["name"],
                        confidence=round(confidence, 2), angle=round(value, 1) if value is not None else None,
                        joint=EXERCISES[exercise]["joint"],
                        view=("侧向" if frontal < .5 else "斜向" if frontal < .83 else "正向") if frontal is not None else None,
                        phase=motion.phase if motion else "单帧姿态",
                        repetitions=motion.repetitions if motion else None, hint=hint,
                        form=form, cue=form.get("cue") if form else None)
