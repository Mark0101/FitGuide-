"""Pre-set camera placement guide: tell the user which way to stand, then verify it.

``pose_engine`` reports a ``frontal`` number, but a number is not an
instruction. It cannot say how far to turn, it collapses every oblique angle
into "unsure", and it is recomputed per frame so a slow drift silently changes
what the coach is allowed to judge mid-rep.

This module answers the three questions a user actually has before the first
rep:

    现在多少度  ->  还要转多少  ->  转好以后哪些指标算数

Geometry
--------
The controlled quantity is the **axis ratio** ``r = |x| / |(x, z)|`` of the 3D
shoulder/hip axis:

    r = 1  ->  肩膀与画面平行（正对镜头，0°）
    r = 0  ->  肩膀指向镜头（完全侧身，90°）

Only the horizontal part of the axis is used, so leaning over, a tilted phone or
a swaying torso cannot fake a rotation. The vertical part is deliberately
discarded: in one monocular view, body tilt and camera tilt are not separable.

Why not gate on degrees directly
--------------------------------
``acos(r)`` is flat near ``r = 1`` and blows up near ``r = 0``, which is exactly
where a side view lives. On 56 real squat clips the 1.2 s spread of the *angle*
has a median of 13°, while the spread of the *window median ratio* is 0.013
between adjacent windows. Same signal, 30x more usable. So stability is judged
in ratio space and degrees are only used for display and for the band table.

The sign of ``x`` is discarded on purpose. Turning 30° left and 30° right are
both "more side-on" and produce identical joint angles, so promising a specific
direction would be a guess. The guide states the magnitude and the target, and
the user picks whichever side has room.

Exit criteria are soft: after ``MAX_ALIGN_SECONDS`` the session starts anyway
with the affected metrics switched off. A camera hint must never be able to
block a workout.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

SPEC = Path(__file__).with_name("view_profiles.json")

WINDOW_SECONDS = 1.0          # 估计窗口，约 7 帧 @7fps
MIN_SAMPLES = 6
STEP_SECONDS = .5             # 两次估计的间隔，用来判断"还在转"还是"已经站定"
STEADY_RATIO = .05            # 相邻两次估计的中位占比差，约等于 3°～8°
DRIFT_WINDOW = 3.0            # 锁定后看更长的窗口，避免一次深蹲被当成走位
DRIFT_DEGREES = 14.0
DRIFT_SECONDS = 4.0           # 持续偏离多久才算真的换了机位
HINT_DEADBAND = 10.           # 提示文案的死区：差不到 10° 不换字，避免数字乱跳
MAX_ALIGN_SECONDS = 30.0      # 超时放行，只降级指标
LOST_SECONDS = 1.2            # 姿态丢失多久回到 search
MIN_AXIS_RATIO = .35          # 轴向水平分量占比低于此值不可信（轴几乎竖直）
MIN_VIS = .55
SHOULDER, HIP = (12, 11), (24, 23)

_cache = None


def profiles():
    global _cache
    if _cache is None:
        try:
            blob = json.loads(SPEC.read_text(encoding="utf-8-sig"))
            if not isinstance(blob, dict) or not isinstance(blob.get("exercises"), dict):
                raise ValueError("view_profiles.json 结构不正确")
            _cache = blob
        except (OSError, ValueError):
            _cache = {"exercises": {}, "bands": {}, "band_names": {}}
    return _cache


def profile(exercise):
    return profiles()["exercises"].get(exercise) or {}


def _band_table():
    return [(name, float(lo), float(hi))
            for name, (lo, hi) in (profiles().get("bands") or {}).items()]


def band_name(facing):
    for name, lo, hi in _band_table():
        if lo <= facing < hi:
            return name
    return "side" if facing >= 90 else "front"


def _transverse(world, vis, min_vis=MIN_VIS):
    """Unit horizontal shoulder/hip axis, or None when it cannot be trusted."""
    parts = []
    for right, left in (SHOULDER, HIP):
        if min(float(vis[right]), float(vis[left])) < min_vis:
            continue
        dx = float(world[right][0]) - float(world[left][0])
        dz = float(world[right][2]) - float(world[left][2])
        dy = float(world[right][1]) - float(world[left][1])
        horizontal = math.hypot(dx, dz)
        if horizontal < 1e-6 or horizontal < MIN_AXIS_RATIO * math.sqrt(horizontal**2 + dy**2):
            continue
        parts.append((dx / horizontal, dz / horizontal))
    if not parts:
        return None
    # 两段轴都是 右-左 方向，直接平均不会相互抵消。
    sx = sum(p[0] for p in parts) / len(parts)
    sz = sum(p[1] for p in parts) / len(parts)
    norm = math.hypot(sx, sz)
    return (sx / norm, sz / norm) if norm > 1e-6 else None


def axis_ratio(world, vis, min_vis=MIN_VIS):
    """``|x| / |(x, z)|``: 1 正对镜头，0 完全侧身。"""
    axis = _transverse(world, vis, min_vis)
    return None if axis is None else min(1., abs(axis[0]))


def facing_of(ratio):
    return math.degrees(math.acos(min(1., max(0., float(ratio)))))


def ratio_of(degrees):
    return math.cos(math.radians(min(90., max(0., float(degrees)))))


def facing(world, vis, min_vis=MIN_VIS):
    """Degrees between the body's frontal plane and the image plane."""
    ratio = axis_ratio(world, vis, min_vis)
    return None if ratio is None else facing_of(ratio)


def capabilities(facing_deg, exercise):
    """Which checks are geometrically able to see anything at this angle.

    研究级指标（profile 里标了 tier=research）不出现在返回值里：能看见不等于可以下结论。
    """
    metrics = profile(exercise).get("metrics") or {}
    band = band_name(facing_deg)
    return {code: band in (spec.get("bands") or ())
            for code, spec in metrics.items() if spec.get("tier") != "research"}


def muted(facing_deg, exercise):
    return [code for code, ok in capabilities(facing_deg, exercise).items() if not ok]


def _gap(facing_deg, target):
    lo, hi = target
    if facing_deg < lo:
        return lo - facing_deg
    if facing_deg > hi:
        return facing_deg - hi
    return 0.


def _display(degrees):
    """近 90° 时 acos 已无条件数，宁可给粗一点的数也不给假精度。"""
    return min(88, int(round(degrees / 5.) * 5))


def prompt(facing_deg, exercise, target=None):
    """One short sentence the user can act on without reading a manual."""
    target = target or tuple(profile(exercise).get("target_facing") or (65, 85))
    now = _display(facing_deg)
    gap = _gap(facing_deg, target)
    if gap <= 2:
        # 角度到位但还没站定，不能提前宣布"就绪"，否则用户会不等锁定就开始。
        return f"角度到位（{now}°），站定别动"
    want = f"{target[0]}°–{target[1]}°"
    if facing_deg < target[0]:
        return f"侧身站：现在 {now}°，再转 {int(math.ceil(gap))}°（目标 {want}）"
    return f"转回来了：现在 {now}°，回 {int(math.ceil(gap))}°（目标 {want}）"


class CameraGuide:
    """One guide per live session. Never raises; an unusable frame is ignored."""

    def __init__(self, exercise, target=None, *, window=WINDOW_SECONDS, max_align=MAX_ALIGN_SECONDS):
        self.exercise = exercise
        self.target = tuple(target or profile(exercise).get("target_facing") or (65, 85))
        self.window = float(window)
        self.max_align = float(max_align)
        self.samples = deque()          # 估计窗口：(t, ratio)
        self.recent = deque()           # 走位窗口：(t, ratio)
        self.phase = "search"
        self.ratio = None
        self.facing = None
        self.locked = None
        self.locked_at = None
        self.since = None
        self.step_at = None
        self.prev_med = None
        self.seen_at = None
        self.drift_since = None
        self.degraded = False
        self.recalibrations = 0
        self.shown = None               # (分类, 显示角, 文案)：套死区用

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _median(rows):
        values = sorted(v for _, v in rows)
        if not values:
            return None
        mid = len(values) // 2
        return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2

    def _in_target(self, degrees):
        return self.target[0] <= degrees <= self.target[1]

    def _steady_hint(self, hint):
        """同一类提示里角度差不到 10° 就不换字，否则数字每帧乱跳。"""
        degrees = self.facing
        gap = _gap(degrees, self.target)
        # 与 prompt 的 2° 容差保持一致，否则会在带边界上反复改口。
        kind = 1 if gap <= 2 else (0 if degrees < self.target[0] else 2)
        step = _display(degrees)
        if self.shown and self.shown[0] == kind and abs(step - self.shown[1]) < HINT_DEADBAND:
            return self.shown[2]
        self.shown = (kind, step, hint)
        return hint

    def _state(self):
        # 锁定后以锁定角判定能力：单帧抖动不该让某个指标秒开秒关。
        basis = facing_of(self.locked) if self.locked is not None else (self.facing or 0.)
        caps = capabilities(basis, self.exercise)
        off = [code for code, ok in caps.items() if not ok]
        if self.facing is None:
            hint = ("机位已锁定，请回到画面中" if self.phase in ("ready", "accept")
                    else "退后一步，让全身入镜")
        elif self.phase == "ready":
            hint = f"机位就绪 · {band_name(self.facing)} {_display(self.facing)}°"
        elif self.phase == "accept":
            visible = [c for c, ok in caps.items() if ok]
            hint = "机位不理想，本次只评：" + ("、".join(visible) if visible else "幅度与节奏")
        elif self.phase == "align":
            hint = prompt(self.facing, self.exercise, self.target)
        elif self.phase == "search":
            hint = "退后一步，让全身入镜"
        else:
            hint = "站稳别动，正在确认机位"
        if self.phase == "align" and self.facing is not None:
            hint = self._steady_hint(hint)
        else:
            self.shown = None
        return {"phase": self.phase,
                "facing": None if self.facing is None else _display(self.facing),
                "ratio": None if self.ratio is None else round(self.ratio, 3),
                "band": None if self.facing is None else band_name(self.facing),
                "target": list(self.target),
                "ready": self.phase in ("ready", "accept"),
                "hint": hint, "metrics": caps, "muted": off,
                "degraded": self.degraded, "recalibrations": self.recalibrations}

    # -- public ------------------------------------------------------------
    def reset(self):
        self.samples.clear()
        self.recent.clear()
        self.phase, self.ratio, self.facing, self.locked = "search", None, None, None
        self.since = self.step_at = self.prev_med = self.drift_since = self.shown = None

    def observe(self, ratio, t):
        """``ratio`` from :func:`axis_ratio`, or None when no pose was found."""
        now = float(t)
        if ratio is None:
            if self.seen_at is not None and now - self.seen_at > LOST_SECONDS:
                self.samples.clear()
                self.recent.clear()
                self.ratio, self.facing, self.prev_med = None, None, None
                if self.phase in ("calibrate", "align"):
                    self.phase = "search"
                    self.since = None
            return self._state()

        self.seen_at = now
        self.ratio = float(ratio)
        self.samples.append((now, self.ratio))
        self.recent.append((now, self.ratio))
        while self.samples and now - self.samples[0][0] > self.window:
            self.samples.popleft()
        while self.recent and now - self.recent[0][0] > DRIFT_WINDOW:
            self.recent.popleft()
        if self.since is None:
            self.since = now
        if self.phase == "search":
            self.phase = "calibrate"

        med = self._median(self.samples)
        degrees = facing_of(med)
        self.facing = degrees              # 展示用；判定用 med（占比空间更稳）
        ready = len(self.samples) >= MIN_SAMPLES

        # 采样不足时先不下结论
        if not ready:
            if self.phase in ("calibrate", "align") and now - self.since > self.max_align:
                return self._accept(med)
            return self._state()

        # 每 0.5 s 比一次窗口中位：差得少说明人已经站定，不是还在转。
        steady = False
        if self.step_at is None or now - self.step_at >= STEP_SECONDS:
            steady = self.prev_med is not None and abs(med - self.prev_med) <= STEADY_RATIO
            self.prev_med, self.step_at = med, now

        if self.phase in ("calibrate", "align"):
            if now - self.since > self.max_align:
                return self._accept(med)
            if steady and self._in_target(degrees):
                self.phase, self.locked, self.locked_at = "ready", med, now
                self.drift_since = None
            else:
                self.phase = "align"
        elif self.phase == "ready":
            self._check_drift(now)
        return self._state()

    def _accept(self, med):
        # 不阻塞训练：放行，但把看不清的指标关掉。
        self.degraded = True
        self.phase = "accept"
        if med is not None:
            self.locked = med
        return self._state()

    def _check_drift(self, now):
        long_med = self._median(self.recent)
        if self.locked is None or long_med is None:
            self.drift_since = None
            return
        if abs(facing_of(long_med) - facing_of(self.locked)) <= DRIFT_DEGREES:
            self.drift_since = None
            return
        self.drift_since = self.drift_since or now
        if now - self.drift_since >= DRIFT_SECONDS:
            self.recalibrations += 1
            self.phase, self.locked, self.locked_at = "align", None, None
            self.since = now
            self.prev_med = self.step_at = self.drift_since = None
            self.samples.clear()


def response_fields(state, drifting=False):
    """The additive fields a live frame can carry without breaking old clients."""
    limited = list(state["muted"])
    if drifting and "torso" in (state["metrics"] or {}) and "torso" not in limited:
        limited.append("torso")
    return {"hint": state["hint"], "view_guide": state, "tracking_limited": limited}
