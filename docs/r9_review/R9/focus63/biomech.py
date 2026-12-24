# FitGuide R8: imports scoped to the bundled FocusPose Studio 6.3 core.
"""Small, label-independent 3-D kinematics for 20 Hz COCO-17 sequences.

The pose is pelvis-relative: no world-space velocity, force or contact is inferred.
Compute the four limb chains once per clip, then slice them for overlapping windows.
"""
import numpy as np
from .target import norm, unit

ANGLE_NAMES = ('左肘屈曲', '右肘屈曲', '左膝屈曲', '右膝屈曲',
               '左上臂抬角', '右上臂抬角', '左大腿抬角', '右大腿抬角')
ROOT = [5, 6, 11, 12]
MID = [7, 8, 13, 14]
END = [9, 10, 15, 16]
FPS = 20


def _bone_quality(length, observed):
    """Soft length consistency relative to this person's measured segments."""
    ref = np.array([np.median(a[m]) if m.any() else 0.
                    for a, m in zip(length.T, observed.T)], dtype='f')
    change = (length - ref) / np.maximum(.25 * ref, .04)
    return (length > .08) / (1. + change**4)


def signals(pose, confidence):
    """Return [T,24] values and weights. Missing chains carry zero weight."""
    finite = np.isfinite(pose).all(-1)
    p = np.where(finite[..., None], pose, 0.).astype('f')
    c = np.where(finite, confidence, 0.).astype('f')
    proximal, distal = p[:, MID] - p[:, ROOT], p[:, END] - p[:, MID]
    lengths = norm(np.concatenate((proximal, distal), axis=1))
    prox_conf = np.minimum(c[:, ROOT], c[:, MID])
    dist_conf = np.minimum(c[:, MID], c[:, END])
    quality = _bone_quality(lengths, np.column_stack((prox_conf, dist_conf)) > 0)
    bend_w = np.minimum(prox_conf, dist_conf) * np.minimum(quality[:, :4], quality[:, 4:])

    # Local orthonormal axes: towards the pelvis, towards anatomical left,
    # and perpendicular to both. Scale is already normalized by the lifter.
    trunk = p[:, 11:13].mean(1) - p[:, 5:7].mean(1)
    down = unit(trunk)
    normal = np.cross(p[:, 5] - p[:, 6], down)
    front = unit(normal)
    side = np.cross(down, front)
    axis_w = np.minimum(c[:, 5:7].mean(1), c[:, 11:13].mean(1)) * (norm(trunk) > .1)
    lateral_w = np.minimum(c[:, 5], c[:, 6]) * (norm(normal) > .1)
    raise_w = np.minimum(prox_conf, axis_w[:, None]) * quality[:, :4]

    # Same-direction consecutive bones mean zero flexion, not 180 degrees.
    u, v = unit(proximal), unit(distal)
    bend = np.arccos(np.clip((u * v).sum(-1), -1., 1.))
    raise_angle = np.arccos(np.clip((u * down[:, None]).sum(-1), -1., 1.))
    reach = p[:, END] - p[:, ROOT]
    axes = np.stack((down, side, front), axis=1)
    local = (axes @ reach.transpose(0, 2, 1)).reshape(len(p), 12)
    reach_w = np.minimum(bend_w, axis_w[:, None])
    plane_w = np.minimum(reach_w, lateral_w[:, None])
    spread = norm(p[:, END[::2]] - p[:, END[1::2]])
    spread_w = np.minimum(bend_w[:, ::2], bend_w[:, 1::2])
    values = np.column_stack((bend, raise_angle, local, spread, down[:, [0, 2]]))
    weights = np.column_stack((bend_w, raise_w, reach_w, plane_w, plane_w,
                               spread_w, axis_w, axis_w))
    return values, weights


def _average(x, w):
    return (x*w).sum(0) / np.maximum(w.sum(0), 1e-6)


def _coordination(x, w):
    """Paired covariance on jointly observed frames; damp nearly static pairs."""
    left, right = x[:, ::2], x[:, 1::2]
    shared = np.minimum(w[:, ::2], w[:, 1::2])
    a = left - _average(left, shared)
    b = right - _average(right, shared)
    denom = np.sqrt((_average(a*a, shared) + .01) * (_average(b*b, shared) + .01))
    return np.where((shared > 0).sum(0) >= 4, _average(a*b, shared) / denom, np.nan)


def describe(x, w):
    """126 features: position, excursion, two time scales, trend and synchrony.

    Missing statistics are imputed at the classifier's training mean, not as a
    straight joint or a stationary limb. No differencing across missing data.
    """
    mean = _average(x, w)
    deviation = np.sqrt(_average((x-mean)**2, w))
    valid = (w > 0).sum(0) >= 3
    pieces = [np.where(valid, mean, np.nan), np.where(valid, 2*deviation, np.nan)]
    gaps = np.cumsum(w <= 0, axis=0, dtype=np.int32)
    for lag in (2, 5):
        joint_w = np.minimum(w[lag:], w[:-lag]) * (gaps[lag:] == gaps[:-lag])
        speed = np.abs(x[lag:] - x[:-lag]) * (FPS / lag)
        pieces.append(np.where((joint_w > 0).sum(0) >= 2, .15 * _average(speed, joint_w), np.nan))
    mid = len(x) // 2
    trend = _average(x[mid:], w[mid:]) - _average(x[:mid], w[:mid])
    paired = (w[mid:].sum(0) > 0) & (w[:mid].sum(0) > 0)
    pieces.append(np.where(paired, .38*trend, np.nan))
    pieces.append(.5 * _coordination(x[:, :12], w[:, :12]))
    return np.concatenate(pieces)


def enough_support(w):
    """Do not infer an action from an interpolated or degenerate skeleton."""
    measured = (w[:, :4] > .05).sum(1) >= 2
    return measured.sum() >= max(5, .25 * len(w))


def degrees(x, w):
    """Display only sufficiently supported angles (NaN is a missing value)."""
    return np.where(w[:, :8] > .05, np.rad2deg(x[:, :8]), np.nan).astype('f')
