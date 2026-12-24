# FitGuide R8: imports scoped to the bundled FocusPose Studio 6.3 core.
"""Frontal-view cues for the v3 action head. No extra detector or joint labels."""
import numpy as np
from .target import norm, unit, BODY

NODES = ('骨盆中心', '腰部参考点', '胸部参考点', '双肩中心')
ANGLES = ('画面侧倾', '向镜头倾角', '肩髋线倾差', '肩髋相对旋转')
EXTRA_DIM = 57
DYNAMIC = ('挥手', '深蹲', '交替抬膝', '开合跳', '行走', '跑步')


def _dot(a, b):
    return (a*b).sum(-1)


def extract(pose, pos, confidence):
    """Return four derived landmarks, signed angles, and weighted view features.

    pos is registered image geometry, not a reprojection of the 3-D prediction.
    In the camera frame +y is down and +z points away from the camera.
    """
    c = np.where(np.isfinite(pose).all(-1), confidence, 0.)
    p = np.nan_to_num(pose[:, BODY], copy=True)
    hip, shoulder = p[:, 2:].mean(1), p[:, :2].mean(1)
    axis = shoulder - hip
    axis2 = pos[:,5:7].mean(1) - pos[:,11:13].mean(1)
    support = c[:, BODY].min(1) * (norm(axis) > .2) * (norm(axis2) > .2)
    nodes = hip[:,None,:] + axis[:,None,:] * np.array([0., .33, .67, 1.])[None,:,None]
    nodes[support <= .05] = np.nan
    up = unit(axis)
    s, h = p[:,0] - p[:,1], p[:,2] - p[:,3]
    ss = s - _dot(s, up)[:,None] * up
    hh = h - _dot(h, up)[:,None] * up
    twist = np.arctan2(_dot(up, np.cross(hh, ss)), _dot(hh, ss))
    # Each projected line has a 180-degree ambiguity. Use the acute difference.
    s2, h2 = pos[:,5] - pos[:,6], pos[:,11] - pos[:,12]
    roll = np.arctan2(h2[:,0]*s2[:,1] - h2[:,1]*s2[:,0], _dot(s2,h2))
    roll = (roll + np.pi/2) % np.pi - np.pi/2
    lateral = np.arctan2(axis2[:,0], -axis2[:,1])
    depth = np.arctan2(-axis[:,2], norm(axis[:,:2]))
    angles = np.column_stack((lateral, depth, roll, twist))
    weights = np.repeat(support[:,None], 4, axis=1)
    weights[:,2] *= (norm(s2) > .18) & (norm(h2) > .1)
    weights[:,3] *= (norm(ss) > .18) & (norm(hh) > .1) & (_dot(ss,hh) > 0.)
    shown = np.where(weights > .05, np.rad2deg(angles), np.nan)

    # Paired leg shortening / asymmetry and wrist movement in a torso frame.
    down = -unit(axis2)
    across = np.column_stack((down[:,1], -down[:,0]))
    arm = pos[:,9:11] - pos[:,5:7]
    wrist = _dot(arm, across[:,None])
    hand = _dot(arm, down[:,None])
    knee = _dot(pos[:,13:15]-pos[:,11:13], down[:,None])
    ankle = _dot(pos[:,15:17]-pos[:,11:13], down[:,None])
    leg = np.column_stack((knee.mean(1), knee[:,0]-knee[:,1],
                           ankle.mean(1), ankle[:,0]-ankle[:,1]))
    # Relative limb vectors for the motion gate need only their own endpoints.
    vectors = pos[:,[9,10,13,14,15,16]] - pos[:,[5,6,11,12,11,12]]
    vc = np.minimum(c[:,[9,10,13,14,15,16]], c[:,[5,6,11,12,11,12]])
    pair = np.repeat(vc[:,2:].reshape(len(c),2,2).min(2), 2, axis=1)
    limb_w = np.minimum(support[:,None], np.column_stack((vc[:,:2],vc[:,:2],pair)))
    # A torso-length fixed over the clip prevents the per-frame registration in
    # target.prepare() from hiding the net height loss of a shallow squat.  The
    # projected knee angle is independent of distance and pelvis localization.
    scale = norm(axis2)
    observed_scale = support > .05
    typical = np.median(scale[observed_scale]) if observed_scale.any() else 0.
    relative_scale = scale / max(float(typical), .12)
    # Acute interior hip-knee-ankle angle, not a body-shape assumption.
    upper, lower = pos[:, 11:13] - pos[:, 13:15], pos[:, 15:17] - pos[:, 13:15]
    knee_scale = norm(upper) * norm(lower)
    bend = np.arccos(np.clip(_dot(upper, lower) / np.maximum(knee_scale, .008), -1., 1.))
    knee_w = np.minimum(vc[:, 2:4], vc[:, 4:6]) * support[:, None] * (knee_scale > .16)
    knee_side = _dot(pos[:, 13:15] - pos[:, 11:13].mean(1)[:, None, :], across[:, None])
    lateral = _dot(pos[:, 15:17] - pos[:, 11:13].mean(1)[:, None, :], across[:, None])
    side_w = np.minimum(c[:, 11:13].min(1)[:, None], c[:, 15:17]) * support[:, None]
    x = np.column_stack((angles, wrist, hand, leg, relative_scale, bend, knee_side, lateral))
    w = np.column_stack((weights,limb_w,np.repeat(support[:,None],3,axis=1),knee_w,side_w))
    return nodes.astype('f'), shown.astype('f'), (x.astype('f'), w.astype('f'), vectors, vc)


def describe(front):
    """57 descriptors: v3 cues plus 21 new clip-scale biomechanical descriptors."""
    from biomech import _average
    x, w = front[:2]
    mean = _average(x,w)
    valid = (w > .05).sum(0) >= 4
    amp = np.sqrt(_average((x-mean)**2,w))
    gaps = np.cumsum(w <= .05, axis=0)
    joint = np.minimum(w[3:],w[:-3]) * (gaps[3:]==gaps[:-3])
    diff = _average(np.abs(x[3:]-x[:-3]),joint)
    return np.concatenate((np.where(valid,mean,np.nan),np.where(valid,2*amp,np.nan),
                           np.where((joint>.05).sum(0)>=2,diff,np.nan)))


def evidence(label, front):
    """Test actual image motion, never count a jump across a missing interval."""
    if label not in DYNAMIC:
        return ''
    v, c = front[2:]
    visible = c > .05
    gaps = np.cumsum(~visible,axis=0)
    ok = visible[:-3] & (gaps[3:]==gaps[:-3])
    movement = norm(v[3:]-v[:-3])
    if label == '挥手':
        ok = ok[:,:2] & (v[3:,:2,1] < .18)
        movement = movement[:,:2]
    elif label != '开合跳':
        ok, movement = ok[:,2:], movement[:,2:]
    if not (ok.sum(0) >= 2).any():
        return '连续关节观测不足'
    threshold = .063 if label == '挥手' else .046
    if not ((ok & (movement > threshold)).sum(0) >= 2).any():
        return '未见足够的连续' + ('手腕' if label == '挥手' else '肢体') + '运动'
    return ''


def detail(starts, windows, front, visible, angles):
    """Frame descriptions use the nearest window centre, not the full-clip class."""
    _, _, v, c = front
    n = len(v)
    centres = starts + (min(n,48)-1)/2
    frames = np.arange(n)
    labels = windows[np.searchsorted((centres[1:]+centres[:-1])/2, frames)]
    text = np.where(visible, labels, '未锁定').astype('<U24')
    squat = (labels=='深蹲') & visible & np.isfinite(angles[:,2:4]).all(1)
    flex = angles[:,2:4].mean(1)
    text[squat] = '深蹲 · 过渡'
    text[squat & (flex < 25)] = '深蹲 · 近直立'
    text[squat & (flex > 80)] = '深蹲 · 屈膝较深'
    contiguous = squat[:-2] & squat[1:-1] & squat[2:]
    delta = flex[2:]-flex[:-2]
    text[1:-1][contiguous & (delta > 6)] = '深蹲 · 下蹲'
    text[1:-1][contiguous & (delta < -6)] = '深蹲 · 起身'
    for i, side in enumerate(('左','右')):
        hand = (labels=='挥手') & visible & (c[:,i]>.05) & (c[:,1-i]>.05)
        text[hand & (v[:,i,1] < v[:,1-i,1]-.25)] = '挥手 · '+side+'手较高'
        lift = (labels=='交替抬膝') & visible & (c[:,2:4]>.05).all(1)
        text[lift & (v[:,2+i,1] < v[:,3-i,1]-.13)] = '交替抬膝 · '+side+'膝较高'
    jack = (labels=='开合跳') & visible & np.isfinite(angles[:,4:6]).all(1)
    text[jack & (angles[:,4:6].mean(1)>95)] = '开合跳 · 展开'
    text[jack & (angles[:,4:6].mean(1)<45)] = '开合跳 · 收拢'
    return text
