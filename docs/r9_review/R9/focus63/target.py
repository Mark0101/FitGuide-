# FitGuide R8: imports scoped to the bundled FocusPose Studio 6.3 core.
"""Single-view, single-target association. No ground-truth ID is consumed here."""
from collections import deque
import numpy as np

BODY = [5, 6, 11, 12]
MIN_SCORE = .34


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-8)


def validate(d, views):
    xy, app, seed = (np.asarray(d[k]) for k in ('xy', 'app', 'seed_idx'))
    if (xy.ndim != 5 or xy.shape[1] != views or xy.shape[-2:] != (17, 3)
            or min(xy.shape) < 1 or app.shape != xy.shape[:3] + (16,)
            or seed.shape != (views,) or seed.dtype.kind not in 'iu'
            or (seed < 0).any() or (seed >= xy.shape[2]).any()):
        raise ValueError(f'需要 {views} 路 xy[T,V,K,17,3]、app[T,V,K,16] 和首帧 seed_idx[V]')
    if (not np.isfinite(xy).all() or not np.isfinite(app).all()
            or np.any((xy[..., 2] < 0) | (xy[..., 2] > 1))):
        raise ValueError('坐标和外观必须有限，分数范围为 0 到 1')
    if float(d.get('fps', 20)) != 20:
        raise ValueError('请先重采样到 20 fps')
    return xy.astype(float), unit(app.astype(float)), seed


def track(xy, app, seed, mode='full', *, kinematic=True, recover_long_gap=False):
    """Return per-frame candidate index, confidence and measured keypoints.

    Keep the initial positive and negative appearance templates immutable.
    During overlap, require the best association to beat the runner-up.
    Only trusted matches may update the short-term appearance memory.
    """
    T, K = xy.shape[:2]
    vis = xy[..., 2] >= MIN_SCORE
    torso = vis[:, :, BODY]
    valid = (vis.sum(-1) >= 6) & (torso.sum(-1) >= 3)
    if not valid[0, seed]:
        raise ValueError('首帧目标至少需 6 个清晰关节，其中肩、髋至少 3 个')
    pts = xy[..., :2]
    if mode == 'nearest':
        center = (pts[:, :, BODY] * torso[..., None]).sum(2) / np.maximum(torso.sum(2)[..., None], 1)
    torso_score = xy[:, :, BODY, 2] * torso
    length = norm(pts[:, :, 5:7] - pts[:, :, 11:13])
    pairs = torso[:, :, :2] & torso[:, :, 2:]
    scale = np.maximum((length * pairs).sum(2) / np.maximum(pairs.sum(2), 1), 5.)
    anchor = app[0, seed].copy()
    slots = np.arange(K)
    rivals = app[0, valid[0] & (slots != seed)]
    has_color = norm(app) > .1
    seed_sim = app @ anchor
    other_sim = (app @ rivals.T).max(2) if len(rivals) else np.zeros((T,K))
    trusted = deque(maxlen=18)
    memory = anchor.copy()
    selected, q = np.full(T, -1, int), np.zeros(T)
    selected[0], q[0] = seed, 1.
    last, slot, velocity = 0, seed, np.zeros(2)
    size = scale[0, seed]
    for t in range(1, T):
        dt = t - last
        recover = recover_long_gap and mode == 'full' and dt > 16
        if not valid[t].any() or (dt > 16 and mode != 'nearest' and not recover):
            continue
        if mode == 'nearest':
            k = np.argmin(np.where(valid[t], norm(center[t] - center[last, slot]), np.inf))
            q[t] = 1.
        else:
            # Match using only shared landmarks. A missing shoulder must not move the center.
            shared = vis[t] & vis[last, slot]
            dif = pts[t] - pts[last, slot]
            w = np.minimum(torso_score[t], torso_score[last, slot])
            shift = (dif[:, BODY] * w[..., None]).sum(1) / np.maximum(w.sum(1)[:, None], 1e-6)
            motion = norm(shift - velocity * min(dt, 4)) / size
            residual = np.minimum(norm(dif - shift[:, None]) / size, .7)
            shape = (residual * shared).sum(1) / np.maximum(shared.sum(1), 1)
            drift = np.abs(np.log(scale[t] / size))
            # A rival penalty applies only if the rival is more similar than the seed.
            sim, alt = seed_sim[t], other_sim[t]
            look = 1 - .64 * sim - .36 * (app[t] @ memory) + .65 * np.maximum(alt - sim, 0)
            look = np.where(has_color[t] & has_color[0, seed], look, .13)
            if mode == 'motion':
                look = np.zeros(K)
            # Do not extrapolate one velocity indefinitely. After an occlusion,
            # compare the candidate to several earlier, trusted poses as well.
            if dt >= 5 and mode in ('full','always','no_rivals'):
                motion = np.minimum(motion, norm(shift) / size)
                history = np.asarray(trusted, dtype=int)[::2]
                if len(history):
                    prev = selected[history]
                    same = vis[t, :, None] & vis[history,prev]
                    delta = pts[t, :, None] - pts[history,prev]
                    mask = same[:, :, BODY]
                    origin = (delta[:,:,BODY]*mask[..., None]).sum(2) / np.maximum(mask.sum(2)[...,None],1)
                    dev = np.minimum(norm(delta - origin[:,:,None]) / size, .7)
                    similarity = (dev * same).sum(2) / np.maximum(same.sum(2), 1)
                    similarity[same.sum(2) < 8] = np.inf
                    shape = .35*shape + .65*np.minimum(shape, similarity.min(1))
                if kinematic:
                    # A squatting torso can move far vertically without the feet
                    # translating. Require both ankles, appearance and shared pose.
                    foot_shift = np.where(shared[:, 15:17].all(1),
                                          norm(dif[:, 15:17]).max(1) / size, np.inf)
                    if len(history):
                        recent = (last - history <= 8) & same[:, :, 15:17].all(2)
                        dist = norm(delta[:, :, 15:17]).max(2) / size
                        foot_shift = np.minimum(foot_shift, np.where(recent, dist, np.inf).min(1))
                    supported = ((foot_shift < .25) & (shape < .43) & (look < .21)
                                 & (abs(shift[:, 0]) < .35 * size))
                    anchored = np.hypot(shift[:, 0], .22 * shift[:, 1]) / size
                    motion = np.where(supported, np.minimum(motion, anchored), motion)
            relax = 1 + .14 * (min(dt, 17) - 1)
            cost = (1.55 * motion + 1.48 * shape) / relax + .50 * drift + .73 * look
            if kinematic and len(rivals) and mode == 'full':
                # A large articulation discontinuity is riskier on a lookalike.
                cost += (alt >= sim - .01) * np.maximum(shape - .23, 0.) / relax
            cost += .08 * (1 - vis[t].mean(-1))
            cost[~valid[t] | (motion > .41 * relax) | (drift > .58)] = np.inf
            cutoff = .84 if dt < 5 else .73
            gap_min = .095 + .012 * min(dt, 6)
            if recover:
                # Long gaps must not become a free pass for a similar shirt.
                cutoff *= .62
                gap_min = .35
                cost[~has_color[t] | ~has_color[0, seed] | (look >= .18)
                     | (sim < .82) | (alt >= sim - .12)
                     | (norm(shift) / size >= .35) | (shape >= .28)] = np.inf
            if not (cost <= cutoff).any():
                continue
            # A target can disappear while another person is still in view.
            # Compare against paths owned by *other* detections at the last
            # confirmed frame. This prevents a sole survivor winning by default.
            if mode in ('full', 'always') and K > 1:
                for back in range(last, max(last-3, -1), -1):
                    others = valid[back] & (slots != selected[back])
                    if selected[back] < 0 or not others.any():
                        continue
                    h = t - back
                    common = vis[t, :, None] & vis[back, others]
                    off = pts[t, :, None] - pts[back, others]
                    cw = common[:, :, BODY]
                    delta = (off[:, :, BODY]*cw[..., None]).sum(2) / np.maximum(cw.sum(2)[..., None], 1)
                    path = norm(delta) / size
                    diff = np.minimum(norm(off - delta[:, :, None]) / size, .7)
                    post = (diff * common).sum(2) / np.maximum(common.sum(2), 1)
                    col = 1 - app[t] @ app[back, others].T
                    col = np.where(has_color[t, :, None] & has_color[back, others], col, .13)
                    alt_scale = abs(np.log(scale[t, :, None] / scale[back, others]))
                    h = min(h, 17) if recover else h
                    neg = (1.55*np.maximum(path-.135*h, 0) + 1.48*post) / (1+.14*(h-1))
                    neg += .5*alt_scale + .73*col
                    neg[common.sum(2) < 6] = np.inf
                    cost[neg.min(1) + .032 + .013 * min(dt-1, 6) < cost] = np.inf
                    break
            order = np.argsort(cost)
            k = order[0]
            if not np.isfinite(cost[k]) or cost[k] > cutoff:
                continue
            gap = cost[order[1]] - cost[k] if K > 1 else np.inf
            if mode != 'always' and gap < gap_min:
                continue
            q[t] = np.clip((1 - .75 * cost[k] / cutoff) * min(1., .5 + gap), .05, 1)
            velocity = .55 * velocity + .45 * shift[k] / dt
            if q[t] > .63 and look[k] < .23:
                memory = unit(.91 * memory + .09 * app[t, k])
            size = .8 * size + .2 * scale[t, k]
        if q[last] >= .44:
            trusted.append(last)
        selected[t], last, slot = k, t, k
    meas = xy[np.arange(T), np.maximum(selected, 0)].copy()
    meas[selected < 0] = 0
    return dict(idx=selected, q=q, meas=meas)


def tracks(data, views, mode='full', *, kinematic=True, recover_long_gap=False):
    xy, app, seeds = validate(data, views)
    return [track(xy[:, v], app[:, v], seeds[v], mode, kinematic=kinematic,
                  recover_long_gap=recover_long_gap) for v in range(views)]


def interp(x, valid, default=0.):
    """Linear gap filling, with constant extrapolation at sequence boundaries."""
    t = np.arange(len(x))
    if not valid.any():
        return np.full_like(x, default, dtype=float)
    return np.stack([np.interp(t, t[valid], col[valid]) for col in x.T], axis=-1)


def smooth(x, radius=1):
    if radius == 0:
        return x
    a = np.pad(x, [(radius, radius)] + [(0, 0)] * (x.ndim-1), mode='edge')
    return sum((radius + 1 - abs(j)) * a[j+radius:j+radius+len(x)]
               for j in range(-radius, radius+1)) / (radius+1)**2


def prepare(tr):
    """Register the skeleton before interpolation, keeping the observation mask."""
    m = tr['meas']
    vis = m[..., 2] >= MIN_SCORE
    xy = m[..., :2]
    core = vis[:, BODY].all(1)
    pelvis = xy[:, 11:13].mean(1)
    s = norm(xy[:, 5:7].mean(1) - pelvis)
    core &= s > 4.
    if core.sum() == 0:
        pairs = vis[:, 5:7] & vis[:, 11:13]
        s = (norm(xy[:, 5:7] - xy[:, 11:13]) * pairs).sum(1) / np.maximum(pairs.sum(1), 1)
        core = (s > 4.) & pairs.any(1)
    if not core.any():
        raise ValueError('无法估计躯干长度，请选取肩髋清晰的片段')
    typical = np.median(s[core])
    s = smooth(interp(s[:, None], core).clip(typical*.7, typical*1.4), 4)
    hips = vis[:, 11:13].all(1)
    if hips.any():
        root = interp(pelvis, hips)
    else:
        root = interp((xy[:, 11:13] * vis[:, 11:13, None]).sum(1), vis[:, 11:13].any(1))
    pos = (xy - root[:, None]) / s[:, None]
    vis &= norm(pos) < 3.6
    # Reject isolated joint jumps, then re-interpolate from preserved observations.
    loc = np.stack([interp(p, v) for p, v in zip(pos.transpose(1, 0, 2), vis.T)], 1)
    vis &= norm(pos - smooth(loc)) < .32
    pos = np.stack([interp(p, v) for p, v in zip(pos.transpose(1, 0, 2), vis.T)], 1)
    pos -= pos[:, 11:13].mean(axis=1, keepdims=True)
    pos = smooth(pos)
    support = np.flatnonzero(tr['idx'] >= 0)
    t = np.arange(len(m))
    a = np.searchsorted(support, t)
    prev = support[np.maximum(0, a-1)]
    nxt = support[np.minimum(len(support)-1, a)]
    usable = (tr['idx'] >= 0) | ((nxt - prev <= 9) & (nxt > t) & (prev < t))
    return dict(pos=pos, vis=vis, conf=vis*m[..., 2]*tr['q'][:, None], usable=usable)
