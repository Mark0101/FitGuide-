# FitGuide R8: imports scoped to the bundled FocusPose Studio 6.3 core.
"""Lightweight temporal lifting network and few-example action classifier (NumPy)."""
import numpy as np
from . import biomech
from . import frontal
from .target import smooth, norm, unit

SWAP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15])
EDGES = np.array([(5,7),(7,9),(6,8),(8,10),(11,13),(13,15),(12,14),(14,16),
                  (5,6),(11,12),(5,11),(6,12)])
INC = (np.eye(17)[EDGES[:, 1]] - np.eye(17)[EDGES[:, 0]]).astype('f')


def features(pos, conf):
    """Multiscale temporal filters. Future context is allowed for offline clips."""
    t = np.arange(len(pos))
    at = lambda offset: pos[(t+offset).clip(0, len(t)-1)]
    slow = smooth(pos, 4)
    channels = [pos, .65*slow, 1.1*(at(2)-at(-2)), .55*(at(5)-at(-5)),
                1.3*(pos-slow), (conf[..., None]-.5)*.24]
    return np.concatenate(channels, -1).reshape(len(pos), -1).astype('f')


def initial_pose(pos):
    return np.pad(pos, ((0,0), (0,0), (0,1))).astype('f')


def supervision(pre, y, w):
    """Apply mirror augmentation jointly to input, target and reliability."""
    pairs = []
    for flip in [False, True]:
        pos, conf = pre['pos'], pre['conf']
        target, mask = y, w
        if flip:
            pos = pos[:, SWAP] * [-1., 1.]
            conf = conf[:, SWAP]
            target = y[:, SWAP] * [-1., 1., 1.]
            mask = w[:, SWAP]
        valid = (mask.sum(1) > 0) & pre['usable']
        pairs.append((features(pos,conf)[valid], initial_pose(pos)[valid],
                      target[valid].astype('f'), mask[valid].astype('f')))
    return tuple(np.concatenate(x) for x in zip(*pairs))


def forward(x, model):
    h1 = np.tanh(x @ model['w1'] + model['b1'])
    h2 = np.tanh(h1 @ model['w2'] + model['b2'])
    return h1, h2, (h2 @ model['w3'] + model['b3']).reshape(-1,17,3)


def fit_lifter(examples, epochs=28, base=None, seed=987, verbose=True):
    """Train a residual 3D regressor with confidence-weighted Huber and bone losses."""
    X, init, Y, W = (np.concatenate(arr) for arr in zip(*examples))
    if len(X) < 12:
        raise ValueError('三维训练数据不足')
    rng = np.random.default_rng(seed)
    dim = [X.shape[1], 160, 112, 51]
    model = {}
    if base is None:
        model['mean'] = X.mean(0)
        for j,(a,b) in enumerate(zip(dim,dim[1:]), 1):
            model[f'w{j}'] = rng.normal(0, (.18 if j==3 else 1.15)/np.sqrt(a), (a,b)).astype('f')
            model[f'b{j}'] = np.zeros(b, dtype='f')
    else:
        model = {k:base[k].copy() for k in ('mean','w1','b1','w2','b2','w3','b3')}
    X -= model['mean']
    first, second, step = {}, {}, 0
    for epoch in range(epochs):
        order, error, total = rng.permutation(len(X)), 0., 0.
        lr = (.00045 if base is not None else .002) * (.15+.85*np.cos(epoch*np.pi/(2*epochs))**2)
        for off in range(0, len(X), 192):
            idx = order[off:off+192]
            x = X[idx]
            h1, h2, res = forward(x,model)
            d = init[idx] + res - Y[idx]
            w = W[idx, :, None]
            error += (norm(d) * w[...,0]).sum()
            total += w.sum()
            # Derivatives of two masked, componentwise Huber penalties.
            edge_w = np.minimum(w[:,EDGES[:,0]], w[:,EDGES[:,1]])
            g = np.clip(d, -.11, .11) * w
            g += .32 * (INC.T @ (np.clip(INC @ d, -.11, .11) * edge_w))
            g = g.reshape(len(x),-1) / (w.sum()+1.e-8)
            d2 = (g @ model['w3'].T) * (1 - h2*h2)
            d1 = (d2 @ model['w2'].T) * (1 - h1*h1)
            grads = dict(w3=h2.T@g, b3=g.sum(0), w2=h1.T@d2, b2=d2.sum(0),
                         w1=x.T@d1, b1=d1.sum(0))
            step += 1
            for k, grad in grads.items():
                first[k] = .9*first.get(k, 0) + .1*grad
                second[k] = .999*second.get(k, 0) + .001*grad**2
                model[k] -= lr * (first[k]/(1-.9**step)) / (np.sqrt(second[k]/(1-.999**step)) + 1e-8)
        if verbose and (epoch == 0 or (epoch+1) % 5 == 0 or epoch+1 == epochs):
            print(f'epoch {epoch+1}/{epochs} 伪标签加权平均关节误差 {error/total:.4f}', flush=True)
    return model


def lift(pre, model, prior=None, blend=0.):
    pos, conf = pre['pos'], pre['conf']
    # Mirror ensemble helps with left / right bias.
    pred = initial_pose(pos) + forward(features(pos, conf)-model['mean'], model)[2]
    mirrored = pos[:,SWAP]*[-1.,1.]
    second = initial_pose(mirrored) + forward(features(mirrored, conf[:,SWAP])-model['mean'], model)[2]
    pred = .5 * (pred + second[:,SWAP]*[-1.,1.,1.])
    if blend:
        if prior is None or prior.shape != pred.shape or not np.isfinite(prior).all():
            raise ValueError('启用融合需要视频入口导出的有效 mp3d')
        centered = prior - prior[:,11:13].mean(1,keepdims=True)
        length = norm(centered[:,5:7].mean(1))
        good = (norm(prior) > 1e-6) & pre['vis']
        ok = good[:, [5,6,11,12]].all(1) & (length > .2) & (length < .9)
        est = centered / np.maximum(length[:,None,None], .2)
        gate = blend * good * ok[:, None] * (norm(est) < 3.5)
        pred += (est - pred) * gate[...,None]
    pred = smooth(pred)
    pred -= pred[:,11:13].mean(1, keepdims=True)
    result = pred / np.maximum(.5, norm(pred[:, 5:7].mean(1))[:,None,None])
    result[~pre['usable']] = np.nan
    return result


def describe(pose):
    """3D joint positions, bone directions and flexion angles over time."""
    a = pose
    bones = unit(INC @ a)
    bends = (bones[:, :8:2] * bones[:, 1:8:2]).sum(-1)
    z = np.column_stack([a[:,[0,5,6,7,8,9,10,13,14,15,16]].reshape(len(a), -1),
                         bones[:, :8].reshape(len(a), -1)*.55, bends])
    finite = np.isfinite(z).all(1)
    if not finite.any():
        return np.zeros(z.shape[1]*6)
    delta = np.abs(z[2:]-z[:-2])[finite[2:] & finite[:-2]]
    speed = delta.mean(0) if len(delta) else np.zeros(z.shape[1])
    z = z[finite]
    lo, hi = np.quantile(z,[.1,.9],axis=0)
    m = len(z)//2
    trend = z[m:].mean(0) - z[:max(1,m)].mean(0)
    return np.concatenate([z.mean(0), 1.7*z.std(0), lo, hi, 1.7*speed, .38*trend])


def dist2(x, y):
    return np.maximum((x*x).sum(-1,keepdims=True) + (y*y).sum(-1) - 2*x@y.T, 0.)


def uses_biomech(model):
    version = int(model.get('act_version', 1))
    if version not in (1, 2, 3, 4):
        raise ValueError(f'不支持的动作模型版本：{version}')
    return version >= 2


def _compressed_head(x, y, classes, width, alpha, target=256):
    """Refit a smaller kernel readout on widely spaced training centers."""
    counts = np.bincount(y, minlength=len(classes))
    want = np.minimum(counts, np.maximum(1, np.rint(target*np.sqrt(counts)/np.sqrt(counts).sum()).astype(int)))
    while want.sum() > target:
        for k in np.argsort(-want):
            if want[k] > 1:
                want[k] -= 1
                break
    while want.sum() < target:
        for k in np.argsort(-(counts-want)):
            if want[k] < counts[k]:
                want[k] += 1
                break
    rng = np.random.default_rng(92000)
    idx = np.concatenate([rng.choice(np.flatnonzero(y==k), n, replace=False)
                          for k,n in enumerate(want)])
    rng.shuffle(idx)
    center = x[idx]
    cc = np.exp(-dist2(center,center)/width)
    ct = np.exp(-dist2(center,x)/width)
    # Project the full kernel readout through the Nyström map, instead of
    # training a separate smaller classifier and losing cross-class geometry.
    projected = ct @ alpha
    beta = np.linalg.solve(cc + np.eye(len(idx)) * (1e-4 * np.mean(np.diag(cc))), projected)
    return center, beta, idx


def fit_actions(descriptors, labels, classes, *, kinematic=False, max_centers=0):
    """Class-balanced kernel ridge readout. Stores training descriptors, no RGB."""
    x = np.stack(descriptors).astype(float)
    y = np.asarray(labels)
    if len(classes) < 2 or set(y) != set(range(len(classes))):
        raise ValueError('请至少提供两类动作，每类都需要训练样本，编号从 0 连续递增')
    if kinematic:
        # Missing measurements should not pull the mean towards zero.
        count = np.maximum(np.isfinite(x).sum(0), 1)
        mu = np.nansum(x, axis=0) / count
        centered = np.where(np.isfinite(x), x-mu, 0.)
        sigma = np.maximum(np.sqrt((centered**2).sum(0) / count), .16)
        x = centered / sigma
    else:
        mu, sigma = x.mean(0), np.maximum(x.std(0), .16)
        x = (x-mu)/sigma
    d = dist2(x,x)
    width = max(1., np.median(d[d>1e-6]) if np.any(d>1e-6) else 1.)
    reg = .15 * np.bincount(y)[y] / (len(y)/len(classes))
    alpha = np.linalg.solve(np.exp(-d/width) + np.diag(reg), np.eye(len(classes))[y])
    head = dict(act_mu=mu, act_sd=sigma, act_X=x, act_a=alpha, act_width=width)
    if kinematic and max_centers and len(x) > max_centers:
        center, alpha, selected = _compressed_head(x, y, classes, width, alpha, max_centers)
        head.update(act_X=np.asarray(center,'f'), act_a=np.asarray(alpha,'f'),
                    act_selected=np.asarray(selected, np.int32))
    if kinematic:
        # Train in float64, deploy in float32. Cache the fixed half of dist2.
        head = {k:np.asarray(v, dtype='f') for k,v in head.items()}
        if 'act_selected' in head:
            head['act_selected'] = head['act_selected'].astype(np.int32, copy=False)
        head.update(act_version=np.int32(4 if x.shape[1] == 183 else 3 if x.shape[1] == 162 else 2), act_norm2=(head['act_X']**2).sum(1))
    return dict(head, classes=np.asarray(classes, str))


def classify(pose, chosen, model, signals=None, front=None, *, with_reason=False):
    reliable = True
    if uses_biomech(model):
        if signals is None:
            signals = biomech.signals(pose, (np.asarray(chosen).reshape(-1, 1) >= 0))
        reliable = biomech.enough_support(signals[1])
        desc = biomech.describe(*signals)
        if int(model['act_version']) >= 3:
            # The low-level pose-only API has no image evidence. Impute these
            # descriptors at their training mean, never synthesize observations.
            extra = frontal.describe(front) if front is not None else np.full(frontal.EXTRA_DIM,np.nan)
            # v3 stored the first 36 frontal descriptors before squat-scale cues.
            if int(model['act_version']) == 3:
                extra = np.concatenate((extra[:12],extra[19:31],extra[38:50]))
            desc = np.concatenate((desc,extra))
        x = (np.where(np.isfinite(desc), desc, model['act_mu']) - model['act_mu']) / model['act_sd']
        d = np.maximum((x @ x) + model['act_norm2'] - 2*(model['act_X'] @ x), 0.)
    else:
        x = (describe(pose)[None]-model['act_mu'])/model['act_sd']
        d = dist2(x,model['act_X'])[0]
    affinity = np.exp(-d/model['act_width'])
    logits = (affinity @ model['act_a'])*5.
    prob = np.exp(logits-logits.max())
    prob /= prob.sum()
    ok = (reliable and len(pose) >= 12 and (chosen>=0).mean() >= .50 and affinity.max() >= .16
          and prob.max() >= .5 and np.ptp(np.sort(prob)[-2:]) >= .12)
    best = str(model['classes'][prob.argmax()])
    reason = '' if ok else ('观测不足' if not reliable or len(pose)<12 or (chosen>=0).mean()<.5 else '类别证据不足')
    if int(model.get('act_version',1)) >= 3 and best in frontal.DYNAMIC:
        if front is None:
            reason = '缺少二维运动证据'
        elif reliable and len(pose)>=12 and (chosen>=0).mean()>=.5:
            reason = frontal.evidence(best,front) or reason
    result = (best if not reason else '不确定', prob)
    return (*result, reason) if with_reason else result
