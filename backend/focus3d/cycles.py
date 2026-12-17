"""Find directly supported, non-overlapping movement cycles in one tracked pose.

All angles come from the existing 20 Hz recognizer. No ground truth, action
labels in the input file or confidence-as-form scores are used here.
"""
import numpy as np
from .biomech import FPS
from .target import norm, smooth
from .student import SWAP

# name: (first paired angle column, minimum excursion, minimum period,
#        peak description, scalar trace, start/turn/return captions)
SPECS = {
    '深蹲': (2, 16., 12, '屈膝峰值', '双膝平均屈曲', ('起始','最低点','还原')),
    '开合跳': (4, 35., 9, '上臂抬角峰值', '双臂平均抬角', ('收拢','展开','收拢')),
    '交替抬膝': (6, 30., 9, '两侧抬腿峰值均值', '大腿抬角：左减右', ('右高','左高','右高')),
    '行走': (2, 23., 9, '两膝屈曲峰值均值', '膝屈曲：左减右', ('右屈','左屈','右屈')),
    '跑步': (2, 26., 7, '两膝屈曲峰值均值', '膝屈曲：左减右', ('右屈','左屈','右屈')),
    '挥手': (0, 16., 6, '挥动肘角行程', '挥动侧肘屈曲', ('展开','屈肘','展开')),
}
ALTERNATE = ('交替抬膝','行走','跑步')
PHASES = 21


def stretches(mask):
    """Half-open intervals of true observations, including singleton clips."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype('i1')))
    return zip(edges[::2],edges[1::2])


def labels_for_frames(out):
    n = len(out['pose'])
    centers = out['start_frame'] + (min(48,n)-1)/2
    return out['window_action'][np.searchsorted((centers[:-1]+centers[1:])/2, np.arange(n))]


def _turns(x, excursion):
    """Directional hysteresis. A peak needs measured travel on *both* sides."""
    valley = top = 0
    up = False
    for i,v in enumerate(x):
        if not up:
            if v < x[valley]:
                valley = i
            if v-x[valley] >= excursion:
                top, up = i, True
        else:
            if v > x[top]:
                top = i
            if x[top]-v >= excursion:
                yield int(top)
                valley, up = i, False


def _cycles(x, action):
    _, gap, shortest, *_ = SPECS[action]
    tops = list(_turns(x, gap))
    if not tops:
        return
    # Pauses at rest belong to neither peak. Split at the centre of a
    # contiguous trough instead of an arbitrary frame of the pause.
    lows = []
    for lo,hi in zip([0]+tops,tops+[len(x)-1]):
        j = lo+np.argmin(x[lo:hi+1])
        tol = min(4., .06*(max(x[lo],x[hi])-x[j]))
        a = b = j
        while a>lo and x[a-1] <= x[j]+tol:
            a -= 1
        while b<hi and x[b+1] <= x[j]+tol:
            b += 1
        lows.append(int((a+b)//2))
    for a,p,b in zip(lows,tops,lows[1:]):
        if b-a < shortest or b-a > 9*FPS or min(p-a,b-p)<max(3,.16*(b-a)):
            continue
        depth = x[p]-max(x[a],x[b])
        if depth < gap*.92 or abs(x[a]-x[b]) > max(10.,.34*depth):
            continue
        if action in ALTERNATE and (x[p] < .29*gap or max(x[a],x[b]) > -.29*gap):
            continue
        # 正面机位的膝关节屈曲估计常带 30–45° 基线偏移；站立上限按动作放宽，
        # 仍保留最小幅度和起止不对称约束（侧面旧阈值 38 会把整段正面深蹲全部滤掉）。
        top = 52 if action=='深蹲' else 45
        if action in ('深蹲','开合跳') and (max(x[a],x[b]) > top or
                                            abs(x[a]-x[b]) > .20*depth+2):
            continue
        # Do not count an edge that cuts off a fast-moving limb mid-cycle.
        if (a==0 and abs(x[1]-x[0])>.085*depth) or (b==len(x)-1 and abs(x[-2]-x[-1])>.085*depth):
            continue
        yield a,p,b


def phase_frames(a,p,b):
    return np.interp(np.linspace(0,2,PHASES),[0,1,2],[a,p,b])


def _feature_row(out, action, side, pair, x, ok, a, p, b):
    """a,p,b are global indices; x is the smoothed local cycle."""
    t = phase_frames(a,p,b)
    curve = np.interp(t,np.arange(a,b+1),x)
    near = lambda j: slice(max(j-1,a),min(j+2,b+1))
    around = lambda j: np.median(pair[near(j)][ok[near(j)]],axis=0)
    start,peak,end = (around(j) for j in (a,p,b))
    values = {'period':(b-a)/FPS, 'split':100*(p-a)/(b-a)}
    if action == '挥手':
        values['amplitude'] = x[p-a] - .5*(x[0]+x[-1])
        values['arm'] = np.median(out['angle_deg'][a:b+1,4+side][ok[a:b+1]])
    else:
        if action in ALTERNATE:
            # Each side has a different peak; never treat alternation as a fault.
            peak = np.array([peak[0],(start[1]+end[1])/2])
        else:
            values['return'] = end.mean()
            # Keep direction for a concrete left/right correction, while the
            # learned metric remains the non-negative peak difference.
            values['left'] = peak[0]
            values['right'] = peak[1]
        values['amplitude'] = peak.mean()
        values['balance'] = abs(peak[0]-peak[1])
    lean_all = out['torso_deg'][:,0]
    lean = lean_all[a:b+1][ok[a:b+1]]
    values['sway'] = np.percentile(lean,95)-np.percentile(lean,5)
    # Remember the directly observed extreme so advice can point to that frame.
    lean_local = lean_all[a:b+1]
    centre = np.median(lean)
    visible = np.flatnonzero(ok[a:b+1])
    sway_focus = int(a+visible[np.argmax(np.abs(lean_local[visible]-centre))])
    if action == '深蹲':
        tilt = out['torso_deg'][:,1]
        local = lambda j: np.median(tilt[near(j)][ok[near(j)]])
        values['incline'] = local(p) - .5*(local(a)+local(b))
    if action == '开合跳':
        feet = out['pose'][:,15:17]
        def width(j):
            f = feet[near(j)][ok[near(j)]]
            return np.median(norm(f[:,0]-f[:,1]))
        values['spread'] = width(p)-.5*(width(a)+width(b))
    shoulders = out['pose'][a:b+1,5:7,:2][ok[a:b+1]]
    width = np.median(norm(shoulders[:,0]-shoulders[:,1]))
    return dict(start=int(a), peak=int(p), end=int(b), side=('左','右')[side] if side is not None else '',
                values={k:float(v) for k,v in values.items()}, curve=curve, view=float(width),
                coverage=float(ok[a:b+1].mean()), sway_focus=sway_focus)


def example_pose(out, row):
    """Training only. Canonicalize the waving side; omit unseen joints."""
    t = phase_frames(row['start'],row['peak'],row['end']).round().astype(int)
    p = np.where(out['observed'][t,:,None], out['pose'][t], np.nan)
    if row['side']=='右':
        p = p[:,SWAP] * [-1,1,1]
    return p


def measure(out, action):
    """Return qualified repetitions plus an explanation if none are usable."""
    if action not in SPECS:
        return [], '未识别到支持逐次分析的周期动作'
    if not all(k in out for k in ('angle_deg','torso_deg','window_action')):
        return [], '需要带关节角和躯干输出的新版动作权重'
    if int(out['fps']) != FPS:
        raise ValueError('纠正模型只接受 20 Hz 关键点')
    k, _, shortest, *_ = SPECS[action]
    ang = out['angle_deg']
    pair = ang[:,k:k+2].astype(float)
    obs = out['observed']
    local = labels_for_frames(out)==action
    if local.sum()<shortest+1:
        return [], f'没有足够的「{action}」识别窗口，请核对动作与示范类型'
    target = local & (out['chosen'][:,0]>=0) & (out['quality']>=.24)
    trunk = obs[:,[5,6,11,12]].all(1) & np.isfinite(out['torso_deg'][:,:2]).all(1)
    rows = []
    # Never bridge a target loss, class change or an uncertain window.
    for left,right in stretches(target):
        if right-left < shortest+1:
            continue
        side = None
        if action=='挥手':
            raised = (ang[left:right,4:6]>50) & np.isfinite(pair[left:right])
            side = int(np.argmax(raised.sum(0)))
            signal = pair[:,side]
            support = trunk & np.isfinite(signal) & (ang[:,4+side]>45)
            support &= obs[:,[5+side,7+side,9+side]].all(1)
        else:
            signal = pair[:,0]-pair[:,1] if action in ALTERNATE else pair.mean(1)
            required = ([7,8,15,16] if action=='开合跳' else
                        [13,14] if action=='交替抬膝' else [13,14,15,16])
            support = trunk & np.isfinite(pair).all(1) & obs[:,required].all(1)
            if action=='开合跳':
                support &= np.isfinite(out['pose'][:,15:17]).all((1,2))
        ok = target & support
        mask = ok[left:right].copy()
        # A single bracketed joint miss can be smoothed, but it may not
        # supply an extremum or count towards the coverage requirement.
        mask[1:-1] |= mask[:-2] & mask[2:]
        for lo,hi in stretches(mask):
            lo,hi = int(lo+left),int(hi+left)
            if hi-lo < shortest+1:
                continue
            seen = np.flatnonzero(ok[lo:hi])+lo
            raw = np.interp(np.arange(lo,hi),seen,signal[seen])
            x = smooth(raw)
            for a,p,b in _cycles(x,action):
                if not ok[[lo+a,lo+p,lo+b]].all() or ok[lo+a:lo+b+1].mean()<.80:
                    continue
                # Reject impulses that have no sustained support near the peak.
                if min(raw[p-1],raw[p+1]) < max(x[a],x[b]) + .32*(x[p]-max(x[a],x[b])):
                    continue
                row = _feature_row(out,action,side,pair,x[a:b+1],ok,lo+a,lo+p,lo+b)
                rows.append(row)
    return rows, '' if rows else '未找到起点、峰值和还原均清楚的完整周期；请保留起止姿势并避免遮挡'
