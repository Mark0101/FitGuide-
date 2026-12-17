"""Reproducible *keypoint* simulation for a controlled two-camera experiment.

World axes are right-handed, +X to the right, +Y up, +Z towards the camera
side. The floor is Y=0. Camera coordinates are right, down, forward. Units
are metres, pixels and 20 Hz samples. All landmarks use COCO-17 order.
There are no rendered images or learned detector errors in this simulation.
"""
import numpy as np

LABELS = ("站立", "挥手", "深蹲", "交替抬膝", "开合跳")


def _cameras(rng, count=2):
    """Place `count` pinhole cameras on a short arc facing the target."""
    views = []
    for side in np.linspace(-1., 1., max(2, int(count))):
        theta = side * np.deg2rad(rng.uniform(14, 32))
        distance = rng.uniform(5.0, 6.4)
        center = np.array([distance * np.sin(theta), rng.uniform(1.15, 2.0),
                           distance * np.cos(theta)])
        front = np.array([rng.uniform(-.25, .25), 1., 0.]) - center
        front /= np.linalg.norm(front)
        right = np.cross(front, [0., 1., 0.])
        right /= np.linalg.norm(right)
        rotation = np.stack((right, np.cross(front, right), front))
        f = rng.uniform(900., 1150.)
        K = np.array([[f, 0., 640.], [0., f, 360.], [0., 0., 1.]])
        views.append(K @ np.column_stack((rotation, -rotation @ center)))
    return np.stack(views)


def _person(rng, t, action, x, z, walking=False, *, front=None):
    """Forward kinematics. Camera and path parameters do not depend on label."""
    sin, cos = np.sin, np.cos
    height = rng.uniform(.88, 1.09)
    thigh, shin, torso, humerus, forearm = (
        np.array([.44, .428, .515, .294, .256]) * rng.uniform(.95, 1.05, 5))
    hip, shoulder = rng.uniform(.08, .107), rng.uniform(.167, .212)
    preferred = rng.choice((-1, 1))
    phase = rng.uniform(0., 2 * np.pi)
    speed = rng.uniform(.81, 1.18)
    yaw = np.deg2rad(rng.uniform(-43., 43.)) + .13 * sin(3. * t + phase)
    if walking:
        yaw += .95 * np.sign(x[-1] - x[0])
    amplitude, arm_drive = 1., 1.
    if front is not None:
        angle, amplitude, arm_drive, rate = front
        yaw = np.deg2rad(angle) + .055 * sin(3. * t + phase)
        speed *= rate
    cycle = 2 * np.pi * speed * t
    breath = sin(2. * t + phase)
    zero = np.zeros_like(t)
    squat = .5 - .5 * cos(.61 * cycle + phase) if action == 2 else zero
    jack = .5 - .5 * cos(.9 * cycle + phase) if action == 4 else zero
    march = sin(.93 * cycle + phase) if action == 3 or walking else zero
    squat *= amplitude
    march *= amplitude
    jack *= amplitude
    lean = .035 + .024 * breath + .57 * squat
    bend = .075 + 1.28 * squat
    lower = .07 + .39 * squat
    spread = .04 + .48 * jack
    jump = .118 * sin(.9 * cycle + phase)**2 if action == 4 else zero
    pelvis = np.stack((.017 * breath - .04 * march,
                       .082 + (thigh * cos(bend) + shin * cos(lower)) * cos(spread)
                       + jump + .022 * march**2,
                       shin * sin(lower) - thigh * sin(bend)), axis=-1)
    chest = pelvis + torso * np.stack((zero, cos(lean), sin(lean)), axis=-1)
    joints = np.empty((len(t), 17, 3))
    head = chest + np.stack((zero, .21 * cos(.6 * lean),
                             .025 + .21 * sin(.6 * lean)), axis=-1)
    joints[:, 0] = head + [0., -.014, .097]
    for k, side in enumerate((1, -1)):  # anatomical left, right
        joints[:, 1+k] = head + [.033 * side, .02, .076]
        joints[:, 3+k] = head + [.078 * side, .01, -.007]
        joints[:, 5+k] = chest + [shoulder * side, 0., 0.]
        joints[:, 11+k] = pelvis + [hip * side, 0., 0.]
        lift = np.maximum(0., side * march)
        a = bend + 1.44 * lift
        b = lower + .17 * lift
        if walking:
            a = bend + .36 * side * march + .17 * lift
            b = lower - .31 * side * march + .44 * lift
        for idx, length, angle in ((13, thigh, a), (15, shin, -b)):
            delta = np.stack((side * sin(spread) * cos(angle),
                              -cos(spread) * cos(angle), sin(angle)), axis=-1)
            joints[:, idx+k] = joints[:, idx+k-2] + length * delta
        arm = .105 + .04 * breath + 2.87 * jack
        elbow = arm - .108 + .14 * jack
        swing = -.07 + .046 * breath + arm_drive * (1.46 * squat - .5 * side * march)
        reach = swing + .19 + .52 * np.abs(march)
        if action == 1 and side == preferred:
            arm = 1.79 + .19 * amplitude * sin(cycle + phase)
            elbow = np.pi + .6 * amplitude * sin(1.72 * cycle + phase)
            swing, reach = zero + .12, zero - .2
        for idx, length, out, fwd in ((7, humerus, arm, swing),
                                      (9, forearm, elbow, reach)):
            delta = np.stack((side * sin(out), -cos(out) * cos(fwd),
                              cos(out) * sin(fwd)), axis=-1)
            joints[:, idx+k] = joints[:, idx+k-2] + length * delta
    c, s = cos(yaw)[:, None], sin(yaw)[:, None]
    X, Y, Z = joints.transpose(2, 0, 1)
    world = height * np.stack((c*X + s*Z, Y, c*Z - s*X), axis=-1)
    world[:, :, 0] += x[:, None]
    world[:, :, 2] += z[:, None]
    return world


def make_scene(seed: int, action: int, frames=48, hard=False, mimic=False, views=2, *, front=None):
    """One target and two distractors, independently shuffled per view/frame.

    P[2,3,4] projects homogeneous world points. xy[T,2,3,17,3] contains
    (u,v,score), app[T,2,3,16] contains L1-normalized appearance signatures.
    Missing observations are zero. Use seed_idx[2] on frame 0. Only for
    supervision/scoring: ids[T,2,3] (target 0, missing -1), xyz[T,17,3]
    and scalar label. Hard clips also contain a short camera-0 target gap.
    """
    if action not in range(len(LABELS)) or frames < 2 or not 2 <= int(views) <= 6:
        raise ValueError("Expected label in 0..4, at least two frames and 2..6 views")
    rng = np.random.default_rng(seed)
    P = _cameras(rng, views)
    if front is not None:
        # Camera 0 is directly in front; keep the other views for supervision.
        distance = rng.uniform(4.5, 6.5)
        K = np.array([[1010., 0, 640], [0, 1010., 360], [0, 0, 1]])
        P[0] = K @ np.column_stack((np.diag([1., -1., -1.]), [0, rng.uniform(.85, 1.35), distance]))
    t = np.arange(frames) / 20.
    u = np.linspace(-1., 1., frames)
    x0, z0 = rng.uniform(-.43, .43, 2)
    direction = rng.choice((-1., 1.))
    x = x0 + rng.uniform(-.075, .075) * u
    z = z0 + rng.uniform(-.09, .09) * u
    people = [_person(rng, t, action, x, z, front=front)]
    for sign in (1., -1.):
        path = direction * sign * rng.uniform(1.21, 1.78) * (u + rng.uniform(-.2, .2))
        depth = sign * rng.uniform(.51, .89) + .1 * u
        other = _person(rng, t, rng.integers(2), x + path, z + depth, True)
        if mimic and sign == 1.:
            # Adversarial control: identical pose translated along a crossing path.
            other = people[0].copy()
            other[:, :, 0] += path[:, None]
            other[:, :, 2] += depth[:, None]
        people.append(other)
    world = np.stack(people, axis=1)
    uvw = np.einsum("vij,tpnj->tvpni", P[:, :, :3], world) + P[None, :, None, None, :, 3]
    pix = uvw[..., :2] / uvw[..., 2:]
    # Projected torso overlap increases the probability of occlusion.
    torso = pix[:, :, :, [5, 6, 11, 12]].mean(axis=3)
    depth = uvw[:, :, :, 11, 2]
    diff = torso[:, :, :, None] - torso[:, :, None, :]
    overlap = np.exp(-.5 * ((diff / [62., 132.])**2).sum(axis=-1))
    occ = np.max(overlap * (depth[..., None] > depth[:, :, None, :]), axis=-1)
    shape = pix.shape[:-1]
    ids = np.broadcast_to(np.arange(3), shape[:3]).copy()
    missing = rng.random(ids.shape) < ((.025 if hard else .008) + (.33 if hard else .12) * occ)
    if hard:
        start = max(1, np.argmax(occ[:, 0, 0]) - 1)
        missing[start:start+rng.integers(3, 7), 0, 0] = True
    missing[0] = False
    ids[missing] = -1

    # Independent joint errors, common detection jitter and occasional outliers.
    scores = rng.uniform(.77, .99, shape) - .26 * occ[..., None]
    sigma = (2.65 if hard else 1.66) + 2.8 * occ[..., None, None]
    jitter = rng.normal(size=pix.shape) * sigma
    jitter += rng.normal(0., .83, (*ids.shape, 1, 2))
    bad = rng.random(shape) < ((.027 if hard else .009) + .045 * occ[..., None])
    jitter += bad[..., None] * rng.normal(0., 22., pix.shape)
    scores[bad] *= .52
    invisible = rng.random(shape) < ((.062 if hard else .021) + .21 * occ[..., None])
    invisible |= np.any((pix < 0.) | (pix >= [1280., 720.]), axis=-1)
    jitter[0] = rng.normal(0., .64, pix[0].shape)
    scores[0], invisible[0] = .98, False
    xy = np.concatenate((pix + jitter, scores[..., None]), axis=-1)
    xy[invisible | missing[..., None]] = 0.

    # Similar clothing on a foreground distractor, noisier on overlap.
    colors = rng.dirichlet(np.full(16, .39), 3)
    ratio = rng.uniform(.76, .99) if hard else rng.uniform(.32, .8)
    colors[1] = colors[0] if mimic else ratio * colors[0] + (1. - ratio) * colors[1]
    base = colors[None, None] * rng.uniform(.77, 1.23, (1, len(P), 1, 16))
    noise = rng.dirichlet(np.full(16, .55), ids.shape)
    amount = (.16 if hard else .085) + .42 * occ[..., None]
    app = (1. - amount) * base + amount * noise
    app /= app.sum(axis=-1, keepdims=True)
    app[missing] = 0.
    order = rng.random(ids.shape).argsort(axis=2)
    ids = np.take_along_axis(ids, order, axis=2)
    return dict(P=P, xy=np.take_along_axis(xy, order[..., None, None], axis=2),
                app=np.take_along_axis(app, order[..., None], axis=2),
                seed_idx=np.argmax(ids[0] == 0, axis=1), xyz=people[0],
                ids=ids, label=np.asarray(action, dtype=np.int64))
