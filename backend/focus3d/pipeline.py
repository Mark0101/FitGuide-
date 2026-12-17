"""Training and inference entry points for FocusPose3D."""
import argparse
import os
from pathlib import Path
for _env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_env, '1')
import numpy as np
from . import biomech
from . import frontal
from .target import BODY, norm, tracks, prepare
from .student import supervision, fit_lifter, lift, fit_actions, classify, uses_biomech
from .synthetic import make_scene, LABELS


def read_npz(path, keys=None):
    with np.load(path, allow_pickle=False) as f:
        return {k:f[k] for k in f.files if keys is None or k in keys}


def mono(data, v=0):
    """Build an independent input, explicitly discarding calibration and labels."""
    out = {k:data[k][:,v:v+1].copy() for k in ('xy','app','mp3d') if k in data}
    out['seed_idx'] = data['seed_idx'][v:v+1].copy()
    if 'fps' in data:
        out['fps'] = data['fps']
    return out


def _mono_pose(data, model, tr, blend):
    if not 0 <= blend <= 1:
        raise ValueError('blend 必须在 0 到 1 之间')
    pre = prepare(tr)
    idx = tr['idx']
    prior = None
    if blend and 'mp3d' in data:
        prior = data['mp3d'][np.arange(len(idx)),0,idx.clip(0)]
    return lift(pre, model, prior, blend), pre


def _classify_clip(pose, tr, pre, model, body_prior=0., protected=None):
    idx = tr['idx']
    if not 0 <= body_prior <= 1:
        raise ValueError('体型先验权重必须在 0 到 1 之间')
    if body_prior:
        from body_prior import NAMES, refine
        pose, shape = refine(pose, pre['conf'], body_prior, protected=protected)
    signals = biomech.signals(pose, pre['conf']) if uses_biomech(model) else None
    front = None
    if int(model.get('act_version',1)) >= 3:
        nodes, tilt, front = frontal.extract(pose, pre['pos'], pre['conf'])
    action, prob, reason = classify(pose,idx,model,signals,front,with_reason=True)
    out = dict(pose=pose, chosen=idx[:,None], quality=tr['q'], observed=pre['vis'],
               joint_score=np.where(pre['vis'],tr['meas'][...,2],0).astype('f'),
               classes=model['classes'], action=np.asarray(action), probs=prob, fps=np.asarray(20))
    if body_prior:
        out.update(body_bone_lengths=shape, body_bone_names=np.asarray(NAMES),
                   body_prior=np.asarray(body_prior))
    starts = list(range(0, max(1,len(idx)-47), 10))
    if len(idx)>48 and starts[-1] != len(idx)-48:
        starts.append(len(idx)-48)
    if signals is not None:
        out.update(angle_deg=biomech.degrees(*signals), angle_names=np.asarray(biomech.ANGLE_NAMES))
    win = []
    for a in starts:
        if len(idx) <= 48:
            win.append((action, prob, reason))
        else:
            part = None if signals is None else tuple(v[a:a+48] for v in signals)
            section = None if front is None else tuple(v[a:a+48] for v in front)
            win.append(classify(pose[a:a+48],idx[a:a+48],model,part,section,with_reason=True))
    out.update(start_frame=np.array(starts), window_action=np.array([u[0] for u in win]),
               window_probs=np.stack([u[1] for u in win]))
    if front is not None:
        out.update(torso_points=nodes, torso_names=np.asarray(frontal.NODES),
                   torso_deg=tilt, torso_angle_names=np.asarray(frontal.ANGLES),
                   reject_reason=np.asarray(reason), window_reason=np.array([w[2] for w in win]),
                   frame_detail=frontal.detail(out['start_frame'],out['window_action'],front,
                                               idx>=0,out['angle_deg']))
    return out


def predict(data, model, mode='full', blend=0., *, recover_long_gap=False, body_prior=0.):
    tr = tracks(data, 1, mode, kinematic=uses_biomech(model),
                recover_long_gap=recover_long_gap)[0]
    pose, pre = _mono_pose(data, model, tr, blend)
    result = _classify_clip(pose, tr, pre, model, body_prior)
    if blend:
        result['blend'] = np.asarray(blend)
    if 'backend' in data:
        result['backend'] = np.asarray(str(data['backend']))
    return result


def predict_stereo(data, model, *, recover_long_gap=False, body_prior=0.):
    """Fuse accepted stereo joints into camera-0 relative pose before scoring.

    P must describe synchronized cameras in metres. pose_metric has no
    imputation: unsupported joints are NaN, even where pose can be estimated.
    """
    from teacher import InsufficientGeometry, rotation, triangulate
    if 'P' not in data or np.shape(data['P']) != (2, 3, 4):
        raise ValueError('双机推理需要两路同步关键点和 P[2,3,4]')
    tr = tracks(data, 2, kinematic=uses_biomech(model), recover_long_gap=recover_long_gap)
    base, pre = _mono_pose(data, model, tr[0], 0.)
    support = np.zeros(base.shape[:2], bool)
    metric = np.full_like(base, np.nan)
    scale = np.full(len(base), np.nan)
    fused = base
    reason = ''
    try:
        _, w, x = triangulate(data['P'], tr)
        # Do not infer correspondence after an inconsistent seed. Even good
        # reprojection is not proof of identity for epipolar lookalikes.
        paired = w > 0
        if not paired[0, BODY].all():
            raise InsufficientGeometry('首帧双路目标未通过几何核验，请检查是否选中同一人')
        cam = (x - x[:, 11:13].mean(1, keepdims=True)) @ rotation(data['P'][0]).T
        torso = norm(cam[:, 5:7].mean(1))
        valid = (paired[:, BODY].all(1) & (torso > .76 * torso[0])
                 & (torso < 1.24 * torso[0]) & pre['vis'][:, BODY].all(1))
        paired &= valid[:, None] & pre['vis']
        if (paired.sum(1) >= 9).sum() < 3:
            raise InsufficientGeometry('双目和主相机共同支持的关节不足')
        support = paired & (paired.sum(1) >= 9)[:, None]
        active = support.any(1)
        scale[active] = torso[active]
        metric[support] = cam[support]
        rel = cam[active] / scale[active, None, None]
        gate = (w[active] * support[active])[..., None]
        a = base[active] + gate * (rel - base[active])
        a -= a[:, 11:13].mean(1, keepdims=True)
        fused = base.copy()
        fused[active] = a / np.maximum(.5, norm(a[:, 5:7].mean(1))[:, None, None])
    except InsufficientGeometry as exc:
        reason = str(exc)
    out = _classify_clip(fused, tr[0], pre, model, body_prior, protected=support)
    out.update(pose_metric=metric, metric_support=support, metric_scale=scale,
               metric_units=np.asarray('m'), stereo_status=np.asarray('fused' if support.any() else 'mono_fallback'),
               stereo_reason=np.asarray(reason), stereo_chosen=np.column_stack([t['idx'] for t in tr]))
    if 'backend' in data:
        out['backend'] = np.asarray(str(data['backend']))
    return out


def train(records, classes, epochs=28, base=None, filtered=True, *, freeze_lifter=False):
    """Calibrated multi-view pseudo-labels for 3D; single-view actions allowed."""
    from teacher import triangulate
    if freeze_lifter and base is None:
        raise ValueError('冻结三维网络需要 --base 提供已有权重')
    pairs, actions, skipped = [], [], 0
    for name, d in records:
        V = d['xy'].shape[1]
        tr = tracks(d,V)
        pre = [prepare(t) for t in tr]
        if V >= 2 and not freeze_lifter:
            try:
                y, w, _ = triangulate(d['P'],tr,filtered)
                pairs.extend(supervision(pre[v],y[v],w) for v in range(V))
            except ValueError as e:
                skipped += 1
                print(f'{name} 跳过本片段的三维监督，原因是{e}')
        if 'label' in d:
            for v in range(V):
                if len(tr[v]['idx']) >= 12 and (tr[v]['idx']>=0).mean() >= .5:
                    actions.append((pre[v], int(d['label'])))
    if not pairs and not actions:
        raise ValueError('没有可用的训练数据，请检查双机标定、同步、动作标签、片段长度和目标选择')
    if pairs:
        print(f'三维训练样本 {sum(len(p[0]) for p in pairs)} 帧（含增强），跳过 {skipped} 段', flush=True)
        model = fit_lifter(pairs, epochs, base)
    elif base is not None:
        print('沿用已有三维权重')
        model = dict(base)
    else:
        raise ValueError('从头训练需要有效的多路标定片段，单路训练动作请加 --base')
    if actions:
        descriptors, labels = [], []
        for p, label in actions:
            pose = lift(p,model)
            x, w = biomech.signals(pose,p['conf'])
            if biomech.enough_support(w):
                front = frontal.extract(pose,p['pos'],p['conf'])[2]
                descriptors.append(np.concatenate((biomech.describe(x,w),frontal.describe(front))))
                labels.append(label)
        if not labels:
            raise ValueError('有效肢段观测不足，无法训练动作分类器')
        print(f'生物力学动作训练使用 {len(labels)} 个视角片段')
        model.update(fit_actions(descriptors, labels, classes, kinematic=True, max_centers=400))
    elif base is not None:
        model = {**base, **model}
        print('未获得可用的动作样本，保留原分类器')
    else:
        raise ValueError('未获得可用动作标签，请检查 --label、时长和跟踪覆盖率')
    return model


def synthetic_records(n, views=2):
    for i in range(n):
        d = make_scene(10000+i, i%5, hard=(i//5)%4 == 3, views=views)
        yield f'sim{i}', {k:d[k] for k in ('P','xy','app','seed_idx','label')}


def main():
    parser = argparse.ArgumentParser(description='多视角训练，单目默认 / 双目可选推理，COCO17')
    sub = parser.add_subparsers(dest='cmd', required=True)
    fit = sub.add_parser('train')
    source = fit.add_mutually_exclusive_group(required=True)
    source.add_argument('--data', type=Path, help='训练 NPZ 文件夹')
    source.add_argument('--simulate', type=int, help='合成片段数，例如 160')
    fit.add_argument('--classes', nargs='+', default=None, help='按编号顺序列出的类别名')
    fit.add_argument('--base', type=Path, help='可选的已有权重')
    fit.add_argument('--freeze-lifter', action='store_true', help='沿用 --base 的三维网络，只重训动作')
    fit.add_argument('--epochs', type=int, default=28)
    fit.add_argument('--views', type=int, choices=range(2, 7), default=2, help='仅用于合成训练')
    fit.add_argument('--unfiltered', action='store_true', help='仅作消融，移除软权重和部分几何筛选')
    fit.add_argument('--out', type=Path, required=True)
    run = sub.add_parser('predict')
    run.add_argument('input',type=Path)
    run.add_argument('--model', type=Path, default=Path(__file__).with_name('focus.npz'))
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--blend', type=float, default=0., help='可选 MediaPipe 三维先验权重，默认关闭')
    run.add_argument('--coach',type=Path,help='同动作示范模型 .json，写入逐次对照结果')
    run.add_argument('--reps',action='store_true',help='只测量完整周期，不套用示范')
    run.add_argument('--stereo', action='store_true', help='显式使用双路同步 NPZ 和标定 P')
    run.add_argument('--recover-long-gap', action='store_true', help='允许严格的长遮挡后重捕获')
    run.add_argument('--body-prior', nargs='?', const=.65, type=float, default=0.,
                     help='启用轻量体型先验，或指定 0–1 权重')
    args = parser.parse_args()
    try:
        if args.out.suffix.lower() != '.npz':
            raise ValueError('输出应为 .npz 文件')
        args.out.parent.mkdir(parents=True,exist_ok=True)
        if args.cmd == 'predict':
            if args.out.resolve() in (args.input.resolve(), args.model.resolve()):
                raise ValueError('输出文件不能覆盖输入或权重')
            if args.stereo and args.blend:
                raise ValueError('双目模式不能同时使用 MediaPipe 先验融合')
            d = read_npz(args.input, ('xy','app','seed_idx','fps','mp3d','P','backend'))
            model = read_npz(args.model)
            kwargs = dict(recover_long_gap=args.recover_long_gap, body_prior=args.body_prior)
            if args.stereo:
                result = predict_stereo(d, model, **kwargs)
                if result['stereo_reason'].item():
                    print('已回退到主相机：', result['stereo_reason'].item())
            else:
                result = predict(d, model, blend=args.blend, **kwargs)
            if args.coach or args.reps:
                import coach
                report = coach.attach(result,coach.load(args.coach) if args.coach else None)
                print(f"可复核周期 {len(report['rows'])}。",report['reason'])
            print(f"片段动作 {result['action']}，目标直接匹配比例 {(result['chosen']>=0).mean():.1%}")
        else:
            if args.epochs < 1:
                raise ValueError('epochs 需为正整数')
            if args.simulate is not None and args.classes is not None and args.classes != list(LABELS):
                raise ValueError('合成数据仅包含默认五类，自定义类别请使用 --data')
            base = read_npz(args.base) if args.base else None
            if args.base and args.out.resolve() == args.base.resolve():
                raise ValueError('请另存新权重，避免覆盖基础模型')
            classes = args.classes or (base['classes'].tolist() if base else LABELS)
            if len(set(classes)) != len(classes) or '不确定' in classes:
                raise ValueError('类别名称需唯一，请保留“不确定”作为拒识输出')
            if args.simulate is not None:
                if args.simulate < 5 or len(classes)!=5:
                    raise ValueError('模拟训练要求五类且至少 5 段')
                records = synthetic_records(args.simulate, args.views)
            else:
                files = sorted(args.data.glob('*.npz'))
                if not files or args.out.resolve() in [p.resolve() for p in files]:
                    raise ValueError('训练文件夹应含 .npz 样本，输出请放在其他目录')
                records = ((p.name,read_npz(p, ('P','xy','app','seed_idx','label','fps'))) for p in files)
            result = train(records, classes, args.epochs, base, not args.unfiltered,
                           freeze_lifter=args.freeze_lifter)
        np.savez_compressed(args.out, **result)
        print('已保存', args.out)
    except (ValueError, OSError, KeyError, IndexError, np.linalg.LinAlgError) as e:
        parser.error(str(e))


if __name__ == '__main__':
    main()

