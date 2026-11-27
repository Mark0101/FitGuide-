"""Supervised RGB candidates. Development only: never reads test media."""
import argparse
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18

from .compare_representations import letterbox
from .train_baseline import metrics

ROOT = Path('data/raw/fitness_aqa/labeled')
OUT = Path('reports/rgb_quality_v1')
MODELS = Path('models/rgb_quality_v1')
CACHE = Path('data/processed/rgb_quality_video8fps')
TASKS = ('SS', 'TorsoAngle', 'Knees')


def partitions(frame):
    """Keep all frames/repetitions of an original source together."""
    df = frame[frame.split.isin(['train', 'valid'])].copy().reset_index(drop=True)
    df['source_group'] = df.sample_id.str.split(':').str[0] + ':' + df.sample_id.str.split(':').str[-1].str.split('_').str[0]
    df['partition'] = 'validation'
    train = np.flatnonzero(df.split.eq('train'))
    a, b = next(GroupShuffleSplit(test_size=.4, random_state=42).split(train, groups=df.iloc[train].source_group))
    fit, hold = train[a], train[b]
    a, b = next(GroupShuffleSplit(test_size=.5, random_state=42).split(hold, groups=df.iloc[hold].source_group))
    for name, ids in [('fit', fit), ('development', hold[a]), ('calibration', hold[b])]:
        df.loc[ids, 'partition'] = name
    for _, task in df.groupby('error_code'):
        if task.groupby('source_group').partition.nunique().max() != 1:
            raise ValueError('Original-source leakage')
        for name, rows in task.groupby('partition'):
            if set(rows.label) != {0, 1}:
                raise ValueError(f'Both classes required: {name}')
    return df


def frame_targets(times, intervals, positive):
    times = np.asarray(times)
    if not positive:
        return np.zeros(len(times), dtype=np.float32), np.ones(len(times), dtype=bool)
    if not intervals:
        raise ValueError('Positive video missing intervals')
    target = np.zeros(len(times), dtype=np.float32)
    for start, end in intervals:
        if not np.isfinite([start, end]).all() or start < 0 or end < start:
            raise ValueError('Invalid interval')
        target[(times >= start) & (times <= end)] = 1
    # Outside annotated positive intervals is unknown, not a fabricated negative.
    return target, target.astype(bool)


def temporal_score(probabilities):
    p = np.asarray(probabilities, dtype=float)
    # Four consecutive samples at 8 fps, rather than a single-frame maximum.
    return float(np.lib.stride_tricks.sliding_window_view(p, 4).min(1).max()) if len(p) >= 4 else 0.


def threshold(labels, probabilities):
    y, p = np.asarray(labels), np.asarray(probabilities)
    candidates = []
    for cut in np.unique(p):
        pred = p >= cut
        tp = int((pred & (y == 1)).sum())
        if pred.sum() >= 10 and tp / pred.sum() >= .85:
            candidates.append((tp / max(1, y.sum()), float(cut)))
    return max(candidates)[1] if candidates else 1.01


def grouped_intervals(rows, probabilities, cut):
    """Resample original sources, not correlated frames as independent samples."""
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row.source_group, []).append(i)
    values = list(groups.values()); rng = np.random.default_rng(42)
    y, p = np.asarray([r.label for r in rows]), np.asarray(probabilities)
    samples = []
    for _ in range(500):
        ids = np.concatenate([values[i] for i in rng.integers(len(values), size=len(values))])
        pred = p[ids] >= cut; tp = (pred & (y[ids] == 1)).sum()
        samples.append([tp/max(1, pred.sum()), tp/max(1, y[ids].sum())])
    ci = np.percentile(samples, [2.5, 97.5], axis=0).T
    return dict(precision=ci[0].tolist(), recall=ci[1].tolist(), method='500 original-source bootstrap draws')


def compare_baseline(code, df, rgb_predictions, rgb_cut, seed):
    from .train_quality_candidates import data_for, estimator
    cohort, x = data_for(df.exercise.iloc[0], code, df)
    assignment = df.set_index('sample_id').partition
    names = cohort.sample_id.map(assignment).to_numpy()
    model = estimator('extra_trees', seed)
    model.fit(x[names == 'fit'], cohort.loc[names == 'fit', 'label'])
    cal = names == 'calibration'; valid = names == 'validation'
    cut = threshold(cohort.loc[cal, 'label'], model.predict_proba(x[cal])[:, 1])
    p = model.predict_proba(x[valid])[:, 1]; y = cohort.loc[valid, 'label'].to_numpy()
    joined = rgb_predictions.set_index('sample_id').loc[cohort.loc[valid, 'sample_id'], 'probability'].to_numpy()
    return dict(common_validation_samples=len(y), baseline=metrics(y, p, cut), rgb=metrics(y, joined, rgb_cut), baseline_ap=float(average_precision_score(y, p)), rgb_ap=float(average_precision_score(y, joined)), note='Identical source partitions and common validation IDs; RGB also uses samples without usable pose. This is not a pure architecture ablation.')


def resized_rgb(frame):
    h, w = frame.shape[:2]
    scale = 224 / max(h, w)
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (max(1, round(w*scale)), max(1, round(h*scale))))
    canvas = np.full((224, 224, 3), [124, 116, 104], dtype=np.uint8)
    y, x = (224-small.shape[0])//2, (224-small.shape[1])//2
    canvas[y:y+small.shape[0], x:x+small.shape[1]] = small
    return canvas


def video_cache(row):
    source = ROOT / row.source_path
    stamp = dict(size=source.stat().st_size, mtime=source.stat().st_mtime_ns, recipe='letterbox224_rgb8fps_v1')
    key = hashlib.sha256(row.sample_id.encode()).hexdigest()[:24]
    dest, meta = CACHE/f'{key}.npy', CACHE/f'{key}.json'
    if dest.exists() and meta.exists():
        info = json.loads(meta.read_text())
        if info['source'] == stamp:
            return dest, np.asarray(info['times'])
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps < 8:
        cap.release()
        raise ValueError(f'Unsupported FPS or unreadable video: {row.sample_id}')
    frames, times = [], []
    k, next_time = 0, 0.
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = k/fps
            if t + 1e-8 >= next_time:
                frames.append(resized_rgb(f)); times.append(t); next_time += 1/8
            k += 1
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected > 0 and k < expected-1:
            raise ValueError(f'Truncated decode: {row.sample_id}')
    finally:
        cap.release()
    if len(frames) < 4:
        raise ValueError(f'Too short: {row.sample_id}')
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(dest, np.stack(frames))
    meta.write_text(json.dumps(dict(source=stamp, times=times)), encoding='utf-8')
    return dest, np.asarray(times)


class Samples(Dataset):
    def __init__(self, frame, code, training=False):
        self.rows = list(frame.itertuples(index=False)); self.code = code
        self.items, self.videos = [], []
        labels = json.loads((ROOT/'OHP/Labeled_Dataset/Labels/error_knees.json').read_text(encoding='utf-8-sig')) if code == 'Knees' else None
        for i, row in enumerate(self.rows):
            if code != 'Knees':
                self.items.append((i, 0)); continue
            path, times = video_cache(row)
            intervals = labels[row.sample_id.split(':')[-1]]
            target, mask = frame_targets(times, intervals, row.label)
            if row.label and not mask.any():
                raise ValueError(f'No sampled positive frame: {row.sample_id}')
            self.videos.append((path, times, target, mask))
            for start in range(0, max(1, len(times)-8), 8):
                if not training or mask[start:start+16].any():
                    self.items.append((i, start))
            if i % 100 == 0:
                print('video preparation', i, len(self.rows), flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        i, start = self.items[index]
        row = self.rows[i]
        if self.code != 'Knees':
            image = cv2.imread(str(ROOT/row.source_path))
            if image is None:
                raise ValueError(f'Image decode failed: {row.sample_id}')
            return letterbox(image), torch.tensor(float(row.label)), torch.tensor(True), i, start
        path, times, target, mask = self.videos[i]
        ids = np.minimum(np.arange(start, start+16), len(times)-1)
        images = np.asarray(np.load(path, mmap_mode='r')[ids]).copy()
        x = torch.from_numpy(images).permute(0, 3, 1, 2).float()/255
        x = (x-torch.tensor([.485, .456, .406])[None, :, None, None])/torch.tensor([.229, .224, .225])[None, :, None, None]
        known = mask[ids] & (np.arange(start, start+16) < len(times))
        return x, torch.tensor(target[ids]), torch.tensor(known), i, start


class RGBQuality(torch.nn.Module):
    def __init__(self, temporal=False, pretrained=True):
        super().__init__()
        self.encoder = resnet18(weights=None)
        if pretrained:
            path = Path('models/pretrained/resnet18-f37072fd.pth')
            if not hashlib.sha256(path.read_bytes()).hexdigest().startswith('f37072fd'):
                raise ValueError('Pretrained checksum mismatch')
            self.encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        self.encoder.fc = torch.nn.Identity()
        for name, p in self.encoder.named_parameters():
            p.requires_grad_(name.startswith('layer4.'))
        self.temporal = temporal
        self.head = (torch.nn.Sequential(torch.nn.Conv1d(512, 128, 3, padding=1), torch.nn.ReLU(), torch.nn.Dropout(.2), torch.nn.Conv1d(128, 128, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv1d(128, 1, 1)) if temporal else torch.nn.Linear(512, 1))

    def train(self, mode=True):
        super().train(mode)
        # Keep frozen feature statistics and small-batch layer4 BN stable.
        for m in self.encoder.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        if not self.temporal:
            return self.head(self.encoder(x)).squeeze(-1)
        b, t = x.shape[:2]
        features = self.encoder(x.flatten(0, 1)).reshape(b, t, 512).transpose(1, 2)
        return self.head(features).squeeze(1)


def predict(model, dataset, device):
    model.eval()
    sums = [np.zeros(len(v[1])) for v in dataset.videos] if dataset.code == 'Knees' else np.zeros(len(dataset.rows))
    counts = [np.zeros_like(x) for x in sums] if dataset.code == 'Knees' else np.zeros_like(sums)
    with torch.inference_mode():
        for x, _, _, ids, starts in DataLoader(dataset, batch_size=2 if model.temporal else 32):
            p = model(x.to(device)).sigmoid().cpu().numpy()
            for value, i, start in zip(p, ids.tolist(), starts.tolist()):
                if model.temporal:
                    n = min(16, len(sums[i])-start)
                    sums[i][start:start+n] += value[:n]; counts[i][start:start+n] += 1
                else:
                    sums[i] += value; counts[i] += 1
    if model.temporal:
        if any((c == 0).any() for c in counts):
            raise ValueError('Video inference did not cover all frames')
        return np.asarray([temporal_score(s/c) for s, c in zip(sums, counts)])
    return sums/counts


def fit(code, df, args):
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parts = {}
    for name in ['fit', 'development', 'calibration', 'validation']:
        rows = df[df.partition == name].copy()
        if args.smoke:
            rows = rows.groupby('label', group_keys=False).head(2)
        parts[name] = Samples(rows, code, training=name == 'fit')
    model = RGBQuality(code == 'Knees').to(device)
    optimizer = torch.optim.AdamW([{'params': [p for p in model.encoder.parameters() if p.requires_grad], 'lr': 1e-4}, {'params': model.head.parameters(), 'lr': 1e-3}], weight_decay=1e-4)
    # Balance known frame labels, with each video's supervised frames totaling one.
    train = parts['fit']
    weights = np.ones(len(train.rows))
    if model.temporal:
        for i, (_, _, _, mask) in enumerate(train.videos):
            occurrences = sum(int(mask[s:s+16].sum()) for j, s in train.items if j == i)
            weights[i] = 1/max(1, occurrences)
    pos = sum(r.label for r in train.rows); neg = len(train.rows)-pos
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor(neg/max(1, pos), device=device))
    loader = DataLoader(train, batch_size=2 if model.temporal else 32, shuffle=True)
    best, stale, history, state = -1., 0, [], None
    for epoch in range(2 if args.smoke else args.epochs):
        began = time.monotonic(); model.train(); total = 0.; batches = 0
        for x, y, known, ids, _ in loader:
            optimizer.zero_grad(); y, known = y.to(device), known.to(device)
            raw = loss_fn(model(x.to(device)), y)
            if model.temporal:
                w = torch.tensor(weights[ids.numpy()], device=device, dtype=raw.dtype)[:, None]
                loss = (raw*known*w).sum()/len(ids)
            else:
                loss = raw.mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
            total += float(loss.detach()); batches += 1
            if args.smoke and batches >= 2:
                break
        p = predict(model, parts['development'], device)
        ap = float(average_precision_score([r.label for r in parts['development'].rows], p))
        record = dict(epoch=epoch+1, loss=total/batches, development_ap=ap, seconds=time.monotonic()-began)
        history.append(record); print(code, record, flush=True)
        (OUT/f'{code}_{args.seed}_history.json').write_text(json.dumps(history, indent=2))
        if ap > best + 1e-6:
            best, stale = ap, 0; state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            stale += 1
        if stale >= 5:
            break
    model.load_state_dict(state)
    cp = predict(model, parts['calibration'], device)
    cut = threshold([r.label for r in parts['calibration'].rows], cp)
    artifact = dict(state_dict=state, code=code, seed=args.seed, threshold=cut, temporal=code == 'Knees', development_ap=best, smoke=args.smoke, input_type='video' if code == 'Knees' else 'image', advice_enabled=False)
    path = MODELS/f'{code}_{args.seed}.pt'; torch.save(artifact, path)
    reload = RGBQuality(code == 'Knees', pretrained=False).to(device)
    reload.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
    np.testing.assert_allclose(predict(reload, parts['calibration'], device), cp, atol=1e-6, rtol=1e-5)
    report = dict(code=code, seed=args.seed, smoke=args.smoke, threshold=cut, history=history, test_used=False, input_type=artifact['input_type'])
    for name in ['calibration', 'validation']:
        data = parts[name]; p = cp if name == 'calibration' else predict(model, data, device)
        y = np.asarray([r.label for r in data.rows])
        report[name] = dict(**metrics(y, p, cut), ap=float(average_precision_score(y, p)))
        report[name]['confidence_intervals'] = grouped_intervals(data.rows, p, cut)
        pred = (p >= cut).astype(int)
        pd.DataFrame(dict(sample_id=[r.sample_id for r in data.rows], source_path=[r.source_path for r in data.rows], label=y, probability=p, prediction=pred, outcome=np.where(pred == y, 'correct', np.where(pred == 1, 'false_positive', 'false_negative')))).to_csv(OUT/f'{code}_{args.seed}_{name}_predictions.csv', index=False)
    report['target_met'] = bool(not args.smoke and cut <= 1 and report['validation']['precision'] >= .85 and report['validation']['recall'] >= .7)
    if not args.smoke:
        predictions = pd.read_csv(OUT/f'{code}_{args.seed}_validation_predictions.csv')
        report['baseline_comparison'] = compare_baseline(code, df, predictions, cut, args.seed)
    (OUT/f'{code}_{args.seed}_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    render_report()
    print('RESULT', code, json.dumps(report['validation']), 'target_met', report['target_met'], flush=True)


def render_report():
    import html
    records = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(OUT.glob('*_report.json'))]
    lines = ['RGB监督微调：开发验证结果（非独立视频验收）', '目标：每类精确率85%、召回率70%。阈值来自训练内校准集，未读取测试媒体。']
    for r in records:
        v = r['validation']
        lines.append(f"{r['code']} seed={r.get('seed',42)} 输入={r['input_type']} smoke={r['smoke']} N={v['samples']} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} AP={v['ap']:.3f} 阶段目标通过={r['target_met']}")
    lines.append('图片成绩不是整段视频成绩。尚未启用小程序；未触发错误不等于整体动作正确。')
    text = '\n'.join(lines)
    (OUT/'results.txt').write_text(text, encoding='utf-8-sig')
    (OUT/'report.html').write_text('<!doctype html><meta charset="utf-8"><pre>'+html.escape(text)+'</pre>', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(); torch.set_num_threads(4)
    if not 1 <= args.epochs <= 20:
        parser.error('epochs must be 1..20')
    global OUT, MODELS
    if args.smoke:
        OUT = OUT/'smoke'; MODELS = MODELS/'smoke'
    OUT.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv('data/processed/fitness_aqa_manifest.csv')
    df = partitions(m[m.error_code.isin(TASKS)])
    df.to_csv(OUT/'partitions.csv', index=False)
    print('device', torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu', flush=True)
    for code in args.tasks:
        fit(code, df[df.error_code == code], args)


if __name__ == '__main__':
    main()
