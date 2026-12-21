"""KFE video fine-tuning for ModelScope; never opens official test media.

Training samples use annotated error windows. Evaluation always scans the video
without looking at intervals. These are supervised candidates, not paper weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

MEAN = torch.tensor([.43216, .394666, .37645])[:, None, None, None]
STD = torch.tensor([.22803, .22145, .216989])[:, None, None, None]
PARTITIONS = ('fit', 'development', 'calibration', 'external_validation')


def read_dataset(root):
    root = Path(root).resolve()
    data = json.loads((root/'dataset.json').read_text(encoding='utf-8'))
    rows = data['samples']
    ids, groups, hashes = set(), {}, {}
    for row in rows:
        if row['id'] in ids or row['partition'] not in PARTITIONS or row['label'] not in (0, 1):
            raise ValueError('Duplicate ID, invalid partition or nonbinary label')
        ids.add(row['id'])
        partition = row['partition']
        if groups.setdefault(row['group'], partition) != partition:
            raise ValueError('A source group crosses partitions')
        if hashes.setdefault(row['sha256'], partition) != partition:
            raise ValueError('Identical video content crosses partitions')
        path = (root/row['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing video or path escapes dataset')
        duration = float(row['duration'])
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid video duration')
        for a, b in row['intervals']:
            if not 0 <= a < b <= duration+.05:
                raise ValueError('Error interval lies outside exported video')
        if bool(row['intervals']) != bool(row['label']):
            raise ValueError('Label and error intervals disagree')
    for partition in PARTITIONS:
        if {r['label'] for r in rows if r['partition'] == partition} != {0, 1}:
            raise ValueError('Both classes required in '+partition)
    return data


def windows(duration, seconds, stride):
    if min(duration, seconds, stride) <= 0 or stride > seconds:
        raise ValueError('Require positive durations and stride <= window length')
    length = min(duration, seconds)
    last = duration-length
    starts = list(np.arange(0., last, stride)) + [last]
    return [(float(s), float(s+length)) for s in starts]


def training_window(row, seconds, rng):
    duration = row['duration']
    length = min(duration, seconds)
    if row['label']:
        # Only verified error intervals guide positives; outside them is not a negative.
        interval = rng.choices(row['intervals'], weights=[b-a for a, b in row['intervals']])[0]
        center = rng.uniform(*interval)
        start = min(max(0., center-length/2), duration-length)
    else:
        start = rng.uniform(0., max(0., duration-length))
    return start, start+length


def read_clip(path, start, end, frames, size, flip=False, brightness=1.):
    cap = cv2.VideoCapture(str(path))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not np.isfinite([fps, count]).all() or fps <= 0 or count < 1:
            raise ValueError('Unreadable video: '+str(path))
        times = np.linspace(start, end, frames, endpoint=False)
        indices = np.clip(np.rint(times*fps).astype(int), 0, int(count)-1)
        images = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, image = cap.read()
            if not ok:
                raise ValueError('Failed to decode video frame: '+str(path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            h, w = image.shape[:2]
            scale = size/max(h, w)
            rh, rw = max(1, round(h*scale)), max(1, round(w*scale))
            resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
            # Preserve the complete frame; do not silently cut away hips or ankles.
            canvas = np.full((size, size, 3), 114, dtype=np.uint8)
            top, left = (size-rh)//2, (size-rw)//2
            canvas[top:top+rh, left:left+rw] = resized
            if flip:
                canvas = canvas[:, ::-1].copy()
            images.append(canvas)
    finally:
        cap.release()
    x = torch.from_numpy(np.stack(images)).permute(3, 0, 1, 2).float()/255
    x = (x*brightness).clamp(0, 1)
    return (x-MEAN)/STD


class TrainingVideos(Dataset):
    def __init__(self, root, rows, config):
        self.root, self.rows, self.config = Path(root), rows, config
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row, cfg = self.rows[index], self.config
        rng = random.Random(cfg['seed']+self.epoch*1000003+index)
        start, end = training_window(row, cfg['seconds'], rng)
        # One transform per clip preserves temporal consistency.
        x = read_clip(self.root/row['path'], start, end, cfg['frames'], cfg['size'],
                      flip=rng.random() < .5, brightness=rng.uniform(.9, 1.1))
        return x, torch.tensor(float(row['label']))


def build_model(pretrained):
    weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r2plus1d_18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(('layer3.', 'layer4.', 'fc.')))
    return model


def frozen_batch_norm(model):
    # Small video batches cannot estimate stable batch-normalization statistics.
    for layer in model.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()


@torch.inference_mode()
def predict_video(model, path, duration, config, device):
    model.eval()
    segments, probabilities = [], []
    for a, b in windows(duration, config['seconds'], config['stride']):
        x = read_clip(path, a, b, config['frames'], config['size']).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            probability = float(model(x).flatten().sigmoid()[0].float().cpu())
        probabilities.append(probability)
        segments.append({'start': round(a, 4), 'end': round(b, 4), 'score': probability})
    # A video label means at least one annotated error, not that every frame is wrong.
    return max(probabilities), segments


def score_rows(model, root, rows, config, device):
    result = []
    for row in rows:
        score, segments = predict_video(model, Path(root)/row['path'], row['duration'], config, device)
        result.append({'id': row['id'], 'group': row['group'], 'label': row['label'],
                       'score': score, 'segments': segments})
    return result


def metrics(predictions, threshold):
    y = np.array([r['label'] for r in predictions])
    p = np.array([r['score'] for r in predictions])
    if not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError('Invalid model scores')
    base = {'videos': len(y), 'errors': int(y.sum()), 'average_precision': float(average_precision_score(y, p))}
    if threshold is None:
        return dict(base, threshold=None, precision=None, recall=None, f1=None,
                    message='No threshold met the calibration target; do not claim actions are correct.')
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    precision, recall = tp/max(1, tp+fp), tp/max(1, tp+fn)
    return dict(base, threshold=threshold, precision=precision, recall=recall,
                f1=2*precision*recall/max(1e-12, precision+recall),
                confusion_matrix={'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp})


def select_threshold(predictions, minimum_precision=.85, minimum_predictions=10):
    y = np.array([r['label'] for r in predictions])
    p = np.array([r['score'] for r in predictions])
    candidates = []
    for cutoff in np.unique(p):
        pred = p >= cutoff
        tp = int((pred & (y == 1)).sum())
        if pred.sum() >= minimum_predictions and tp/pred.sum() >= minimum_precision:
            candidates.append((tp/max(1, y.sum()), tp/pred.sum(), float(cutoff)))
    return max(candidates)[2] if candidates else None


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def check_dataset(root, data):
    for row in data['samples']:
        path = Path(root)/row['path']
        with path.open('rb') as file:
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.read(1024*1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != row['sha256']:
            raise ValueError('Video checksum mismatch: '+row['id'])
    print(json.dumps({'verified_videos': len(data['samples']), 'official_test_media_included': False}))


def train(args, data, device):
    output = Path(args.output)
    if output.exists():
        raise ValueError('Output already exists. Use a new output directory to preserve earlier experiments.')
    output.mkdir(parents=True)
    config = {key: getattr(args, key) for key in ('frames', 'size', 'seconds', 'stride', 'seed')}
    config.update(model='r2plus1d_18', normalization='kinetics400_v1', full_frame_letterbox=True,
                  trainable_layers=['layer3', 'layer4', 'fc'], smoke=args.smoke)
    save_json(output/'config.json', config)
    torch.manual_seed(args.seed)
    model = build_model(pretrained=not args.smoke).to(device)
    fit = [r for r in data['samples'] if r['partition'] == 'fit']
    development = [r for r in data['samples'] if r['partition'] == 'development']
    calibration = [r for r in data['samples'] if r['partition'] == 'calibration']
    if args.smoke:
        fit = [next(r for r in fit if r['label'] == label) for label in (0, 1)]
        development = [next(r for r in development if r['label'] == label) for label in (0, 1)]
        calibration = [next(r for r in calibration if r['label'] == label) for label in (0, 1)]
    dataset = TrainingVideos(args.data, fit, config)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    positive = sum(r['label'] for r in fit)
    ratio = (len(fit)-positive)/positive
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
    body = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('fc.')]
    optimizer = torch.optim.AdamW([{'params': body, 'lr': 1e-4}, {'params': model.fc.parameters(), 'lr': 1e-3}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    best_ap, stale, history = -1., 0, []
    for epoch in range(1, args.epochs+1):
        torch.manual_seed(args.seed+epoch)
        dataset.epoch = epoch
        model.train()
        frozen_batch_norm(model)
        losses = []
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                loss = criterion(model(x).flatten(), y)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        predictions = score_rows(model, args.data, development, config, device)
        current = metrics(predictions, .5)
        entry = dict(epoch=epoch, loss=float(np.mean(losses)), development=current)
        history.append(entry)
        save_json(output/'history.json', history)
        print(json.dumps(entry), flush=True)
        checkpoint = {'state_dict': model.state_dict(), 'config': config, 'epoch': epoch,
                      'dataset_sha256': hashlib.sha256((Path(args.data)/'dataset.json').read_bytes()).hexdigest()}
        torch.save(checkpoint, output/'last.pt')
        if current['average_precision'] > best_ap:
            best_ap, stale = current['average_precision'], 0
            torch.save(checkpoint, output/'best.pt')
        else:
            stale += 1
        if stale >= 3:
            break
    checkpoint = torch.load(output/'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    predictions = score_rows(model, args.data, calibration, config, device)
    cutoff = select_threshold(predictions)
    report = {'purpose': 'development experiment, not deployment approval', 'smoke': args.smoke,
              'selected_epoch': checkpoint['epoch'], 'positive_loss_weight': ratio,
              'target_precision': .85, 'target_recall': .70, 'threshold': cutoff,
              'calibration': metrics(predictions, cutoff), 'external_validation_evaluated': False,
              'versions': {'torch': str(torch.__version__), 'opencv': cv2.__version__}}
    save_json(output/'calibration_predictions.json', predictions)
    save_json(output/'report.json', report)
    print(json.dumps(report), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['audit', 'train', 'evaluate'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/kfe_video_v1'))
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--size', type=int, default=160)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--stride', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true', help='Synthetic/plumbing check only; random weights and tiny subsets')
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.frames, args.size, args.seconds, args.stride) <= 0 or args.stride > args.seconds or args.workers < 0:
        parser.error('Invalid training or window parameters')
    data = read_dataset(args.data)
    if args.command == 'audit':
        return check_dataset(args.data, data)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and not args.smoke:
        parser.error('Full training/evaluation requires a GPU; use --smoke for a small CPU plumbing check')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps({'device': str(device), 'smoke': args.smoke}), flush=True)
    if args.command == 'train':
        return train(args, data, device)
    target = args.output/'external_validation.json'
    if target.exists():
        raise ValueError('External validation report already exists; do not repeatedly tune against this set')
    checkpoint = torch.load(args.output/'best.pt', map_location=device, weights_only=True)
    digest = hashlib.sha256((args.data/'dataset.json').read_bytes()).hexdigest()
    if digest != checkpoint['dataset_sha256']:
        raise ValueError('Evaluation dataset differs from training snapshot')
    config = checkpoint['config']
    report = json.loads((args.output/'report.json').read_text(encoding='utf-8'))
    if bool(config['smoke']) != args.smoke:
        raise ValueError('Evaluation mode must match checkpoint smoke mode; do not report a tiny subset as full validation')
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    rows = [r for r in data['samples'] if r['partition'] == 'external_validation']
    if args.smoke:
        rows = [next(r for r in rows if r['label'] == label) for label in (0, 1)]
    predictions = score_rows(model, args.data, rows, config, device)
    result = metrics(predictions, report['threshold'])
    result.update(smoke=config['smoke'], threshold_selected_on='calibration_only',
                  formal_test_evaluated=False, target_met=bool(result.get('precision') is not None and result['precision'] >= .85 and result['recall'] >= .70))
    save_json(args.output/'external_validation_predictions.json', predictions)
    save_json(target, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
