"""KFE v2: fixed-count video bags, interval supervision and fit-only augmentation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .train_kfe_video import (build_model, frozen_batch_norm, metrics, read_clip,
                                  read_dataset, save_json, select_threshold, training_window)
except ImportError:  # The self-contained upload bundle keeps both scripts together.
    from train_kfe_video import (build_model, frozen_batch_norm, metrics, read_clip,
                                 read_dataset, save_json, select_threshold, training_window)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def duration_bin(duration):
    return 'under_3s' if duration < 3 else '3_to_4s' if duration < 4 else '4s_plus'


def partition_fingerprints(rows):
    keys = ('id', 'group', 'partition', 'label', 'path', 'duration', 'fps', 'intervals', 'sha256')
    result = {}
    for part in ('fit', 'development', 'calibration', 'external_validation'):
        records = [{k: r[k] for k in keys} for r in rows if r['partition'] == part]
        raw = json.dumps(sorted(records, key=lambda r: r['id']), sort_keys=True).encode()
        result[part] = hashlib.sha256(raw).hexdigest()
    return result


def read_v2_dataset(root):
    data = read_dataset(root)
    if data.get('protocol') != 'kfe_video_v2' or data.get('formal_test_included') is not False:
        raise ValueError('Expected the KFE v2 train/valid-only bundle')
    rows = data['samples']
    originals = [r for r in rows if not r.get('augmentation', False)]
    if partition_fingerprints(originals) != data['baseline_partition_fingerprints']:
        raise ValueError('Original partitions differ from the frozen v1 snapshot')
    parents = {r['id']: r for r in originals}
    for row in rows:
        if row.get('parent_id') not in parents:
            raise ValueError('Unknown augmentation parent')
        parent = parents[row['parent_id']]
        if not row.get('augmentation', False):
            if row['parent_id'] != row['id']:
                raise ValueError('Original video must be its own parent')
            continue
        if row['partition'] != 'fit' or parent['partition'] != 'fit':
            raise ValueError('Augmentation is allowed in fit only')
        for key in ('label', 'group', 'intervals', 'fps'):
            if row[key] != parent[key]:
                raise ValueError('Augmentation changed parent '+key)
        if abs(row['duration']-parent['duration']) > 1/parent['fps']+1e-6:
            raise ValueError('Augmentation changed parent timing')
    return data


def fixed_windows(duration, seconds=2., count=6):
    if min(duration, seconds) <= 0 or count < 2 or duration > seconds*count+1e-6:
        raise ValueError('Fixed windows must cover the entire video; increase count or seconds')
    length = min(duration, seconds)
    return [(float(s), float(s+length)) for s in np.linspace(0., duration-length, count)]


def known_target(row, start, end, frames):
    if not row['label']:
        return 0.
    # Outside an annotated interval is unknown, not a verified negative.
    indices = np.rint(np.linspace(start, end, frames, endpoint=False)*row['fps'])
    indices = np.clip(indices, 0, max(0, round(row['duration']*row['fps'])-1))
    return 1. if any(a <= i/row['fps'] <= b for i in indices for a, b in row['intervals']) else -1.


def aggregate_logits(logits, top_k=2):
    return logits.topk(min(top_k, logits.shape[-1]), dim=-1).values.mean(dim=-1)


def interval_loss(logits, targets):
    mask = targets >= 0
    losses = F.binary_cross_entropy_with_logits(logits, targets.clamp_min(0), reduction='none')
    return (losses*mask).sum(dim=-1)/mask.sum(dim=-1).clamp_min(1)


class VideoBags(Dataset):
    def __init__(self, root, rows, config):
        self.root, self.config, self.epoch = Path(root), config, 1
        families = defaultdict(list)
        for row in rows:
            families[row['parent_id']].append(row)
        self.families = []
        self.originals = []
        for parent_id in sorted(families):
            family = sorted(families[parent_id], key=lambda r: (r['augmentation'], r['id']))
            if family[0]['id'] != parent_id or family[0]['augmentation']:
                raise ValueError('Each training family requires its original video')
            self.families.append(family)
            self.originals.append(family[0])
        self.strata = Counter((r['label'], duration_bin(r['duration'])) for r in self.originals)
        # Weight unique parents, not the number of saved visual variants.
        self.weights = [len(self.originals)/(len(self.strata)*self.strata[
            (r['label'], duration_bin(r['duration']))]) for r in self.originals]

    def __len__(self):
        return len(self.families)

    def __getitem__(self, index):
        cfg = self.config
        family = self.families[index]
        row = family[(self.epoch-1+index) % len(family)]
        rng = random.Random(cfg['seed']+self.epoch*1000003+index)
        windows = fixed_windows(row['duration'], cfg['seconds'], cfg['clip_count'])
        windows.append(training_window(row, cfg['seconds'], rng))
        flip, brightness = rng.random() < .5, rng.uniform(.9, 1.1)
        clips = [read_clip(self.root/row['path'], a, b, cfg['frames'], cfg['size'],
                           flip=flip, brightness=brightness) for a, b in windows]
        targets = [known_target(row, a, b, cfg['frames']) for a, b in windows]
        return (torch.stack(clips), torch.tensor(float(row['label'])),
                torch.tensor(targets), torch.tensor(self.weights[index]))


@torch.inference_mode()
def predict_video(model, path, duration, config, device):
    model.eval()
    windows = fixed_windows(duration, config['seconds'], config['clip_count'])
    logits, segments = [], []
    for a, b in windows:
        x = read_clip(path, a, b, config['frames'], config['size']).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            value = model(x).flatten()[0].float()
        logits.append(value)
        segments.append({'start': a, 'end': b, 'logit': float(value), 'score': float(value.sigmoid())})
    score = aggregate_logits(torch.stack(logits), config['top_k']).sigmoid()
    return float(score), segments


def score_rows(model, root, rows, config, device):
    predictions = []
    for row in rows:
        score, segments = predict_video(model, Path(root)/row['path'], row['duration'], config, device)
        predictions.append({'id': row['id'], 'group': row['group'], 'label': row['label'],
                            'duration': row['duration'], 'score': score, 'segments': segments})
    return predictions


def summarize(predictions, threshold):
    result = metrics(predictions, threshold)
    result['target_met'] = bool(result.get('precision') is not None and
                                result['precision'] >= .85 and result['recall'] >= .70)
    result['by_duration'] = {}
    for name in ('under_3s', '3_to_4s', '4s_plus'):
        subset = [r for r in predictions if duration_bin(r['duration']) == name]
        if subset and any(r['label'] for r in subset):
            result['by_duration'][name] = metrics(subset, threshold)
    return result


def load_initial(model, root, data):
    path = Path(root)/'baseline_best.pt'
    if sha256(path) != data['initial_checkpoint_sha256']:
        raise ValueError('Initial checkpoint checksum mismatch')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['config']['smoke'] or checkpoint['dataset_sha256'] != data['baseline_manifest_sha256']:
        raise ValueError('Initial checkpoint is not the frozen full v1 experiment')
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return checkpoint['epoch']


def train(args, data, device):
    output = args.output
    if output.exists():
        raise ValueError('Output already exists; use a new run directory')
    torch.manual_seed(args.seed)
    config = {k: getattr(args, k) for k in ('frames', 'size', 'seconds', 'clip_count', 'seed')}
    config.update(model='r2plus1d_18', protocol='kfe_video_v2', top_k=2,
                  interval_loss_weight=.5, full_frame_letterbox=True, smoke=args.smoke,
                  selection='development_recall_at_precision_85_then_AP',
                  body_lr=3e-5, head_lr=1e-4, epochs=args.epochs,
                  batch_size=args.batch_size, accumulation=args.accumulation)
    model = build_model(False)
    initial_epoch = None if args.smoke else load_initial(model, args.data, data)
    model.to(device)
    fit = [r for r in data['samples'] if r['partition'] == 'fit']
    dev = [r for r in data['samples'] if r['partition'] == 'development']
    cal = [r for r in data['samples'] if r['partition'] == 'calibration']
    if args.smoke:
        parent_ids = {next(r['id'] for r in fit if r['label'] == label and not r['augmentation']) for label in (0, 1)}
        fit = [r for r in fit if r['parent_id'] in parent_ids]
        dev = [next(r for r in dev if r['label'] == label) for label in (0, 1)]
        cal = [next(r for r in cal if r['label'] == label) for label in (0, 1)]
    dataset = VideoBags(args.data, fit, config)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    body = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('fc.')]
    optimizer = torch.optim.AdamW([{'params': body, 'lr': config['body_lr']},
                                  {'params': model.fc.parameters(), 'lr': config['head_lr']}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    output.mkdir(parents=True)
    save_json(output/'config.json', config)
    save_json(output/'training_data.json', {
        'available_fit_videos': len(fit), 'unique_fit_parents': len(dataset),
        'parent_strata': {str(k): v for k, v in dataset.strata.items()},
        'sampling': 'one rotating variant per parent per epoch; equal-weight label-duration strata',
        'initial_v1_epoch': initial_epoch, 'initial_checkpoint_sha256': data['initial_checkpoint_sha256']})
    best, stale, history = (-1., -1.), 0, []
    dataset_hash = sha256(args.data/'dataset.json')
    for epoch in range(1, args.epochs+1):
        torch.manual_seed(args.seed+epoch)
        dataset.epoch = epoch
        model.train()
        frozen_batch_norm(model)
        losses = []
        for step, (bags, labels, targets, weights) in enumerate(loader):
            if step % args.accumulation == 0:
                optimizer.zero_grad(set_to_none=True)
            bags, labels, targets, weights = [v.to(device) for v in (bags, labels, targets, weights)]
            batch, count = bags.shape[:2]
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                logits = model(bags.flatten(0, 1)).reshape(batch, count).float()
                video_logits = aggregate_logits(logits[:, :config['clip_count']], config['top_k'])
                video_loss = F.binary_cross_entropy_with_logits(video_logits, labels, reduction='none')
                loss = ((video_loss+config['interval_loss_weight']*interval_loss(logits, targets))*weights).mean()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            group_start = step//args.accumulation*args.accumulation
            group_size = min(args.accumulation, len(loader)-group_start)
            scaler.scale(loss/group_size).backward()
            if (step+1) % args.accumulation == 0 or step+1 == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                scaler.step(optimizer)
                scaler.update()
            losses.append(float(loss.detach().cpu()))
            if (step+1) % 50 == 0:
                print(json.dumps({'epoch': epoch, 'step': step+1, 'steps': len(loader),
                                  'mean_loss': float(np.mean(losses))}), flush=True)
        predictions = score_rows(model, args.data, dev, config, device)
        dev_cutoff = select_threshold(predictions)
        operating = summarize(predictions, dev_cutoff)
        key = (operating['recall'] or 0., operating['average_precision'])
        entry = {'epoch': epoch, 'loss': float(np.mean(losses)),
                 'development': summarize(predictions, .5),
                 'development_operating': operating,
                 'development_threshold_is_selection_only': True}
        history.append(entry)
        save_json(output/'history.json', history)
        checkpoint = {'state_dict': model.state_dict(), 'config': config,
                      'epoch': epoch, 'dataset_sha256': dataset_hash}
        torch.save(checkpoint, output/'last.pt')
        if key > best:
            best, stale = key, 0
            torch.save(checkpoint, output/'best.pt')
        else:
            stale += 1
        print(json.dumps(entry), flush=True)
        if stale >= 2:
            break
    checkpoint = torch.load(output/'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    predictions = score_rows(model, args.data, cal, config, device)
    threshold = select_threshold(predictions)
    report = {'purpose': 'v2 development experiment, not deployment approval', 'smoke': args.smoke,
              'selected_epoch': checkpoint['epoch'], 'target_precision': .85, 'target_recall': .70,
              'threshold': threshold, 'calibration': summarize(predictions, threshold),
              'comparison_evaluated': False, 'comparison_is_blind': False,
              'formal_test_evaluated': False,
              'versions': {'torch': str(torch.__version__)}}
    save_json(output/'calibration_predictions.json', predictions)
    save_json(output/'report.json', report)
    print(json.dumps(report), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'train', 'evaluate'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('runs/kfe_v2'))
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--size', type=int, default=160)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--clip-count', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.accumulation, args.frames, args.size, args.seconds) <= 0 or args.clip_count < 2 or args.workers < 0:
        parser.error('Invalid training parameters')
    data = read_v2_dataset(args.data)
    if args.command == 'audit':
        for row in data['samples']:
            if sha256(args.data/row['path']) != row['sha256']:
                raise ValueError('Video checksum mismatch: '+row['id'])
        if sha256(args.data/'baseline_best.pt') != data['initial_checkpoint_sha256']:
            raise ValueError('Initial checkpoint checksum mismatch')
        print(json.dumps({'verified_videos': len(data['samples']), 'counts': data['counts'],
                          'original_partitions_unchanged': True, 'formal_test_included': False}), flush=True)
        return
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and not args.smoke:
        parser.error('Full training/evaluation requires a GPU')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps({'device': str(device), 'smoke': args.smoke, 'protocol': 'kfe_video_v2'}), flush=True)
    if args.command == 'train':
        return train(args, data, device)
    target = args.output/'external_validation.json'
    if target.exists():
        raise ValueError('Comparison already exists; do not repeatedly tune against this set')
    checkpoint = torch.load(args.output/'best.pt', map_location=device, weights_only=True)
    if checkpoint['dataset_sha256'] != sha256(args.data/'dataset.json'):
        raise ValueError('Evaluation dataset differs from the training snapshot')
    config = checkpoint['config']
    if config.get('protocol') != 'kfe_video_v2' or bool(config['smoke']) != args.smoke:
        raise ValueError('Evaluation protocol/smoke mode must match the checkpoint')
    model = build_model(False).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    rows = [r for r in data['samples'] if r['partition'] == 'external_validation']
    if args.smoke:
        rows = [next(r for r in rows if r['label'] == label) for label in (0, 1)]
    predictions = score_rows(model, args.data, rows, config, device)
    report = json.loads((args.output/'report.json').read_text(encoding='utf-8'))
    result = summarize(predictions, report['threshold'])
    result.update(smoke=args.smoke, threshold_selected_on='calibration_only',
                  comparison_is_blind=False, formal_test_evaluated=False)
    save_json(args.output/'external_validation_predictions.json', predictions)
    save_json(target, result)
    report['comparison_evaluated'] = True
    save_json(args.output/'report.json', report)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
