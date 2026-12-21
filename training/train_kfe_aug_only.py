"""Matched KFE continuation: v1 training, original versus saved visual variants."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from . import train_kfe_video as baseline
    from .train_kfe_video_v2 import load_initial, read_v2_dataset, sha256, summarize
except ImportError:
    import train_kfe_video as baseline
    from train_kfe_video_v2 import load_initial, read_v2_dataset, sha256, summarize

PROTOCOL = 'kfe_saved_augmentation_pair'


def load_data(root, experiment):
    reference = json.loads(Path(experiment).read_text(encoding='utf-8'))
    if reference.get('protocol') != PROTOCOL:
        raise ValueError('Wrong experiment protocol')
    if sha256(Path(root)/'dataset.json') != reference['source_dataset_sha256']:
        raise ValueError('Source dataset differs from the frozen experiment reference')
    data = read_v2_dataset(root)
    if data['initial_checkpoint_sha256'] != reference['initial_checkpoint_sha256']:
        raise ValueError('Initial KFE weights differ from the experiment reference')
    return data


class ComparisonVideos(baseline.TrainingVideos):
    def __init__(self, root, rows, config, arm):
        if arm not in ('original', 'augmented'):
            raise ValueError('Unknown comparison arm')
        originals = [r for r in rows if not r['augmentation']]
        super().__init__(root, originals, config)
        self.arm = arm
        variants = defaultdict(list)
        for row in rows:
            if row['augmentation']:
                variants[row['parent_id']].append(row)
        self.families = {r['id']: [r]+sorted(variants[r['id']], key=lambda v: v['id']) for r in originals}

    def selected_row(self, index):
        parent = self.rows[index]
        family = self.families[parent['id']]
        return parent if self.arm == 'original' else family[(self.epoch-1+index) % len(family)]

    def __getitem__(self, index):
        parent, cfg = self.rows[index], self.config
        selected = self.selected_row(index)
        # The variant choice consumes no RNG; paired arms use identical times/transforms.
        rng = random.Random(cfg['seed']+self.epoch*1000003+index)
        start, end = baseline.training_window(parent, cfg['seconds'], rng)
        x = baseline.read_clip(self.root/selected['path'], start, end, cfg['frames'], cfg['size'],
                               flip=rng.random() < .5, brightness=rng.uniform(.9, 1.1))
        return x, torch.tensor(float(parent['label']))


def predictions(model, root, rows, config, device):
    result = baseline.score_rows(model, root, rows, config, device)
    for row, prediction in zip(rows, result):
        prediction['duration'] = row['duration']
    return result


def train(args, data, device):
    if args.output.exists():
        raise ValueError('Run already exists; use a new paired output directory')
    torch.manual_seed(args.seed)
    model = baseline.build_model(False)
    initial_epoch = None if args.smoke else load_initial(model, args.data, data)
    model.to(device)
    config = {key: getattr(args, key) for key in ('frames', 'size', 'seconds', 'stride', 'seed')}
    config.update(protocol=PROTOCOL, arm=args.arm, smoke=args.smoke, model='r2plus1d_18',
                  torch_version=str(torch.__version__),
                  normalization='kinetics400_v1', full_frame_letterbox=True,
                  trainable_layers=['layer3', 'layer4', 'fc'], epochs=args.epochs,
                  batch_size=args.batch_size, workers=args.workers,
                  body_lr=1e-4, head_lr=1e-3, selection='development_AP',
                  video_pooling='sliding_windows_max',
                  implementation_sha256={'trainer': sha256(__file__),
                      'v1': sha256(baseline.__file__),
                      'shared_validation': sha256(Path(__file__).with_name('train_kfe_video_v2.py'))},
                  initial_checkpoint_sha256=data['initial_checkpoint_sha256'],
                  initial_v1_epoch=initial_epoch, source_dataset_sha256=sha256(args.data/'dataset.json'))
    fit = [r for r in data['samples'] if r['partition'] == 'fit']
    dev = [r for r in data['samples'] if r['partition'] == 'development']
    cal = [r for r in data['samples'] if r['partition'] == 'calibration']
    if args.smoke:
        parents = {next(r['id'] for r in fit if r['label'] == label and not r['augmentation']) for label in (0, 1)}
        fit = [r for r in fit if r['parent_id'] in parents]
        dev = [next(r for r in dev if r['label'] == label) for label in (0, 1)]
        cal = [next(r for r in cal if r['label'] == label) for label in (0, 1)]
    dataset = ComparisonVideos(args.data, fit, config, args.arm)
    positive = sum(r['label'] for r in dataset.rows)
    ratio = (len(dataset)-positive)/positive
    config['positive_loss_weight'] = ratio
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
    body = [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('fc.')]
    optimizer = torch.optim.AdamW([{'params': body, 'lr': config['body_lr']},
                                  {'params': model.fc.parameters(), 'lr': config['head_lr']}], weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    args.output.mkdir(parents=True)
    baseline.save_json(args.output/'config.json', config)
    baseline.save_json(args.output/'training_data.json', {
        'available_fit_files': len(fit), 'effective_fit_parents_per_epoch': len(dataset),
        'parent_class_counts': dict(Counter(r['label_name'] for r in dataset.rows)),
        'family_sizes': dict(Counter(len(f) for f in dataset.families.values())),
        'offline_variants_enabled': args.arm == 'augmented',
        'online_flip_and_brightness_enabled_in_both_arms': True})
    history, best_ap, stale = [], -1., 0
    for epoch in range(1, args.epochs+1):
        torch.manual_seed(args.seed+epoch)
        dataset.epoch = epoch
        model.train()
        baseline.frozen_batch_norm(model)
        losses = []
        for step, (x, y) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                loss = criterion(model(x).flatten(), y)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            if step % 50 == 0:
                print(json.dumps({'arm': args.arm, 'epoch': epoch, 'step': step,
                                  'steps': len(loader), 'mean_loss': float(np.mean(losses))}), flush=True)
        result = predictions(model, args.data, dev, config, device)
        current = summarize(result, .5)
        entry = {'arm': args.arm, 'epoch': epoch, 'loss': float(np.mean(losses)),
                 'development': current,
                 'offline_variant_count': sum(dataset.selected_row(i)['augmentation'] for i in range(len(dataset)))}
        history.append(entry)
        baseline.save_json(args.output/'history.json', history)
        checkpoint = {'state_dict': model.state_dict(), 'config': config, 'epoch': epoch,
                      'dataset_sha256': config['source_dataset_sha256']}
        torch.save(checkpoint, args.output/'last.pt')
        if current['average_precision'] > best_ap:
            best_ap, stale = current['average_precision'], 0
            torch.save(checkpoint, args.output/'best.pt')
            baseline.save_json(args.output/'development_predictions.json', result)
        else:
            stale += 1
        print(json.dumps(entry), flush=True)
        if stale >= 3:
            break
    checkpoint = torch.load(args.output/'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    result = predictions(model, args.data, cal, config, device)
    cutoff = baseline.select_threshold(result)
    report = {'protocol': PROTOCOL, 'arm': args.arm, 'smoke': args.smoke,
              'selected_epoch': checkpoint['epoch'], 'initial_v1_epoch': initial_epoch,
              'target_precision': .85, 'target_recall': .70, 'threshold': cutoff,
              'calibration': summarize(result, cutoff), 'comparison_evaluated': False,
              'comparison_is_blind': False, 'formal_test_evaluated': False,
              'versions': {'torch': str(torch.__version__)}}
    baseline.save_json(args.output/'calibration_predictions.json', result)
    baseline.save_json(args.output/'report.json', report)
    print(json.dumps(report), flush=True)


def evaluate_one(args, data, directory, arm, device):
    checkpoint = torch.load(directory/'best.pt', map_location=device, weights_only=True)
    config = checkpoint['config']
    if config != json.loads((directory/'config.json').read_text(encoding='utf-8')):
        raise ValueError('Checkpoint settings differ from the saved run configuration')
    if (config.get('protocol') != PROTOCOL or config['arm'] != arm
            or config['smoke'] != args.smoke
            or checkpoint['dataset_sha256'] != sha256(args.data/'dataset.json')):
        raise ValueError('Checkpoint arm/protocol/smoke/dataset mismatch')
    report = json.loads((directory/'report.json').read_text(encoding='utf-8'))
    target = directory/'external_validation.json'
    model_hash = sha256(directory/'best.pt')
    if target.exists():
        result = json.loads(target.read_text(encoding='utf-8'))
        if result['checkpoint_sha256'] != model_hash or result['threshold'] != report['threshold']:
            raise ValueError('Saved comparison differs from the frozen model/threshold')
        return result
    model = baseline.build_model(False).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    rows = [r for r in data['samples'] if r['partition'] == 'external_validation']
    if args.smoke:
        rows = [next(r for r in rows if r['label'] == label) for label in (0, 1)]
    result_rows = predictions(model, args.data, rows, config, device)
    result = summarize(result_rows, report['threshold'])
    result.update(arm=arm, smoke=args.smoke, checkpoint_sha256=model_hash,
                  threshold_selected_on='calibration_only', comparison_is_blind=False,
                  formal_test_evaluated=False)
    baseline.save_json(directory/'external_validation_predictions.json', result_rows)
    baseline.save_json(target, result)
    report['comparison_evaluated'] = True
    baseline.save_json(directory/'report.json', report)
    return result


def check_pair_settings(configs):
    original, augmented = configs['original'], configs['augmented']
    if original.get('arm') != 'original' or augmented.get('arm') != 'augmented':
        raise ValueError('Both original and augmented arms are required')
    if {k: v for k, v in original.items() if k != 'arm'} != {k: v for k, v in augmented.items() if k != 'arm'}:
        raise ValueError('Paired runs differ in settings other than saved augmentation')


def evaluate_pair(args, data, device):
    configs = {arm: json.loads((args.output/arm/'config.json').read_text(encoding='utf-8'))
               for arm in ('original', 'augmented')}
    check_pair_settings(configs)
    results = {arm: evaluate_one(args, data, args.output/arm, arm, device) for arm in configs}
    original, augmented = results['original'], results['augmented']
    delta = {key: (augmented[key]-original[key] if original[key] is not None and augmented[key] is not None else None)
             for key in ('precision', 'recall', 'f1', 'average_precision')}
    result = {'protocol': PROTOCOL, 'smoke': args.smoke,
              'same_initial_weights_and_training_settings': True,
              'original': original, 'augmented': augmented, 'augmented_minus_original': delta,
              'comparison_is_blind': False, 'formal_test_evaluated': False,
              'purpose': 'single-seed development comparison, not deployment approval'}
    baseline.save_json(args.output/'pair_summary.json', result)
    print(json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'train', 'evaluate-pair'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--output', type=Path, default=Path('runs/augmentation_pair'))
    parser.add_argument('--arm', choices=('original', 'augmented'), default='original')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--size', type=int, default=160)
    parser.add_argument('--seconds', type=float, default=2.)
    parser.add_argument('--stride', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.frames, args.size, args.seconds, args.stride) <= 0 or args.stride > args.seconds or args.workers < 0:
        parser.error('Invalid training parameters')
    data = load_data(args.data, args.experiment)
    if args.command == 'audit':
        baseline.check_dataset(args.data, data)
        if sha256(args.data/'baseline_best.pt') != data['initial_checkpoint_sha256']:
            raise ValueError('Initial weight checksum mismatch')
        fit = [r for r in data['samples'] if r['partition'] == 'fit']
        originals = [r for r in fit if not r['augmentation']]
        print(json.dumps({'available_fit_files': len(fit), 'effective_parents_each_arm': len(originals),
                          'parent_classes': dict(Counter(r['label_name'] for r in originals)),
                          'original_partitions_unchanged': True, 'formal_test_included': False}), flush=True)
        return
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and not args.smoke:
        parser.error('Full training/evaluation requires a GPU')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps({'device': str(device), 'smoke': args.smoke, 'protocol': PROTOCOL,
                      'arm': args.arm if args.command == 'train' else 'both'}), flush=True)
    if args.command == 'train':
        return train(args, data, device)
    return evaluate_pair(args, data, device)


if __name__ == '__main__':
    main()
