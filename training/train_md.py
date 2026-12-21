"""Fitness-AQA MD core reproduction. Self-supervision only, no KFE labels or scores."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time
import zipfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.video import r2plus1d_18
from torchvision.transforms import functional as TF, InterpolationMode

try:
    from .md_data import sha256, verify_dataset, write_json
except ImportError:
    from md_data import sha256, verify_dataset, write_json

PROTOCOL = 'fitness_aqa_md_m1_v1'
KINETICS_SHA = '91a641e6c2ab531d1aca5f4321b4d802ec5c3babc15df855cdb6e39c6a1107c8'
MEAN = torch.tensor([.43216, .394666, .37645])[:, None, None, None]
STD = torch.tensor([.22803, .22145, .216989])[:, None, None, None]
AUGMENTATION = dict(horizontal_flip_probability=.5, affine_probability=.5,
                    rotation_degrees=8., translation_fraction=.05, zoom_range=[.9, 1.1],
                    mask_probability=.25, mask_area_range=[.03, .10],
                    blur_probability=.3, blur_sigma_range=[.5, 1.2],
                    channel_swap_probability=.3, temporal_shift_max_samples=1)


def load_data(root, expected_sha=None):
    root = Path(root).resolve()
    if expected_sha and sha256(root/'dataset.json') != expected_sha:
        raise ValueError('M0 manifest differs from the frozen experiment')
    verification = verify_dataset(root)
    if set(verification['partitions']) != {'ssl_train', 'ssl_validation'}:
        raise ValueError('Both SSL train and SSL validation are required')
    return json.loads((root/'dataset.json').read_text(encoding='utf-8'))


def read_halves(root, row, size, frames=16):
    select = np.rint(np.linspace(0, 15, frames)).astype(int)
    halves = [[row[key][k] for k in select] for key in ('first_half_indices', 'second_half_indices')]
    wanted = set(halves[0]+halves[1])
    capture = cv2.VideoCapture(str(Path(root)/row['video']))
    images = {}
    try:
        if not capture.isOpened():
            raise ValueError('Cannot open '+row['id'])
        for index in range(max(wanted)+1):
            if not capture.grab():
                raise ValueError('Cannot decode frozen frame for '+row['id'])
            if index not in wanted:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise ValueError('Cannot retrieve '+row['id'])
            h, w = image.shape[:2]
            scale = size/max(h, w)
            rh, rw = max(1, round(h*scale)), max(1, round(w*scale))
            canvas = np.full((size, size, 3), 114, np.uint8)
            top, left = (size-rh)//2, (size-rw)//2
            canvas[top:top+rh, left:left+rw] = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (rw, rh), interpolation=cv2.INTER_AREA)
            images[index] = canvas
    finally:
        capture.release()
    return [torch.from_numpy(np.stack([images[i] for i in indices])).permute(0, 3, 1, 2).float()/255 for indices in halves]


def augment_clip(clip, rng):
    """One spatial/photometric transform per entire clip, never per-frame flicker."""
    x = clip.clone()
    n, _, h, w = x.shape
    shift = rng.randint(-1, 1)
    x = x[torch.arange(n).add(shift).clamp(0, n-1)]
    flip = rng.random() < .5
    if flip:
        x = x.flip(-1)
    affine = rng.random() < .5
    angle, translation, scale = 0., [0, 0], 1.
    if affine:
        angle = rng.uniform(-8, 8)
        translation = [round(rng.uniform(-.05, .05)*w), round(rng.uniform(-.05, .05)*h)]
        scale = rng.uniform(.9, 1.1)
        x = TF.affine(x, angle=angle, translate=translation, scale=scale, shear=[0., 0.],
                      interpolation=InterpolationMode.BILINEAR, fill=114/255)
    mask = None
    if rng.random() < .25:
        area = rng.uniform(.03, .10)*h*w
        ratio = rng.uniform(.5, 2.)
        mh, mw = min(h, max(1, round((area/ratio)**.5))), min(w, max(1, round((area*ratio)**.5)))
        y, z = rng.randrange(h-mh+1), rng.randrange(w-mw+1)
        x[:, :, y:y+mh, z:z+mw] = 114/255
        mask = [y, z, mh, mw]
    sigma = None
    if rng.random() < .3:
        sigma = rng.uniform(.5, 1.2)
        x = TF.gaussian_blur(x, [3, 3], [sigma, sigma])
    channels = [0, 1, 2]
    if rng.random() < .3:
        rng.shuffle(channels)
        x = x[:, channels]
    return x.clamp(0, 1), dict(temporal_shift=shift, horizontal_flip=flip, angle=angle,
                              translation=translation, scale=scale, mask=mask, blur_sigma=sigma, channels=channels)


def make_triplet(first, second, rng, augment=True):
    reverse_pair = rng.random() < .5
    inputs = [first.flip(0), first.flip(0), second] if reverse_pair else [first, first, second.flip(0)]
    outputs, transforms = [], []
    for clip in inputs:
        x, transform = augment_clip(clip, rng) if augment else (clip.clone(), {})
        outputs.append((x.permute(1, 0, 2, 3)-MEAN)/STD)
        transforms.append(transform)
    return torch.stack(outputs), dict(reversed='anchor_and_positive' if reverse_pair else 'negative', transforms=transforms)


class Triplets(Dataset):
    def __init__(self, root, rows, config, validation=False):
        self.root, self.rows, self.config = Path(root), rows, config
        self.epoch, self.validation = 0, validation

    def __len__(self):
        return len(self.rows)

    def sample(self, index):
        row = self.rows[index]
        epoch = 0 if self.validation else self.epoch
        rng = random.Random(self.config['seed']+epoch*1000003+index+(970003 if self.validation else 0))
        halves = read_halves(self.root, row, self.config['size'], self.config['frames'])
        x, meta = make_triplet(*halves, rng)
        return x, dict(id=row['id'], epoch=epoch, **meta)

    def __getitem__(self, index):
        return self.sample(index)[0]


def distance_ratio_loss(anchor, positive, negative):
    dap = torch.linalg.vector_norm(anchor.float()-positive.float(), dim=1)
    dan = torch.linalg.vector_norm(anchor.float()-negative.float(), dim=1)
    return F.softplus(dap-dan).mean(), dap, dan


def build_encoder(initial=None):
    model = r2plus1d_18(weights=None)
    if initial is not None:
        if sha256(initial) != KINETICS_SHA:
            raise ValueError('Expected the official Kinetics initialization, not a KFE checkpoint')
        model.load_state_dict(torch.load(initial, map_location='cpu', weights_only=True), strict=True)
    model.fc = torch.nn.Identity()
    return model


def worker_setup(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def loader(dataset, batch_size, workers, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      generator=torch.Generator().manual_seed(dataset.config['seed']+dataset.epoch),
                      worker_init_fn=worker_setup, persistent_workers=False, pin_memory=torch.cuda.is_available())


def pass_data(model, batches, device, optimizer=None, scaler=None, epoch=0):
    training = optimizer is not None
    model.train(training)
    features, count, loss_sum, dap_sum, dan_sum, correct = [], 0, 0., 0., 0., 0
    start, last_log = time.monotonic(), time.monotonic()
    for step, x in enumerate(batches, 1):
        x = x.to(device, non_blocking=True)
        batch = x.shape[0]
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            embedding = model(x.flatten(0, 1)).reshape(batch, 3, -1)
            loss, dap, dan = distance_ratio_loss(*embedding.unbind(1))
        if not torch.isfinite(loss):
            raise ValueError('Non-finite MD loss; stop and inspect inputs/precision')
        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            features.append(embedding[:, 0].float().detach().cpu())
        count += batch
        loss_sum += float(loss.detach())*batch
        dap_sum += float(dap.detach().sum())
        dan_sum += float(dan.detach().sum())
        correct += int((dap < dan).sum())
        if training and (step == 1 or step % 50 == 0 or time.monotonic()-last_log > 45):
            elapsed = time.monotonic()-start
            print(json.dumps(dict(epoch=epoch, batch=step, batches=len(batches), loss=loss_sum/count,
                                  elapsed_seconds=elapsed, estimated_epoch_seconds=elapsed/step*len(batches))), flush=True)
            last_log = time.monotonic()
    if not count:
        raise ValueError('Empty MD loader')
    metrics = dict(triplets=count, loss=loss_sum/count, positive_distance=dap_sum/count,
                   negative_distance=dan_sum/count, rank_accuracy=correct/count,
                   distance_gap=(dan_sum-dap_sum)/count, seconds=time.monotonic()-start)
    if features:
        feature = torch.cat(features)
        metrics.update(embedding_std=float(feature.std(dim=0, unbiased=False).mean()),
                       embedding_norm=float(feature.norm(dim=1).mean()))
    return metrics


def save_pt(path, payload):
    path = Path(path)
    temporary = path.with_suffix('.partial.pt')
    # Use Python file handling for Windows Unicode paths.
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
    temporary.replace(path)


def encoder_state(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def train(args, data, experiment):
    output, root = Path(args.output), Path(args.data).resolve()
    device = torch.device(args.device)
    if not args.smoke and (device.type != 'cuda' or not torch.cuda.is_available()):
        raise ValueError('Formal M1 requires a working CUDA GPU')
    if not args.smoke and (args.frames != 16 or args.size != 112):
        raise ValueError('Formal M1 fixes 16 frames and 112-pixel inputs; use --smoke for smaller program checks')
    if min(args.epochs, args.batch_size, args.size, args.frames) <= 0 or not 2 <= args.frames <= 16 or args.workers < 0 or args.max_hours <= 0 or args.lr <= 0:
        raise ValueError('Invalid training settings')
    config = dict(protocol=PROTOCOL, smoke=args.smoke, seed=args.seed, frames=args.frames,
                  size=args.size, batch_size=args.batch_size, lr=args.lr, epochs=args.epochs,
                  augmentation=AUGMENTATION, feature='512-dimensional backbone pooled output; no projection or L2 normalization',
                  trainable='all backbone layers including batch normalization',
                  optimizer='Adam', spatial_preprocessing='full-frame letterbox 114, Kinetics mean/std',
                  dataset_sha256=sha256(root/'dataset.json'), script_sha256=sha256(__file__),
                  initialization_sha256=None if args.smoke else KINETICS_SHA,
                  selection='lowest fixed SSL-validation distance-ratio loss, epochs >=1')
    if args.smoke and args.epochs > 2:
        raise ValueError('Smoke test is limited to at most two epochs')
    if not args.smoke and not experiment:
        raise ValueError('Formal M1 requires the prepared experiment.json')
    checkpoint = None
    if output.exists():
        if not args.resume:
            raise ValueError('Output exists; resume it explicitly or use a new directory')
        checkpoint = torch.load(output/'last_state.pt', map_location='cpu', weights_only=True)
        if checkpoint['config'] != config:
            raise ValueError('Resume settings, code, initialization or dataset changed')
        if (checkpoint['epoch'] >= args.epochs or checkpoint['elapsed_seconds'] >= args.max_hours*3600) and (output/'summary.json').is_file():
            result = json.loads((output/'summary.json').read_text(encoding='utf-8'))
            print(json.dumps(result), flush=True)
            return result
    elif args.resume:
        raise ValueError('No previous output to resume')
    else:
        output.mkdir(parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = build_encoder(None if args.smoke or checkpoint else args.initial).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = (torch.amp.GradScaler('cuda', enabled=device.type == 'cuda') if hasattr(torch.amp, 'GradScaler')
              else torch.cuda.amp.GradScaler(enabled=device.type == 'cuda'))
    datasets = [Triplets(root, [r for r in data['samples'] if r['partition'] == part], config, validation=part == 'ssl_validation')
                for part in ('ssl_train', 'ssl_validation')]
    if args.smoke:
        datasets[0].rows = datasets[0].rows[:4]
        datasets[1].rows = datasets[1].rows[:2]
    valid_loader = loader(datasets[1], args.batch_size, args.workers)
    history, completed, elapsed_before, best_loss, best_epoch = [], 0, 0., float('inf'), 0
    start = time.monotonic()
    if checkpoint:
        model.load_state_dict(checkpoint['encoder'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['scaler'])
        history, completed, elapsed_before = checkpoint['history'], checkpoint['epoch'], checkpoint['elapsed_seconds']
        best_loss, best_epoch = checkpoint['best_loss'], checkpoint['best_epoch']
        initial_metrics = checkpoint['initial_metrics']
    else:
        write_json(output/'config.json', config)
        write_json(output/'experiment.json', experiment)
        initial_metrics = pass_data(model, valid_loader, device)
        save_pt(output/'initial_encoder.pt', dict(protocol=PROTOCOL, config=config, epoch=0, encoder=encoder_state(model)))

    def save_last():
        save_pt(output/'last_state.pt', dict(protocol=PROTOCOL, config=config, epoch=completed,
                encoder=encoder_state(model), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                history=history, elapsed_seconds=elapsed_before+time.monotonic()-start,
                best_loss=best_loss, best_epoch=best_epoch, initial_metrics=initial_metrics))

    if checkpoint is None:
        save_last()
    status = 'complete' if completed >= args.epochs else 'budget_stopped'
    try:
        for epoch in range(completed+1, args.epochs+1):
            if elapsed_before+time.monotonic()-start >= args.max_hours*3600:
                break
            datasets[0].epoch = epoch
            train_metrics = pass_data(model, loader(datasets[0], args.batch_size, args.workers, shuffle=True),
                                      device, optimizer, scaler, epoch)
            validation = pass_data(model, valid_loader, device)
            history.append(dict(epoch=epoch, training=train_metrics, ssl_validation=validation))
            completed = epoch
            if validation['loss'] < best_loss:
                best_loss, best_epoch = validation['loss'], epoch
                save_pt(output/'best_encoder.pt', dict(protocol=PROTOCOL, config=config, epoch=epoch,
                                                       ssl_validation=validation, encoder=encoder_state(model)))
            save_last()
            write_json(output/'history.json', history)
            print(json.dumps(history[-1]), flush=True)
        if completed >= args.epochs:
            status = 'complete'
    except KeyboardInterrupt:
        # shortcut: resume only from the last complete epoch; partial-epoch work is discarded.
        status = 'interrupted_resume_from_last_complete_epoch'
    summary = dict(protocol=PROTOCOL, smoke=args.smoke, status=status, completed_epochs=completed,
                   planned_epochs=args.epochs, selected_epoch=best_epoch, initial_ssl_validation=initial_metrics,
                   selected_ssl_validation=next((r['ssl_validation'] for r in history if r['epoch'] == best_epoch), None),
                   training_videos=len(datasets[0]), monitoring_videos=len(datasets[1]),
                   elapsed_seconds=elapsed_before+time.monotonic()-start,
                   max_hours_cumulative=args.max_hours, budget_checked_at_epoch_boundaries=True,
                   downstream_KFE_evaluated=False, formal_test_evaluated=False,
                   no_deployment_or_accuracy_claim=True, dataset_sha256=config['dataset_sha256'],
                   initial_checkpoint_sha256=config['initialization_sha256'],
                   versions=dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__), opencv=cv2.__version__),
                   device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None)
    write_json(output/'history.json', history)
    write_json(output/'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary


def preview(root, data, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    if output.exists():
        raise ValueError('Preview directory exists; choose a new one')
    output.mkdir(parents=True)
    rows = [r for r in data['samples'] if r['partition'] == 'ssl_train']
    rows = [rows[i] for i in np.linspace(0, len(rows)-1, min(3, len(rows))).astype(int)]
    dataset = Triplets(root, rows, dict(seed=42, frames=16, size=112), validation=True)
    details = []
    for index, row in enumerate(rows):
        x, meta = dataset.sample(index)
        fig, axes = plt.subplots(3, 5, figsize=(10, 7))
        for stream in range(3):
            rgb = (x[stream]*STD+MEAN).clamp(0, 1).permute(1, 2, 3, 0).numpy()
            for column, frame in enumerate((0, 4, 8, 12, 15)):
                axes[stream, column].imshow(rgb[frame]); axes[stream, column].axis('off')
                axes[stream, column].set_title(f'{("A", "P", "N")[stream]} frame {frame}', fontsize=9)
        fig.suptitle(f'{row["id"]} | reversed: {meta["reversed"]}')
        fig.tight_layout(); fig.savefig(output/(row['id']+'.jpg'), dpi=120); plt.close(fig)
        details.append(meta)
    write_json(output/'triplets.json', details)
    print(json.dumps(dict(preview=str(output), triplets=len(details))), flush=True)


def export_run(run):
    run = Path(run).resolve()
    summary = json.loads((run/'summary.json').read_text(encoding='utf-8'))
    if summary['completed_epochs'] < 1:
        raise ValueError('No complete training epoch to export')
    outputs = []
    for name, files in [('reports', ['config.json', 'summary.json', 'history.json', 'experiment.json']),
                        ('weights', ['initial_encoder.pt', 'best_encoder.pt'])]:
        target = run.parent/(run.name+f'_epoch{summary["completed_epochs"]}_'+name+'.zip')
        if target.exists():
            with zipfile.ZipFile(target) as archive:
                if archive.testzip() is not None:
                    raise ValueError('Existing result export CRC failure')
            outputs.append(dict(path=str(target), bytes=target.stat().st_size, sha256=sha256(target)))
            continue
        temp = target.with_suffix('.partial.zip')
        with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_STORED) as archive:
            for filename in files:
                archive.write(run/filename, run.name+'/'+filename)
            if name == 'reports' and (run/'curves.png').is_file():
                archive.write(run/'curves.png', run.name+'/curves.png')
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise ValueError('Result export CRC failure')
        temp.replace(target)
        outputs.append(dict(path=str(target), bytes=target.stat().st_size, sha256=sha256(target)))
    print(json.dumps(dict(results=outputs, resume_state_remains_on_cloud=str(run/'last_state.pt'))), flush=True)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'preview', 'train', 'export'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--experiment', type=Path, default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--initial', type=Path, default=Path(__file__).with_name('r2plus1d_18-91a641e6.pth'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--frames', type=int, default=16)
    parser.add_argument('--size', type=int, default=112)
    parser.add_argument('--batch-size', type=int, default=5)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max-hours', type=float, default=4.)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.command == 'export':
        if args.output is None: parser.error('export requires --output')
        return export_run(args.output)
    if args.data is None: parser.error('--data is required')
    experiment = json.loads(args.experiment.read_text(encoding='utf-8')) if args.experiment.is_file() else {}
    data = load_data(args.data, experiment.get('dataset_sha256'))
    if args.command == 'audit':
        result = dict(protocol=PROTOCOL, verified_videos=len(data['samples']),
                      partitions=dict(Counter(r['partition'] for r in data['samples'])), supervised_labels_used=False)
        print(json.dumps(result), flush=True)
        return result
    if args.output is None: parser.error('--output is required')
    if args.command == 'preview': return preview(args.data, data, args.output)
    return train(args, data, experiment)


if __name__ == '__main__':
    main()
