"""M3: change spatial resolution while preserving the completed M2 recipe."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time
import traceback
import zipfile

import cv2
import numpy as np
import torch
from torchvision.models.video import r2plus1d_18

try:
    from . import train_md_m2 as m2
    from .train_md import save_pt
except ImportError:
    import train_md_m2 as m2
    from train_md import save_pt

PROTOCOL = 'kfe_md_spatial_resolution_v1'
MATCH_KEYS = ('smoke', 'seed', 'frames', 'batch_size', 'workers', 'epochs', 'lr',
              'optimizer', 'positive_loss_weight', 'trainable', 'sampling', 'augmentation',
              'selection', 'threshold_selection', 'target_precision', 'target_recall',
              'initial_classifier_sha256', 'initialization', 'labeled_dataset_sha256')


def config_for(args, reference, model, data):
    fit = [r for r in data['samples'] if r['partition'] == 'fit']
    positive = sum(r['label'] for r in fit)
    config = m2.settings(args, reference, model, (len(fit)-positive)/positive)
    config['protocol'] = PROTOCOL
    config['implementation_sha256'][Path(__file__).name] = m2.sha256(__file__)
    return config


def compare_settings(a, b):
    changed = [key for key in MATCH_KEYS if a.get(key) != b.get(key)]
    if changed:
        raise ValueError('Resolution comparison changed other settings: '+', '.join(changed))


def job_args(args, size, batch_size, output=None):
    job = argparse.Namespace(**vars(args))
    job.arm, job.size, job.batch_size = 'md', size, batch_size
    if output is not None:
        job.output = Path(output)
    return job


def load_reference(args):
    reference = json.loads(args.experiment.read_text(encoding='utf-8'))
    if reference['protocol'] != PROTOCOL:
        raise ValueError('Wrong resolution experiment')
    for name, expected in reference['code_sha256'].items():
        if m2.sha256(Path(__file__).with_name(name)) != expected:
            raise ValueError('Frozen source differs: '+name)
    data = m2.load_data(args.data, reference)
    return reference, data


def preflight_step(args, reference, data, batch_size, size):
    """Two genuine Adam updates include gradients, optimizer state and AMP memory."""
    device = torch.device(args.device)
    job = job_args(args, size, batch_size)
    model = m2.classifier(job, reference).to(device).train()
    fit = [r for r in data['samples'] if r['partition'] == 'fit']
    dataset = m2.Videos(args.data, fit, dict(seed=args.seed, frames=args.frames, size=size), True)
    dataset.epoch = 1
    x = torch.stack([dataset[i % len(dataset)][0] for i in range(batch_size)]).to(device)
    y = torch.tensor([fit[i % len(fit)]['label'] for i in range(batch_size)], device=device).float()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.BCEWithLogitsLoss()
    scaler = (torch.amp.GradScaler('cuda', enabled=device.type == 'cuda') if hasattr(torch.amp, 'GradScaler')
              else torch.cuda.amp.GradScaler(enabled=device.type == 'cuda'))
    if device.type == 'cuda':
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            loss = criterion(model(x).flatten(), y)
        if not torch.isfinite(loss):
            raise ValueError('Preflight nonfinite loss')
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
    if device.type == 'cuda': torch.cuda.synchronize()
    result = dict(size=size, batch_size=batch_size, seconds_per_step=(time.monotonic()-start)/2,
                  optimizer_steps=2, purpose='memory/technical check; model discarded')
    if device.type == 'cuda':
        result.update(peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
    return result


def preflight(args, reference, data):
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    with m2.pair_lock(output):
        target = output/'plan.json'
        if target.exists():
            plan = json.loads(target.read_text(encoding='utf-8'))
            if plan['reference_sha256'] != m2.sha256(args.experiment) or plan['smoke'] != args.smoke:
                raise ValueError('Existing plan belongs to a different experiment')
            return plan
        if not args.smoke and (args.device != 'cuda' or not torch.cuda.is_available()):
            raise ValueError('Formal resolution preflight requires CUDA')
        model = m2.classifier(job_args(args, args.size, args.batch_size), reference)
        config = config_for(job_args(args, args.size, args.batch_size), reference, model, data)
        del model
        baseline = reference['baseline']
        if not args.smoke:
            compare_settings(baseline['config'], config)
            if m2.sha256(args.baseline_checkpoint) != baseline['checkpoint_sha256']:
                raise ValueError('Wrong completed M2 MD checkpoint')
        attempts, batch_size, reuse = [], args.batch_size, not args.smoke
        try:
            attempts.append(preflight_step(args, reference, data, batch_size, args.size))
        except torch.cuda.OutOfMemoryError:
            if args.smoke: raise
            torch.cuda.empty_cache()
            attempts.append(dict(size=args.size, batch_size=batch_size, out_of_memory=True))
            batch_size, reuse = 2, False
            attempts.append(preflight_step(args, reference, data, batch_size, args.size))
        finally:
            if args.device == 'cuda': torch.cuda.empty_cache()
        sizes = [args.size] if reuse else [args.control_size, args.size]
        plan = dict(protocol=PROTOCOL, smoke=args.smoke, reference_sha256=m2.sha256(args.experiment),
                    batch_size=batch_size, reuse_historical_112=reuse, train_sizes=sizes,
                    control_size=args.control_size, target_size=args.size, frames=args.frames,
                    epochs=args.epochs, seed=args.seed, lr=args.lr, workers=args.workers,
                    probes=attempts, torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else 'cpu',
                    note='Batch size 2 requires BOTH resolutions to be retrained; no gradient accumulation substitute.')
        m2.save_json(target, plan)
        return plan


def train_one(args, data, reference):
    """Same optimizer, epoch RNG, batches, BN and loss as frozen M2; separate run files."""
    device, output = torch.device(args.device), Path(args.output)
    model = m2.classifier(args, reference)
    config = config_for(args, reference, model, data)
    parts = {p:[r for r in data['samples'] if r['partition'] == p] for p in ('fit', 'development')}
    if args.smoke:
        parts = {p:[next(r for r in rows if r['label'] == label) for label in (0, 1)] for p, rows in parts.items()}
    previous = None
    if output.exists():
        previous = torch.load(output/'last_state.pt', map_location='cpu', weights_only=True)
        if previous['config'] != config: raise ValueError('Resume configuration changed')
    else:
        output.mkdir(parents=True); m2.save_json(output/'config.json', config)
    if previous and previous['epoch'] >= args.epochs and (output/'training_summary.json').exists():
        return json.loads((output/'training_summary.json').read_text(encoding='utf-8'))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = (torch.amp.GradScaler('cuda', enabled=device.type == 'cuda') if hasattr(torch.amp, 'GradScaler')
              else torch.cuda.amp.GradScaler(enabled=device.type == 'cuda'))
    history, completed, best_ap, best_name, elapsed_before = [], 0, -1., None, 0.
    if previous:
        model.load_state_dict(previous['model'], strict=True)
        optimizer.load_state_dict(previous['optimizer']); scaler.load_state_dict(previous['scaler'])
        history, completed, best_ap = previous['history'], previous['epoch'], previous['best_ap']
        best_name, elapsed_before = previous['best_name'], previous['elapsed_seconds']
        if (output/'training_summary.json').exists():
            elapsed_before = max(elapsed_before, json.loads((output/'training_summary.json').read_text(encoding='utf-8'))['elapsed_seconds'])
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config['positive_loss_weight'], device=device))
    fit = m2.Videos(args.data, parts['fit'], config, training=True)
    dev = m2.Videos(args.data, parts['development'], config)
    start = time.monotonic()
    def save_last():
        save_pt(output/'last_state.pt', dict(config=config, model={k:v.detach().cpu() for k,v in model.state_dict().items()},
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), history=history, epoch=completed,
            best_ap=best_ap, best_name=best_name, elapsed_seconds=elapsed_before+time.monotonic()-start))
    if previous is None: save_last()
    state = 'budget_stopped'
    try:
        for epoch in range(completed+1, args.epochs+1):
            if elapsed_before+time.monotonic()-start >= args.max_hours*3600: break
            fit.epoch = epoch; model.train()
            loss_sum, seen, last_log = 0., 0, time.monotonic()
            loader = m2.batches(fit, args, shuffle=True)
            for step, (x, y) in enumerate(loader, 1):
                optimizer.zero_grad(set_to_none=True)
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                    loss = criterion(model(x).flatten(), y)
                if not torch.isfinite(loss): raise ValueError('Nonfinite KFE loss')
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                loss_sum += float(loss.detach())*len(y); seen += len(y)
                if step == 1 or step % 25 == 0 or time.monotonic()-last_log > 45:
                    progress = dict(size=args.size, epoch=epoch, batch=step, batches=len(loader), loss=loss_sum/seen)
                    m2.save_json(output/'progress.json', progress); m2.event(output, progress); last_log = time.monotonic()
            rows = m2.predict(model, dev, args, device)
            metrics = m2.base.metrics(rows, .5)
            history.append(dict(epoch=epoch, loss=loss_sum/seen, development=metrics))
            if metrics['average_precision'] > best_ap:
                best_ap, best_name = metrics['average_precision'], f'best_epoch{epoch}.pt'
                save_pt(output/best_name, dict(config=config, epoch=epoch, model={k:v.detach().cpu() for k,v in model.state_dict().items()}))
            completed = epoch
            save_last(); m2.save_json(output/'history.json', history); m2.event(output, dict(size=args.size, **history[-1]))
        if completed >= args.epochs: state = 'complete'
    except KeyboardInterrupt:
        state = 'interrupted_resume_from_last_complete_epoch'
    summary = dict(status=state, completed_epochs=completed, selected_checkpoint=best_name,
                   elapsed_seconds=elapsed_before+time.monotonic()-start, max_hours_cumulative=args.max_hours,
                   best_development_AP=best_ap, smoke=args.smoke, calibration_used=False,
                   external_validation_used=False, formal_test_used=False)
    m2.save_json(output/'training_summary.json', summary); m2.event(output, dict(size=args.size, **summary))
    return summary


def selected_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = r2plus1d_18(weights=None); model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval(), checkpoint['config']


def evaluate_one(args, data, path, directory):
    model, config = selected_model(path, torch.device(args.device))
    scores = {}
    for part in ('calibration', 'external_validation'):
        rows = [r for r in data['samples'] if r['partition'] == part]
        if args.smoke: rows = [next(r for r in rows if r['label'] == label) for label in (0, 1)]
        scores[part] = m2.predict(model, m2.Videos(args.data, rows, config), args, torch.device(args.device))
        m2.save_json(directory/(part+'_predictions.json'), scores[part])
    cutoff = m2.base.select_threshold(scores['calibration'])
    result = dict(threshold=cutoff, calibration=m2.targeted_metrics(scores['calibration'], cutoff),
                  external_validation=m2.targeted_metrics(scores['external_validation'], cutoff),
                  external_validation_at_0_5=m2.targeted_metrics(scores['external_validation'], .5))
    m2.save_json(directory/'evaluation.json', result)
    return result, scores, config


def patch_masks(width, height, size, roi):
    """A coarse lower-person patch and identical-area patch outside the reviewed person ROI."""
    scale = size/max(width, height); rw, rh = round(width*scale), round(height*scale)
    left, top = (size-rw)//2, (size-rh)//2
    x0, y0, x1, y1 = [int(round(v)) for v in
        (left+roi[0]*rw, top+roi[1]*rh, left+roi[2]*rw, top+roi[3]*rh)]
    w, h = max(1, (x1-x0)//2), max(1, (y1-y0)//4)
    x, y = (x0+x1-w)//2, min(top+rh-h, y0+int(.60*(y1-y0)))
    body = (x, y, x+w, y+h)
    background = None
    for bx, by in ((left, top), (left+rw-w, top), (left, top+rh-h), (left+rw-w, top+rh-h)):
        if bx+w <= x0 or bx >= x1 or by+h <= y0 or by >= y1:
            background = (bx, by, bx+w, by+h); break
    if background is None: return None
    masks = []
    for a, b, c, d in (body, background):
        mask = torch.zeros(size, size, dtype=torch.bool); mask[b:d, a:c] = True; masks.append(mask)
    if not int(masks[0].sum()) or int(masks[0].sum()) != int(masks[1].sum()):
        raise ValueError('Intervention areas differ')
    return masks


@torch.inference_mode()
def sensitivity(args, data, reference, checkpoints, output):
    records, skipped = [], []
    lookup = {r['id']:r for r in data['samples']}
    for size, path in checkpoints.items():
        model, config = selected_model(path, torch.device(args.device))
        for item in reference.get('diagnostic_cases', []):
            row = lookup[item['id']]
            if row['partition'] != 'development' or row['sha256'] != item['sha256']:
                raise ValueError('Sensitivity accepts frozen development cases only')
            capture = cv2.VideoCapture(str(args.data/row['path']))
            width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
            capture.release()
            masks = patch_masks(width, height, size, item['roi'])
            if masks is None:
                skipped.append(dict(size=size, id=row['id'], reason='no_equal_area_background_patch')); continue
            x = m2.base.read_clip(args.data/row['path'], 0., row['duration'], config['frames'], size)
            fill = (torch.full_like(m2.base.MEAN, 114/255)-m2.base.MEAN)/m2.base.STD
            values = []
            for mask in (None, *masks):
                value = x.clone()
                if mask is not None: value[:, :, mask] = fill.expand_as(value)[:, :, mask]
                with torch.autocast(device_type=args.device, enabled=args.device == 'cuda'):
                    values.append(float(model(value[None].to(args.device)).flatten().sigmoid().float().cpu()))
            records.append(dict(size=size, id=row['id'], label=row['label'], original=values[0],
                hide_lower_person_patch=values[1], hide_background_patch=values[2], area_pixels=int(masks[0].sum()),
                lower_patch_score_drop=values[0]-values[1], background_patch_score_drop=values[0]-values[2]))
        del model
        if args.device == 'cuda': torch.cuda.empty_cache()
    result = dict(records=records, skipped=skipped, used_for_model_or_threshold_selection=False,
        limitation='Coarse lower-person ROI is not a knee annotation; occlusion shifts input distribution. Exploratory evidence only.')
    m2.save_json(output/'sensitivity.json', result)
    return result


def evaluate(args, data, reference, plan):
    output = Path(args.output); target = output/'comparison.json'
    if target.exists(): return json.loads(target.read_text(encoding='utf-8'))
    control, treatment = plan['control_size'], plan['target_size']
    results, predictions, configs, checkpoints = {}, {}, {}, {}
    for size in (control, treatment):
        if size == control and plan['reuse_historical_112']:
            old = reference['baseline']
            results[size], predictions[size], configs[size] = old['evaluation'], old['predictions'], old['config']
            checkpoints[size] = args.baseline_checkpoint
        else:
            directory = output/f'size{size}'
            summary = json.loads((directory/'training_summary.json').read_text(encoding='utf-8'))
            if summary['status'] != 'complete' or summary['completed_epochs'] != args.epochs:
                raise ValueError('Complete the same epoch budget before evaluation')
            checkpoints[size] = directory/summary['selected_checkpoint']
            results[size], predictions[size], configs[size] = evaluate_one(args, data, checkpoints[size], directory)
    compare_settings(configs[control], configs[treatment])
    a, b = [results[s]['external_validation'] for s in (control, treatment)]
    delta = {k:b[k]-a[k] if a[k] is not None and b[k] is not None else None
             for k in ('precision', 'recall', 'f1', 'average_precision')}
    meta = {r['id']:r for r in data['samples']}
    rows_a = {r['id']:r for r in predictions[control]['external_validation']}
    rows_b = {r['id']:r for r in predictions[treatment]['external_validation']}
    if set(rows_a) != set(rows_b): raise ValueError('Comparison sample IDs differ')
    with (output/'case_comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['id', 'label', 'duration', 'score_control', 'score_160', 'detected_control', 'detected_160'])
        for identifier, row in rows_a.items():
            if row['label'] != rows_b[identifier]['label']: raise ValueError('Comparison labels differ')
            cuts = [results[s]['threshold'] for s in (control, treatment)]
            scores = [row['score'], rows_b[identifier]['score']]
            writer.writerow([identifier, row['label'], meta[identifier]['duration'], *scores,
                             *[score >= cut if cut is not None else '' for score, cut in zip(scores, cuts)]])
    sensitivity(args, data, reference, checkpoints, output)
    result = dict(protocol=PROTOCOL, smoke=args.smoke, results=results, treatment_minus_control=delta,
        checkpoints={str(s):dict(path=str(p), sha256=m2.sha256(p)) for s,p in checkpoints.items()},
        historical_control_reused=plan['reuse_historical_112'], only_training_factor_changed='spatial input resolution',
        threshold_selected_on='calibration_only', comparison_is_blind=False, formal_test_evaluated=False,
        purpose='single-seed development comparison; target remains precision>=.85 and recall>=.70')
    m2.save_json(target, result); return result


def export_results(output):
    output = Path(output)
    comparison = json.loads((output/'comparison.json').read_text(encoding='utf-8'))
    files = []
    for kind in ('reports', 'weights'):
        target = output.parent/(output.name+'_'+kind+'.zip')
        if not target.exists():
            temporary = target.with_suffix('.partial.zip')
            with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as archive:
                if kind == 'reports':
                    for p in sorted(output.rglob('*')):
                        if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv', '.log', '.jpg') and p.name != 'exports.json':
                            archive.write(p, output.name+'/'+p.relative_to(output).as_posix())
                else:
                    for size, item in comparison['checkpoints'].items():
                        archive.write(item['path'], output.name+f'/size{size}/best.pt')
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip() is not None: raise ValueError('Result ZIP CRC failed')
            temporary.replace(target)
        files.append(dict(path=str(target), bytes=target.stat().st_size, sha256=m2.sha256(target)))
    return files


def status(output):
    output = Path(output); result = m2.status(output)
    result.pop('arms'); result.pop('pair_complete')
    result['complete'] = (output/'comparison.json').is_file()
    result['runs'] = {}
    for directory in sorted(output.glob('size*')):
        result['runs'][directory.name] = {p.name:json.loads(p.read_text(encoding='utf-8')) for p in
            (directory/'training_summary.json', directory/'progress.json') if p.is_file()}
    if (output/'plan.json').is_file(): result['plan'] = json.loads((output/'plan.json').read_text(encoding='utf-8'))
    return result


def run(args, reference, data):
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    with m2.pair_lock(output):
        plan = json.loads((output/'plan.json').read_text(encoding='utf-8'))
        if plan['reference_sha256'] != m2.sha256(args.experiment) or plan['smoke'] != args.smoke:
            raise ValueError('Preflight plan changed')
        for key in ('frames', 'epochs', 'seed', 'lr', 'workers'):
            if plan[key] != getattr(args, key): raise ValueError('Preflight setting changed: '+key)
        if (plan['control_size'], plan['target_size']) != (args.control_size, args.size):
            raise ValueError('Preflight sizes changed')
        if plan['torch'] != str(torch.__version__): raise ValueError('Environment changed after preflight')
        if plan['reuse_historical_112'] and m2.sha256(args.baseline_checkpoint) != reference['baseline']['checkpoint_sha256']:
            raise ValueError('Historical checkpoint changed after preflight')
        m2.save_json(output/'experiment.json', reference)
        try:
            for size in plan['train_sizes']:
                summary = train_one(job_args(args, size, plan['batch_size'], output/f'size{size}'), data, reference)
                if summary['status'] != 'complete': return summary
            result = evaluate(job_args(args, args.size, plan['batch_size']), data, reference, plan)
            m2.save_json(output/'exports.json', export_results(output))
            return result
        except BaseException as error:
            m2.save_json(output/'failure.json', dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc()))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'preflight', 'run', 'status', 'export'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--initial-dir', type=Path)
    parser.add_argument('--baseline-checkpoint', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    for name, default in [('epochs',20), ('frames',32), ('size',160), ('control-size',112), ('batch-size',5), ('workers',2), ('seed',42)]:
        parser.add_argument('--'+name, type=int, default=default)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max-hours', type=float, default=6.)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if args.command in ('status', 'export'):
        result = status(args.output) if args.command == 'status' else export_results(args.output)
    else:
        if args.data is None: parser.error('--data required')
        if min(args.epochs, args.frames, args.size, args.control_size, args.batch_size, args.lr, args.max_hours) <= 0 or args.workers < 0:
            parser.error('Invalid settings')
        if not args.smoke and (args.epochs, args.frames, args.size, args.control_size, args.batch_size, args.seed, args.lr, args.workers) != (20,32,160,112,5,42,1e-4,2):
            raise ValueError('Formal study freezes M2 settings; only input resolution changes')
        if args.smoke and args.epochs > 2: raise ValueError('Smoke check limited to two epochs')
        reference, data = load_reference(args)
        torch.set_num_threads(4)
        if args.command == 'audit':
            result = dict(original_videos=len(data['samples']), partitions=dict(Counter(r['partition'] for r in data['samples'])),
                          offline_augmentation_used=False, formal_test_included=False)
        elif args.command == 'preflight': result = preflight(args, reference, data)
        else: result = run(args, reference, data)
    print(json.dumps(result, ensure_ascii=False)); return result


if __name__ == '__main__': main()
