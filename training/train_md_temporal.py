"""M4: full-video KFE loss plus known-interval short-clip supervision."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import random
import time
import traceback
import zipfile

import numpy as np
import torch

try:
    from . import train_md_resolution as shared
except ImportError:
    import train_md_resolution as shared

m2 = shared.m2
PROTOCOL = 'kfe_md_temporal_aux_v1'
AUX_WEIGHT = .5
LOCAL_SECONDS = 2.


def local_window(row, frames, seed):
    rng = random.Random(seed)
    for _ in range(16):
        start, end = m2.base.training_window(row, LOCAL_SECONDS, rng)
        times = np.rint(np.linspace(start, end, frames, endpoint=False)*row['fps'])/row['fps']
        hits = sum(any(a <= t <= b for a,b in row['intervals']) for t in times)
        if not row['label'] or hits:
            return start, end, row['label'], int(hits)
    # Unknown evidence is excluded from the auxiliary loss, never relabeled as noerror.
    return start, end, -1, 0


class TrainingVideos(m2.Videos):
    def __init__(self, root, rows, config):
        if any(r['partition'] != 'fit' or r.get('augmentation') for r in rows):
            raise ValueError('Error intervals are used only on original fit videos')
        super().__init__(root, rows, config, training=True)

    def auxiliary_settings(self, index):
        return local_window(self.rows[index], self.config['frames'],
                            self.config['seed']+self.epoch*1000003+index+1234567)

    def __getitem__(self, index):
        whole, label = super().__getitem__(index)
        start, end, target, _ = self.auxiliary_settings(index)
        local = m2.base.read_clip(self.root/self.rows[index]['path'], start, end,
            self.config['frames'], self.config['size'], **self.sample_settings(index))
        return whole, label, local, torch.tensor(float(target))


@contextmanager
def fixed_auxiliary_bn(model):
    states = [(layer, layer.training) for layer in model.modules()
              if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)]
    for layer, _ in states: layer.eval()
    try:
        yield
    finally:
        for layer, training in states: layer.train(training)


def training_step(model, batch, criterion, optimizer, scaler, device, weight=AUX_WEIGHT):
    whole, label, local, target = batch
    optimizer.zero_grad(set_to_none=True)
    whole, label = whole.to(device), label.to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
        main_loss = criterion(model(whole).flatten(), label)
    if not torch.isfinite(main_loss): raise ValueError('Nonfinite main loss')
    scaler.scale(main_loss).backward()
    valid = target >= 0
    auxiliary_loss = 0.
    if weight and valid.any():
        # The full-video graph has been released. Local clips add gradients but no BN updates.
        with fixed_auxiliary_bn(model), torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            value = criterion(model(local[valid].to(device)).flatten(), target[valid].to(device))
        if not torch.isfinite(value): raise ValueError('Nonfinite auxiliary loss')
        scaler.scale(weight*value).backward()
        auxiliary_loss = float(value.detach())
    scaler.step(optimizer); scaler.update()
    return float(main_loss.detach()), auxiliary_loss, int(valid.sum())


def configuration(args, reference, model, data):
    config = shared.config_for(args, reference, model, data)
    config.update(protocol=PROTOCOL, auxiliary_loss_weight=AUX_WEIGHT, local_seconds=LOCAL_SECONDS,
                  auxiliary_bn_updates=False, local_evidence='fit error intervals only; uncovered positive clips ignored')
    config['implementation_sha256'][Path(__file__).name] = m2.sha256(__file__)
    return config


def sampling_audit(data, args):
    rows = [r for r in data['samples'] if r['partition'] == 'fit']
    counts, unknown = Counter(), []
    minimum_hits = args.frames
    for epoch in range(1, args.epochs+1):
        for index, row in enumerate(rows):
            start, end, label, hits = local_window(row, args.frames, args.seed+epoch*1000003+index+1234567)
            if not 0 <= start < end <= row['duration']+1e-6: raise ValueError('Bad local window')
            counts[str(label)] += 1
            if row['label'] and label >= 0: minimum_hits = min(minimum_hits, hits)
            if label < 0: unknown.append(dict(epoch=epoch, id=row['id']))
    return dict(fit_videos=len(rows), planned_epochs=args.epochs, local_target_counts=dict(counts),
                positive_minimum_sampled_error_frames=minimum_hits, unknown_examples=unknown[:20],
                unknown_total=len(unknown), formal_test_used=False)


def memory_check(args, reference, data):
    model = m2.classifier(args, reference).to(args.device).train()
    config = configuration(args, reference, model, data)
    rows = [r for r in data['samples'] if r['partition'] == 'fit']
    dataset = TrainingVideos(args.data, rows, config); dataset.epoch = 1
    samples = [dataset[i % len(dataset)] for i in range(args.batch_size)]
    batch = tuple(torch.stack([r[k] for r in samples]) for k in range(4))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    device = torch.device(args.device)
    scaler = (torch.amp.GradScaler('cuda', enabled=device.type == 'cuda') if hasattr(torch.amp, 'GradScaler')
              else torch.cuda.amp.GradScaler(enabled=device.type == 'cuda'))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config['positive_loss_weight'], device=device))
    if device.type == 'cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    completed, attempts = 0, 0
    while completed < 2 and attempts < 10:
        training_step(model, batch, criterion, optimizer, scaler, device); attempts += 1
        completed = max((int(v['step']) for v in optimizer.state.values() if 'step' in v), default=0)
    if completed < 2: raise ValueError('AMP skipped too many preflight updates; inspect gradient stability')
    if device.type == 'cuda': torch.cuda.synchronize()
    result = dict(optimizer_steps=completed, backward_attempts=attempts, batch_size=args.batch_size, size=args.size, frames=args.frames,
                  seconds_per_step=(time.monotonic()-start)/completed, purpose='technical check; model discarded')
    if device.type == 'cuda': result['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
    return result


def preflight(args, reference, data):
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    with m2.pair_lock(output):
        target = output/'plan.json'
        if target.is_file(): return json.loads(target.read_text(encoding='utf-8'))
        if not args.smoke and (args.device != 'cuda' or not torch.cuda.is_available()):
            raise ValueError('Formal preflight requires CUDA')
        model = m2.classifier(args, reference)
        config = configuration(args, reference, model, data); del model
        if not args.smoke:
            shared.compare_settings(reference['baseline']['config'], config)
            if m2.sha256(args.baseline_checkpoint) != reference['baseline']['checkpoint_sha256']:
                raise ValueError('Wrong completed 160 control checkpoint')
        try:
            probe = memory_check(args, reference, data)
        except torch.cuda.OutOfMemoryError:
            raise RuntimeError('batch 5显存不足：保留本次目录；不能直接减小批量后与历史组比较。') from None
        finally:
            if args.device == 'cuda': torch.cuda.empty_cache()
        audit = sampling_audit(data, args); m2.save_json(output/'sampling_audit.json', audit)
        if audit['unknown_total'] > .05*args.epochs*sum(r['label'] for r in data['samples'] if r['partition'] == 'fit'):
            raise ValueError('More than 5% of positive short clips have no sampled error evidence')
        plan = dict(protocol=PROTOCOL, smoke=args.smoke, config=config, reference_sha256=m2.sha256(args.experiment),
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0) if args.device == 'cuda' else 'cpu',
                    memory_probe=probe, reuse_historical_video_only=True, new_training_runs=1)
        m2.save_json(target, plan); return plan


def train(args, reference, data):
    output = Path(args.output)/'temporal_aux'; device = torch.device(args.device)
    model = m2.classifier(args, reference)
    config = configuration(args, reference, model, data)
    parts = {p:[r for r in data['samples'] if r['partition'] == p] for p in ('fit', 'development')}
    if args.smoke:
        parts = {p:[next(r for r in rows if r['label'] == label) for label in (0,1)] for p,rows in parts.items()}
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
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config['positive_loss_weight'], device=device))
    history, completed, best_ap, best_name, elapsed_before = [], 0, -1., None, 0.
    if previous:
        model.load_state_dict(previous['model'], strict=True)
        optimizer.load_state_dict(previous['optimizer']); scaler.load_state_dict(previous['scaler'])
        history, completed, best_ap = previous['history'], previous['epoch'], previous['best_ap']
        best_name, elapsed_before = previous['best_name'], previous['elapsed_seconds']
        if (output/'training_summary.json').exists():
            elapsed_before = max(elapsed_before, json.loads((output/'training_summary.json').read_text(encoding='utf-8'))['elapsed_seconds'])
    fit = TrainingVideos(args.data, parts['fit'], config)
    dev = m2.Videos(args.data, parts['development'], config)
    start = time.monotonic()
    def save_last():
        shared.save_pt(output/'last_state.pt', dict(config=config, model={k:v.detach().cpu() for k,v in model.state_dict().items()},
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), history=history, epoch=completed,
            best_ap=best_ap, best_name=best_name, elapsed_seconds=elapsed_before+time.monotonic()-start))
    if previous is None: save_last()
    state = 'budget_stopped'
    try:
        for epoch in range(completed+1, args.epochs+1):
            if elapsed_before+time.monotonic()-start >= args.max_hours*3600: break
            fit.epoch = epoch; model.train(); main_sum, aux_sum, seen, eligible = 0., 0., 0, 0
            loader = m2.batches(fit, args, shuffle=True); last_log = time.monotonic()
            for step, batch in enumerate(loader, 1):
                main_loss, auxiliary_loss, n = training_step(model, batch, criterion, optimizer, scaler, device)
                main_sum += main_loss*len(batch[1]); seen += len(batch[1]); aux_sum += auxiliary_loss*n; eligible += n
                if step == 1 or step % 25 == 0 or time.monotonic()-last_log > 45:
                    progress = dict(epoch=epoch, batch=step, batches=len(loader), video_loss=main_sum/seen,
                                    auxiliary_loss=aux_sum/max(1,eligible), local_eligible=eligible)
                    m2.save_json(output/'progress.json', progress); m2.event(output, progress); last_log = time.monotonic()
            rows = m2.predict(model, dev, args, device); metrics = m2.base.metrics(rows, .5)
            history.append(dict(epoch=epoch, video_loss=main_sum/seen, auxiliary_loss=aux_sum/max(1,eligible),
                loss=main_sum/seen+AUX_WEIGHT*aux_sum/max(1,eligible), auxiliary_eligible=eligible, development=metrics))
            if metrics['average_precision'] > best_ap:
                best_ap, best_name = metrics['average_precision'], f'best_epoch{epoch}.pt'
                shared.save_pt(output/best_name, dict(config=config, epoch=epoch, model={k:v.detach().cpu() for k,v in model.state_dict().items()}))
            completed = epoch
            save_last(); m2.save_json(output/'history.json', history); m2.event(output, history[-1])
        if completed >= args.epochs: state = 'complete'
    except KeyboardInterrupt:
        state = 'interrupted_resume_from_last_complete_epoch'
    summary = dict(status=state, completed_epochs=completed, selected_checkpoint=best_name, smoke=args.smoke,
        elapsed_seconds=elapsed_before+time.monotonic()-start, max_hours_cumulative=args.max_hours,
        best_development_AP=best_ap, calibration_used=False, external_validation_used=False, formal_test_used=False)
    m2.save_json(output/'training_summary.json', summary); m2.event(output, summary); return summary


def evaluate(args, reference, data):
    output = Path(args.output); target = output/'comparison.json'
    if target.exists(): return json.loads(target.read_text(encoding='utf-8'))
    directory = output/'temporal_aux'
    summary = json.loads((directory/'training_summary.json').read_text(encoding='utf-8'))
    if summary['status'] != 'complete' or summary['completed_epochs'] != args.epochs:
        raise ValueError('Complete all planned epochs before comparison')
    checkpoint = directory/summary['selected_checkpoint']
    result, predictions, config = shared.evaluate_one(args, data, checkpoint, directory)
    baseline = reference['baseline']
    if not args.smoke: shared.compare_settings(baseline['config'], config)
    old_result = baseline['evaluation']
    old_predictions = baseline['predictions']['external_validation']
    if args.smoke:
        ids = {r['id'] for r in predictions['external_validation']}
        old_predictions = [r for r in old_predictions if r['id'] in ids]
        old_result = dict(external_validation=m2.targeted_metrics(old_predictions, baseline['evaluation']['threshold']))
    lookup = {r['id']:r for r in old_predictions}
    if set(lookup) != {r['id'] for r in predictions['external_validation']}: raise ValueError('Comparison IDs differ')
    with (output/'case_comparison.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['id','label','score_video_only','score_temporal_aux','detected_video_only','detected_temporal_aux'])
        for row in predictions['external_validation']:
            old = lookup[row['id']]
            if row['label'] != old['label']: raise ValueError('Comparison labels differ')
            scores = [old['score'], row['score']]; cuts = [baseline['evaluation']['threshold'], result['threshold']]
            writer.writerow([row['id'], row['label'], *scores, *[s >= c if c is not None else '' for s,c in zip(scores,cuts)]])
    a, b = old_result['external_validation'], result['external_validation']
    comparison = dict(protocol=PROTOCOL, smoke=args.smoke, results=dict(video_only=old_result, temporal_aux=result),
        treatment_minus_control={k:b[k]-a[k] if a[k] is not None and b[k] is not None else None
                                 for k in ('precision','recall','f1','average_precision')},
        checkpoints=dict(video_only=dict(path=str(args.baseline_checkpoint),sha256=m2.sha256(args.baseline_checkpoint)),
                         temporal_aux=dict(path=str(checkpoint),sha256=m2.sha256(checkpoint))),
        threshold_selected_on='calibration_only', comparison_is_blind=False, formal_test_evaluated=False,
        historical_control_reused=True, only_training_factor_changed='additional known-interval clip loss; no extra auxiliary BN statistics')
    m2.save_json(target, comparison); return comparison


def status(output):
    output = Path(output); result = m2.status(output)
    result.pop('arms'); result.pop('pair_complete'); result['complete'] = (output/'comparison.json').is_file()
    result['training'] = {p.name:json.loads(p.read_text(encoding='utf-8')) for p in
        (output/'temporal_aux/training_summary.json', output/'temporal_aux/progress.json') if p.is_file()}
    if (output/'plan.json').is_file(): result['plan'] = json.loads((output/'plan.json').read_text(encoding='utf-8'))
    return result


def export_results(output):
    output = Path(output)
    comparison = json.loads((output/'comparison.json').read_text(encoding='utf-8'))
    files = []
    for kind in ('reports','weights'):
        target = output.parent/(output.name+'_'+kind+'.zip')
        if not target.exists():
            temporary = target.with_suffix('.partial.zip')
            with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as archive:
                if kind == 'reports':
                    for p in sorted(output.rglob('*')):
                        if p.is_file() and p.suffix in ('.json','.jsonl','.csv','.log') and p.name != 'exports.json':
                            archive.write(p, output.name+'/'+p.relative_to(output).as_posix())
                else:
                    for arm,item in comparison['checkpoints'].items():
                        archive.write(item['path'], output.name+'/'+arm+'/best.pt')
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip() is not None: raise ValueError('Result ZIP CRC failure')
            temporary.replace(target)
        files.append(dict(path=str(target),bytes=target.stat().st_size,sha256=m2.sha256(target)))
    return files


def run(args, reference, data):
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    with m2.pair_lock(output):
        plan = json.loads((output/'plan.json').read_text(encoding='utf-8'))
        model = m2.classifier(args, reference); config = configuration(args, reference, model, data); del model
        if plan['reference_sha256'] != m2.sha256(args.experiment) or plan['config'] != config or plan['torch'] != str(torch.__version__):
            raise ValueError('Preflight configuration or environment changed')
        if not args.smoke and m2.sha256(args.baseline_checkpoint) != reference['baseline']['checkpoint_sha256']:
            raise ValueError('Historical control changed')
        m2.save_json(output/'experiment.json', reference)
        try:
            result = train(args, reference, data)
            if result['status'] != 'complete': return result
            result = evaluate(args, reference, data)
            m2.save_json(output/'exports.json', export_results(output))
            return result
        except BaseException as error:
            m2.save_json(output/'failure.json', dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit','preflight','run','status','export'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--experiment', type=Path, default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--initial-dir', type=Path)
    parser.add_argument('--baseline-checkpoint', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    for name,value in [('epochs',20),('frames',32),('size',160),('batch-size',5),('workers',2),('seed',42)]:
        parser.add_argument('--'+name, type=int, default=value)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--max-hours', type=float, default=6.)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv); args.arm = 'md'
    if args.command in ('status','export'):
        result = status(args.output) if args.command == 'status' else export_results(args.output)
    else:
        if args.data is None: parser.error('--data required')
        if min(args.epochs,args.frames,args.size,args.batch_size,args.lr,args.max_hours) <= 0 or args.workers < 0:
            parser.error('Invalid settings')
        if not args.smoke and (args.epochs,args.frames,args.size,args.batch_size,args.workers,args.seed,args.lr) != (20,32,160,5,2,42,1e-4):
            raise ValueError('Formal study fixes the completed 160 control recipe')
        if args.smoke and args.epochs > 2: raise ValueError('Smoke check limited to two epochs')
        reference = json.loads(args.experiment.read_text(encoding='utf-8'))
        if reference['protocol'] != PROTOCOL: raise ValueError('Wrong temporal experiment')
        for name, expected in reference['code_sha256'].items():
            if m2.sha256(Path(__file__).with_name(name)) != expected: raise ValueError('Frozen code changed: '+name)
        data = m2.load_data(args.data, reference); torch.set_num_threads(4)
        if args.command == 'audit': result = sampling_audit(data, args)
        elif args.command == 'preflight': result = preflight(args, reference, data)
        else: result = run(args, reference, data)
    print(json.dumps(result, ensure_ascii=False)); return result


if __name__ == '__main__': main()
