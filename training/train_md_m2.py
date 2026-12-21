"""Matched KFE finetuning: Kinetics backbone versus the frozen M1 MD backbone."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback
import zipfile

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r2plus1d_18

try:
    from . import train_kfe_video as base
    from .md_data import sha256, write_json
    from .train_md import save_pt, worker_setup
except ImportError:
    import train_kfe_video as base
    from md_data import sha256, write_json
    from train_md import save_pt, worker_setup

PROTOCOL = 'fitness_aqa_md_m2_pair_v1'
ARMS = ('kinetics', 'md')


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.partial.json')
    write_json(temporary, value)
    temporary.replace(path)


def event(directory, value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    with (Path(directory)/'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(text+'\n')
    print(text, flush=True)


@contextmanager
def pair_lock(directory):
    """OS releases this lock even if a kernel or process disappears."""
    with (Path(directory)/'.runner.lock').open('a+b') as stream:
        if stream.seek(0, 2) == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def status(directory):
    directory = Path(directory)
    active = False
    if (directory/'.runner.lock').exists():
        try:
            with pair_lock(directory): pass
        except (BlockingIOError, PermissionError, OSError) as error:
            if getattr(error, 'errno', None) not in (11, 13, 35): raise
            active = True
    result = dict(runner_active=active, arms={}, pair_complete=(directory/'pair_summary.json').is_file())
    for arm in ARMS:
        root = directory/arm
        progress = {}
        for name in ('training_summary.json', 'progress.json'):
            if (root/name).is_file(): progress[name] = json.loads((root/name).read_text(encoding='utf-8'))
        result['arms'][arm] = progress
    if (directory/'failure.json').is_file():
        result['last_failure'] = json.loads((directory/'failure.json').read_text(encoding='utf-8'))
    return result


def load_data(root, reference):
    root = Path(root).resolve()
    if sha256(root/'dataset.json') != reference['labeled_dataset_sha256']:
        raise ValueError('KFE dataset differs from the frozen M2 reference')
    data = base.read_dataset(root)
    if data.get('formal_test_included'):
        raise ValueError('Formal test is prohibited in M2')
    rows = [r for r in data['samples'] if not r.get('augmentation')]
    if sorted(r['id'] for r in rows) != reference['original_ids']:
        raise ValueError('Original sample IDs differ')
    data['samples'] = rows
    base.check_dataset(root, data)
    return data


class Videos(Dataset):
    def __init__(self, root, rows, config, training=False):
        self.root, self.rows, self.config = Path(root), rows, config
        self.epoch, self.training = 0, training

    def __len__(self): return len(self.rows)

    def sample_settings(self, index):
        rng = random.Random(self.config['seed']+self.epoch*1000003+index)
        return dict(flip=rng.random() < .5, brightness=rng.uniform(.9, 1.1)) if self.training else dict(flip=False, brightness=1.)

    def __getitem__(self, index):
        row = self.rows[index]
        x = base.read_clip(self.root/row['path'], 0., row['duration'], self.config['frames'],
                           self.config['size'], **self.sample_settings(index))
        return x, torch.tensor(float(row['label']))


def head_hash(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.fc.state_dict().items()):
        digest.update(key.encode()); digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def classifier(args, reference):
    torch.manual_seed(args.seed)
    model = r2plus1d_18(weights=None)
    width = model.fc.in_features
    model.fc = torch.nn.Identity()
    if not args.smoke:
        info = reference['initializations'][args.arm]
        path = Path(args.initial_dir)/info['file']
        if sha256(path) != info['sha256']:
            raise ValueError('M1 encoder checksum mismatch for '+args.arm)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if (checkpoint['epoch'] != info['epoch'] or checkpoint['config']['smoke']
                or checkpoint['config']['dataset_sha256'] != reference['m0_dataset_sha256']):
            raise ValueError('Wrong MD encoder epoch, data or smoke mode')
        model.load_state_dict(checkpoint['encoder'], strict=True)
    # The classifier consumes the same random numbers independently of backbone contents.
    torch.manual_seed(args.seed+817)
    model.fc = torch.nn.Linear(width, 1)
    return model


def batches(dataset, args, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(args.seed+dataset.epoch),
                      worker_init_fn=worker_setup, persistent_workers=False,
                      pin_memory=args.device == 'cuda')


@torch.inference_mode()
def predict(model, dataset, args, device):
    model.eval()
    scores = []
    for x, _ in batches(dataset, args):
        with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
            value = model(x.to(device)).flatten().sigmoid().float().cpu().tolist()
        scores.extend(value)
    return [dict(id=r['id'], group=r['group'], label=r['label'], score=s) for r,s in zip(dataset.rows, scores)]


def settings(args, reference, model, ratio):
    return dict(protocol=PROTOCOL, arm=args.arm, smoke=args.smoke, seed=args.seed,
                frames=args.frames, size=args.size, batch_size=args.batch_size, workers=args.workers,
                epochs=args.epochs, lr=args.lr, optimizer='Adam; weight_decay=0',
                positive_loss_weight=ratio, trainable='all backbone layers and classifier, including BN statistics',
                sampling='uniform full exported video; no label-conditioned sampling',
                augmentation='clip-consistent flip p=.5, brightness uniform .9 to 1.1; fit only',
                selection='maximum development AP; earliest epoch on ties',
                threshold_selection='calibration only; maximize recall with precision>=.85 and >=10 positive predictions',
                target_precision=.85, target_recall=.70,
                initial_classifier_sha256=head_hash(model),
                initialization=reference['initializations'][args.arm] if not args.smoke else 'same random backbone in both smoke arms',
                labeled_dataset_sha256=reference['labeled_dataset_sha256'],
                reference_sha256=sha256(args.experiment),
                implementation_sha256={n:sha256(Path(__file__).with_name(n)) for n in
                    ('train_md_m2.py','train_md.py','md_data.py','train_kfe_video.py')})


def train_arm(args, data, reference):
    device, output = torch.device(args.device), Path(args.output)
    if not args.smoke and (device.type != 'cuda' or not torch.cuda.is_available()):
        raise ValueError('Formal M2 requires CUDA')
    if not args.smoke and (args.frames, args.size, args.epochs) != (32,112,20):
        raise ValueError('Formal pair fixes 32 frames, size 112, 20 epochs')
    partitions = {p:[r for r in data['samples'] if r['partition'] == p] for p in ('fit','development')}
    if args.smoke:
        partitions = {p:[next(r for r in rows if r['label']==label) for label in (0,1)] for p,rows in partitions.items()}
    positive = sum(r['label'] for r in partitions['fit'])
    ratio = (len(partitions['fit'])-positive)/positive
    model = classifier(args, reference)
    config = settings(args, reference, model, ratio)
    previous = None
    if output.exists():
        if not args.resume: raise ValueError('Arm directory exists; explicitly resume it')
        previous = torch.load(output/'last_state.pt', map_location='cpu', weights_only=True)
        if previous['config'] != config: raise ValueError('Resume configuration or initialization changed')
    elif args.resume:
        raise ValueError('Missing arm to resume')
    else:
        output.mkdir(parents=True)
        save_json(output/'config.json', config)
    if previous and previous['epoch'] >= args.epochs and (output/'training_summary.json').exists():
        return json.loads((output/'training_summary.json').read_text(encoding='utf-8'))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = (torch.amp.GradScaler('cuda', enabled=device.type == 'cuda') if hasattr(torch.amp,'GradScaler')
              else torch.cuda.amp.GradScaler(enabled=device.type == 'cuda'))
    history, completed, best_ap, best_name, elapsed_before = [], 0, -1., None, 0.
    if previous:
        model.load_state_dict(previous['model'], strict=True)
        optimizer.load_state_dict(previous['optimizer']); scaler.load_state_dict(previous['scaler'])
        history, completed, best_ap = previous['history'], previous['epoch'], previous['best_ap']
        best_name, elapsed_before = previous['best_name'], previous['elapsed_seconds']
        if (output/'training_summary.json').exists():
            old = json.loads((output/'training_summary.json').read_text(encoding='utf-8'))
            elapsed_before = max(elapsed_before, old['elapsed_seconds'])
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ratio, device=device))
    fit = Videos(args.data, partitions['fit'], config, training=True)
    dev = Videos(args.data, partitions['development'], config)
    start = time.monotonic()
    def save_last():
        save_pt(output/'last_state.pt',dict(config=config, model={k:v.detach().cpu() for k,v in model.state_dict().items()},
            optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),history=history,epoch=completed,
            best_ap=best_ap,best_name=best_name,elapsed_seconds=elapsed_before+time.monotonic()-start))
    if previous is None: save_last()
    state = 'budget_stopped'
    try:
        for epoch in range(completed+1,args.epochs+1):
            if elapsed_before+time.monotonic()-start >= args.max_hours*3600: break
            fit.epoch=epoch
            model.train()
            loss_sum,seen,last_log=0.,0,time.monotonic()
            loader=batches(fit,args,shuffle=True)
            for step,(x,y) in enumerate(loader,1):
                optimizer.zero_grad(set_to_none=True)
                x,y=x.to(device),y.to(device)
                with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                    loss=criterion(model(x).flatten(),y)
                if not torch.isfinite(loss): raise ValueError('Nonfinite KFE loss')
                scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
                loss_sum+=float(loss.detach())*len(y);seen+=len(y)
                if step==1 or step%25==0 or time.monotonic()-last_log>45:
                    progress=dict(arm=args.arm,epoch=epoch,batch=step,batches=len(loader),loss=loss_sum/seen)
                    save_json(output/'progress.json',progress);event(output,progress);last_log=time.monotonic()
            predictions=predict(model,dev,args,device)
            metrics=base.metrics(predictions,.5)
            history.append(dict(epoch=epoch,loss=loss_sum/seen,development=metrics))
            if metrics['average_precision']>best_ap:
                best_ap=metrics['average_precision'];best_name=f'best_epoch{epoch}.pt'
                save_pt(output/best_name,dict(config=config,epoch=epoch,model={k:v.detach().cpu() for k,v in model.state_dict().items()}))
            completed=epoch
            save_last();save_json(output/'history.json',history);event(output,dict(arm=args.arm,**history[-1]))
        if completed>=args.epochs:state='complete'
    except KeyboardInterrupt:
        state='interrupted_resume_from_last_complete_epoch'
    summary=dict(arm=args.arm,status=state,smoke=args.smoke,completed_epochs=completed,planned_epochs=args.epochs,
                 selected_checkpoint=best_name,best_development_AP=best_ap,
                 elapsed_seconds=elapsed_before+time.monotonic()-start,max_hours_cumulative=args.max_hours,
                 calibration_used=False,external_validation_used=False,formal_test_used=False)
    save_json(output/'training_summary.json',summary);event(output,summary)
    return summary


def check_pair(configs):
    if set(configs)!=set(ARMS): raise ValueError('Both arms are required')
    common=[]
    for arm in ARMS:
        cfg=configs[arm]
        if cfg['arm']!=arm: raise ValueError('Wrong arm in paired configuration')
        common.append({k:v for k,v in cfg.items() if k not in ('arm','initialization')})
    if common[0]!=common[1]: raise ValueError('Paired settings or classifier initialization differ')


def targeted_metrics(rows,threshold):
    result=base.metrics(rows,threshold)
    result['target_met']=bool(result['precision'] is not None and result['precision']>=.85 and result['recall']>=.70)
    return result


def evaluate_pair(args,data,reference):
    output=Path(args.output)
    configs={a:json.loads((output/a/'config.json').read_text(encoding='utf-8')) for a in ARMS}
    check_pair(configs)
    models={}
    for arm in ARMS:
        summary=json.loads((output/arm/'training_summary.json').read_text(encoding='utf-8'))
        if summary['status']!='complete' or summary['completed_epochs']!=configs[arm]['epochs']:
            raise ValueError('Both arms must complete the same epoch budget before comparison')
        path=output/arm/summary['selected_checkpoint']
        models[arm]=dict(checkpoint=str(path),checkpoint_sha256=sha256(path))
    target=output/'pair_summary.json'
    if target.exists():
        cached=json.loads(target.read_text(encoding='utf-8'))
        if cached['models']!=models: raise ValueError('Existing comparison uses different checkpoints')
        return cached
    results={}
    for arm in ARMS:
        cfg=configs[arm]
        checkpoint=torch.load(models[arm]['checkpoint'],map_location='cpu',weights_only=True)
        if checkpoint['config']!=cfg or cfg['smoke']!=args.smoke: raise ValueError('Checkpoint settings mismatch')
        model=r2plus1d_18(weights=None);model.fc=torch.nn.Linear(model.fc.in_features,1)
        model.load_state_dict(checkpoint['model'],strict=True);model.to(args.device)
        score_rows={}
        for part in ('calibration','external_validation'):
            rows=[r for r in data['samples'] if r['partition']==part]
            if args.smoke:rows=[next(r for r in rows if r['label']==label) for label in (0,1)]
            score_rows[part]=predict(model,Videos(args.data,rows,cfg),args,torch.device(args.device))
        threshold=base.select_threshold(score_rows['calibration'],minimum_precision=.85,minimum_predictions=10)
        results[arm]=dict(selected_epoch=checkpoint['epoch'],threshold=threshold,
            calibration=targeted_metrics(score_rows['calibration'],threshold),
            external_validation=targeted_metrics(score_rows['external_validation'],threshold),
            external_validation_at_0_5=targeted_metrics(score_rows['external_validation'],.5))
        save_json(output/arm/'evaluation.json',results[arm])
        for part,rows in score_rows.items():save_json(output/arm/(part+'_predictions.json'),rows)
        del model
        if args.device=='cuda':torch.cuda.empty_cache()
    a,b=[results[arm]['external_validation'] for arm in ARMS]
    delta={k:b[k]-a[k] if b[k] is not None and a[k] is not None else None for k in ('precision','recall','f1','average_precision')}
    result=dict(protocol=PROTOCOL,smoke=args.smoke,models=models,results=results,md_minus_kinetics=delta,
                paired_settings_verified=True,threshold_selected_on='calibration_only',
                comparison_is_blind=False,formal_test_evaluated=False,
                interpretation='single-seed development comparison; no deployment approval',
                labeled_dataset_sha256=reference['labeled_dataset_sha256'])
    save_json(target,result);event(output,result)
    return result


def export_pair(directory):
    directory=Path(directory).resolve()
    pair=json.loads((directory/'pair_summary.json').read_text(encoding='utf-8'))
    targets=[]
    for kind in ('reports','weights'):
        target=directory.parent/(directory.name+'_'+kind+'.zip')
        if not target.exists():
            temporary=target.with_suffix('.partial.zip')
            with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED) as z:
                if kind=='reports':
                    for path in directory.rglob('*'):
                        if path.is_file() and path.name not in ('runner.json','launcher.json') and path.suffix in ('.json','.jsonl','.png','.log'):
                            z.write(path,directory.name+'/'+str(path.relative_to(directory)).replace('\\','/'))
                else:
                    for arm in ARMS:
                        z.write(pair['models'][arm]['checkpoint'],directory.name+'/'+arm+'/best.pt')
            with zipfile.ZipFile(temporary) as z:
                if z.testzip() is not None:raise ValueError('Result ZIP CRC failed')
            temporary.replace(target)
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:raise ValueError('Existing result ZIP CRC failed')
        targets.append(dict(path=str(target),bytes=target.stat().st_size,sha256=sha256(target)))
    return targets


def run_pair(args,data,reference):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    with pair_lock(output):
        save_json(output/'experiment.json',reference)
        save_json(output/'runner.json',dict(pid=os.getpid(),state='running'))
        try:
            for arm in ARMS:
                job=argparse.Namespace(**vars(args));job.arm=arm;job.output=output/arm
                job.resume=(job.output/'last_state.pt').is_file()
                result=train_arm(job,data,reference)
                if result['status']!='complete':
                    save_json(output/'runner.json',dict(pid=os.getpid(),state='awaiting_resume',arm=arm))
                    return result
            result=evaluate_pair(args,data,reference)
            files=export_pair(output)
            save_json(output/'exports.json',files)
            save_json(output/'runner.json',dict(pid=os.getpid(),state='complete'))
            return result
        except BaseException as error:
            save_json(output/'failure.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
            save_json(output/'runner.json',dict(pid=os.getpid(),state='failed'))
            raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('audit','train','run-pair','evaluate-pair','status','export'))
    parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--experiment',type=Path,default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--initial-dir',type=Path)
    parser.add_argument('--arm',choices=ARMS,default='kinetics')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs',type=int,default=20)
    parser.add_argument('--frames',type=int,default=32)
    parser.add_argument('--size',type=int,default=112)
    parser.add_argument('--batch-size',type=int,default=5)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--max-hours',type=float,default=4.)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args(argv)
    if args.command in ('status','export'):
        if args.output is None:parser.error('--output required')
        result=status(args.output) if args.command=='status' else export_pair(args.output)
        print(json.dumps(result,ensure_ascii=False));return result
    if args.data is None:parser.error('--data required')
    if min(args.epochs,args.frames,args.size,args.batch_size,args.lr,args.max_hours)<=0 or args.workers<0:
        parser.error('Invalid settings')
    reference=json.loads(args.experiment.read_text(encoding='utf-8'))
    if reference['protocol']!=PROTOCOL:raise ValueError('Wrong M2 experiment')
    data=load_data(args.data,reference)
    torch.set_num_threads(4)
    if args.command=='audit':
        result=dict(original_videos=len(data['samples']),partitions=dict(Counter(r['partition'] for r in data['samples'])),
                    offline_augmentation_used=False,formal_test_included=False)
        print(json.dumps(result));return result
    if args.output is None:parser.error('--output required')
    if args.command=='train':return train_arm(args,data,reference)
    if args.command=='evaluate-pair':return evaluate_pair(args,data,reference)
    return run_pair(args,data,reference)


if __name__=='__main__':main()
