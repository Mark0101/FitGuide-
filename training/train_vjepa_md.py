"""V-JEPA MD adaptation, with batch-level checkpoints and no KFE labels."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
import traceback
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,Subset

try:
    from . import train_vjepa_j0 as base
except ImportError:
    import train_vjepa_j0 as base

probe=base.probe
shared=base.shared
PROTOCOL='fitness_aqa_vjepa_md_v1'


def load_data(root,reference):
    data=probe.md.load_data(root,reference['md_dataset_sha256'])
    if data['provenance']['frozen_dataset_sha256']!=reference['labeled_dataset_sha256']:
        raise ValueError('MD protection uses another labeled dataset')
    return data


class Triplets(Dataset):
    def __init__(self,root,rows,config,validation=False):
        self.root=root;self.rows=rows;self.config=config;self.validation=validation;self.epoch=0
        expected='ssl_validation' if validation else 'ssl_train'
        if any(r['partition']!=expected for r in rows):raise ValueError('MD partition differs')
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];cfg=self.config
        epoch=0 if self.validation else self.epoch
        rng=random.Random(cfg['seed']+epoch*1000003+index+(970003 if self.validation else 0))
        indices=[np.rint(np.linspace(a,b,cfg['frames'])).astype(int).tolist()
            for a,b in ((0,row['turn_frame']),(row['turn_frame'],row['frames']-1))]
        first,second=[torch.from_numpy(probe.media.read_frames(self.root/row['video'],ix,cfg['size'])).permute(0,3,1,2).float()/255 for ix in indices]
        reverse_pair=rng.random()<.5
        clips=[first.flip(0),first.flip(0),second] if reverse_pair else [first,first,second.flip(0)]
        values=[]
        for clip in clips:
            x,_=probe.md.augment_clip(clip,rng)
            values.append((x.permute(1,0,2,3)-probe.MEAN)/probe.STD)
        return torch.stack(values)


def build(args,reference):
    torch.manual_seed(42)
    encoder=probe.build_encoder(args.assets,reference['probe_reference'])
    probe.configure_scope(encoder,'last2');return encoder


def configuration(args,reference):
    return dict(reference['md_recipe'],protocol=PROTOCOL,smoke=args.smoke,
        epochs=2 if args.smoke else reference['md_recipe']['epochs'],
        dataset_sha256=reference['md_dataset_sha256'],official_encoder_sha256=reference['encoder_sha256'],
        reference_sha256=shared.sha256(args.reference),augmentation=probe.md.AUGMENTATION,
        normalization='ImageNet',feature='mean final-layer 768D tokens; no projection or L2 normalization',
        loss='softplus(euclidean(A,P)-euclidean(A,N))',
        torch=str(torch.__version__),device=args.device,
        gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',
        amp_dtype='bfloat16' if args.device=='cuda' and torch.cuda.is_bf16_supported() else 'float16' if args.device=='cuda' else 'float32')


def loader(dataset,args,indices=None):
    source=dataset if indices is None else Subset(dataset,indices)
    return DataLoader(source,batch_size=4,num_workers=args.workers,shuffle=False,
        generator=torch.Generator().manual_seed(42+dataset.epoch),worker_init_fn=probe.md.worker_setup,
        pin_memory=args.device=='cuda',persistent_workers=False)


def empty_stats():return dict(count=0,loss=0.,positive_distance=0.,negative_distance=0.,correct=0)


def add_stats(stats,loss,dap,dan):
    count=len(dap);stats['count']+=count;stats['loss']+=float(loss.detach())*count
    stats['positive_distance']+=float(dap.detach().sum());stats['negative_distance']+=float(dan.detach().sum())
    stats['correct']+=int((dap<dan).sum())


def metrics(stats):
    n=stats['count']
    if not n:raise ValueError('Empty MD pass')
    return dict(triplets=n,loss=stats['loss']/n,positive_distance=stats['positive_distance']/n,
        negative_distance=stats['negative_distance']/n,rank_accuracy=stats['correct']/n)


def forward_loss(encoder,x,args,dtype):
    with torch.autocast(device_type=args.device,dtype=dtype,enabled=args.device=='cuda'):
        features=[probe.pooled_features(encoder,part.to(args.device))[0] for part in x.unbind(1)]
        loss,dap,dan=probe.md.distance_ratio_loss(*features)
    if not torch.isfinite(loss):raise ValueError('Nonfinite MD loss')
    return loss,dap,dan,features[0]


def update(encoder,x,optimizer,scaler,args,dtype):
    before=base.optimizer_steps(optimizer)
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss,dap,dan,_=forward_loss(encoder,x,args,dtype)
        scaler.scale(loss).backward();scaler.unscale_(optimizer)
        finite=all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in encoder.parameters() if p.requires_grad)
        if not finite and not scaler.is_enabled():raise ValueError('Nonfinite MD gradients')
        scaler.step(optimizer);scaler.update()
        if base.optimizer_steps(optimizer)==before+1:return loss,dap,dan
    raise ValueError('No real MD optimizer update after 12 attempts')


@torch.inference_mode()
def monitor(encoder,dataset,args,dtype,budget):
    encoder.eval();stats=empty_stats();features=[]
    for x in loader(dataset,args):
        budget.check();loss,dap,dan,feature=forward_loss(encoder,x,args,dtype)
        add_stats(stats,loss,dap,dan);features.append(feature.float().cpu())
    feature=torch.cat(features)
    return dict(metrics(stats),embedding_std=float(feature.std(dim=0,unbiased=False).mean()),
        embedding_norm=float(feature.norm(dim=1).mean()))


def delta(encoder,config,epoch,steps):
    return dict(protocol=PROTOCOL,config=config,epoch=epoch,optimizer_steps=steps,
        encoder_trainable={n:p.detach().cpu().clone() for n,p in encoder.named_parameters() if p.requires_grad})


def restore(encoder,state,config):
    if state['protocol']!=PROTOCOL or state['config']!=config:raise ValueError('MD checkpoint recipe changed')
    if set(state['encoder_trainable'])!={n for n,p in encoder.named_parameters() if p.requires_grad}:
        raise ValueError('MD trainable encoder keys differ')
    full=encoder.state_dict();full.update(state['encoder_trainable']);encoder.load_state_dict(full,strict=True)


def train(args,reference,data):
    args.output.mkdir(parents=True,exist_ok=True)
    with shared.pair_lock(args.output):
        config=configuration(args,reference);config_path=args.output/'config.json'
        if config_path.exists() and probe.read_json(config_path)!=config:raise ValueError('MD resume settings changed')
        shared.save_json(config_path,config)
        summary_path=args.output/'md_summary.json';best_path=args.output/'best_md.pt'
        if summary_path.exists():
            saved=probe.read_json(summary_path)
            if saved['status']=='complete':
                if saved['checkpoint_sha256']!=shared.sha256(best_path):raise ValueError('Completed MD checkpoint changed')
                return saved
        (args.output/'pause_requested').unlink(missing_ok=True)
        budget=base.Budget(args.output,args.max_hours)
        encoder=build(args,reference);frozen=probe.frozen_hash(encoder);encoder.to(args.device)
        optimizer=torch.optim.AdamW([p for p in encoder.parameters() if p.requires_grad],lr=config['lr'],weight_decay=config['weight_decay'])
        dtype,scaler=base.amp_settings(config)
        rows={p:[r for r in data['samples'] if r['partition']==p] for p in ('ssl_train','ssl_validation')}
        if args.smoke:rows={p:rs[:4] for p,rs in rows.items()}
        sets={p:Triplets(args.md_data,rs,config,validation=p=='ssl_validation') for p,rs in rows.items()}
        state=dict(epoch=1,next_sample=0,steps=0,best=float('inf'),best_epoch=0,history=[],stats=empty_stats())
        last=args.output/'last_md_state.pt'
        if last.exists():
            payload=torch.load(last,map_location='cpu',weights_only=True);restore(encoder,payload,config)
            optimizer.load_state_dict(payload['optimizer']);scaler.load_state_dict(payload['scaler']);state=payload['progress']
            torch.set_rng_state(payload['rng'])
            if args.device=='cuda':torch.cuda.set_rng_state_all(payload['cuda_rng'])
            if base.optimizer_steps(optimizer)!=state['steps']:raise ValueError('MD optimizer/update progress differs')
        def checkpoint():
            payload=delta(encoder,config,state['epoch']-1,state['steps'])
            payload.update(progress=state,optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else [])
            probe.md.save_pt(last,payload)
        def summary(status):
            result=dict(protocol=PROTOCOL,status=status,smoke=args.smoke,planned_epochs=config['epochs'],completed_epochs=state['epoch']-1,
                selected_epoch=state['best_epoch'],optimizer_steps=state['steps'],next_sample=state['next_sample'],
                best_ssl_validation_loss=state['best'] if math.isfinite(state['best']) else None,
                checkpoint_sha256=shared.sha256(best_path) if best_path.exists() else None,
                official_encoder_sha256=reference['encoder_sha256'],selection='minimum fixed ssl_validation loss; earliest tie; epoch>=1',
                downstream_KFE_evaluated=False,elapsed_seconds=budget.save(status)['elapsed_seconds'])
            shared.save_json(summary_path,result);return result
        checkpoint()
        try:
            initial=args.output/'initial_monitor.json'
            if not initial.exists():shared.save_json(initial,monitor(encoder,sets['ssl_validation'],args,dtype,budget))
            while state['epoch']<=config['epochs']:
                dataset=sets['ssl_train'];dataset.epoch=state['epoch'];encoder.train()
                order=torch.randperm(len(dataset),generator=torch.Generator().manual_seed(42+state['epoch'])).tolist()
                for x in loader(dataset,args,order[state['next_sample']:]):
                    budget.check();loss,dap,dan=update(encoder,x,optimizer,scaler,args,dtype)
                    add_stats(state['stats'],loss,dap,dan);state['next_sample']+=len(x);state['steps']+=1
                    if state['steps']%20==0 or state['next_sample']==len(dataset):
                        elapsed=budget.save()['elapsed_seconds']
                        planned_steps=math.ceil(len(dataset)/4)*config['epochs']
                        progress=dict(stage='MD_adaptation',epoch=state['epoch'],planned_epochs=config['epochs'],
                            samples=state['next_sample'],samples_per_epoch=len(dataset),optimizer_steps=state['steps'],
                            elapsed_seconds=elapsed,estimated_remaining_seconds=elapsed/state['steps']*(planned_steps-state['steps']),
                            estimate_includes_startup_and_monitoring=True,**metrics(state['stats']))
                        shared.save_json(args.output/'progress.json',progress);print(json.dumps(progress),flush=True)
                    if state['steps']%50==0:checkpoint()
                validation=monitor(encoder,sets['ssl_validation'],args,dtype,budget)
                if probe.frozen_hash(encoder)!=frozen:raise ValueError('Frozen MD encoder changed')
                entry=dict(epoch=state['epoch'],optimizer_steps=state['steps'],training=metrics(state['stats']),validation=validation)
                if validation['loss']<state['best']:
                    state['best']=validation['loss'];state['best_epoch']=state['epoch']
                    probe.md.save_pt(best_path,delta(encoder,config,state['epoch'],state['steps']))
                state['history'].append(entry);state['epoch']+=1;state['next_sample']=0;state['stats']=empty_stats()
                shared.save_json(args.output/'history.json',state['history']);checkpoint();print(json.dumps(entry),flush=True)
            (args.output/'failure.json').unlink(missing_ok=True)
            return summary('complete')
        except (base.StopRun,KeyboardInterrupt) as error:
            checkpoint();return summary(str(error) or 'interrupted')
        except BaseException as error:
            checkpoint();summary('failed');shared.save_json(args.output/'failure.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()));raise


def load_selected(encoder,md_run,reference,smoke):
    summary=probe.read_json(md_run/'md_summary.json')
    if summary['status']!='complete' or summary['completed_epochs']!= (2 if smoke else reference['md_recipe']['epochs']):
        raise ValueError('Finish the complete MD stage before KFE training')
    if summary['smoke']!=smoke or summary['selected_epoch']<1:raise ValueError('Wrong MD stage')
    path=md_run/'best_md.pt'
    if shared.sha256(path)!=summary['checkpoint_sha256']:raise ValueError('Selected MD checkpoint changed')
    state=torch.load(path,map_location='cpu',weights_only=True);config=state['config']
    if config['smoke']!=smoke or config['epochs']!=summary['planned_epochs'] or state['optimizer_steps']<1:
        raise ValueError('MD checkpoint stage differs')
    if config['official_encoder_sha256']!=reference['encoder_sha256'] or config['dataset_sha256']!=reference['md_dataset_sha256']:
        raise ValueError('MD source identity differs')
    if state['epoch']!=summary['selected_epoch'] or state['protocol']!=PROTOCOL:raise ValueError('MD selection metadata differs')
    for k,v in reference['md_recipe'].items():
        if k!='epochs' and config[k]!=v:raise ValueError('MD recipe differs: '+k)
    restore(encoder,state,config);return summary

