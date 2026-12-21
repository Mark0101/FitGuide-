"""CVCSPC core: cross-source pose SSL, frozen image features, matched temporal heads."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
import traceback
import zipfile

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,Dataset
from torchvision.models import resnet18

try:
    from . import cvcspc_data as poses,train_md_m2 as shared
    from .train_md import save_pt,worker_setup,distance_ratio_loss
except ImportError:
    import cvcspc_data as poses
    import train_md_m2 as shared
    from train_md import save_pt,worker_setup,distance_ratio_loss

MEAN=torch.tensor([.485,.456,.406])[:,None,None]
STD=torch.tensor([.229,.224,.225])[:,None,None]
ARMS=('imagenet','cvcspc')


def emit(output,value):
    shared.save_json(output/'progress.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)


class StopRun(Exception):pass


class Budget:
    def __init__(self,output,hours):
        self.output=output;self.limit=hours*3600;self.start=time.monotonic()
        state=output/'run_state.json'
        self.previous=json.loads(state.read_text(encoding='utf-8'))['elapsed_seconds'] if state.is_file() else 0.
    def save(self,status='running'):
        state=dict(status=status,elapsed_seconds=self.previous+time.monotonic()-self.start)
        shared.save_json(self.output/'run_state.json',state);return state
    def check(self):
        elapsed=self.save()['elapsed_seconds']
        if (self.output/'pause_requested').exists():raise StopRun('pause_requested; resume from last complete unit')
        if elapsed>=self.limit:raise StopRun('budget_stopped; raise max-hours to resume')


def settings(args,reference):
    return dict(protocol=poses.PROTOCOL,smoke=args.smoke,seed=42,device=args.device,size=32 if args.smoke else 224,
        frames=8 if args.smoke else 200,ssl_epochs=1 if args.smoke else 100,
        head_epochs=2 if args.smoke else 30,ssl_batch=2 if args.smoke else 25,head_batch=2 if args.smoke else 32,
        ssl_lr=1e-4,head_lr=1e-3,positive_loss_weight=259/535,amp_initial_scale=1024.,
        reference_sha256=shared.sha256(args.reference),torch=str(torch.__version__),
        objective='paper Eq1: softplus(L2(A,P)-L2(A,N)); pooled 512D, no projection or L2 normalization',
        encoder='ResNet18 ImageNet V1; frozen during KFE training',
        preprocessing='full frame letterbox114, ImageNet normalization; no body crop',
        ssl_augmentation='independent horizontal flip p=.5 and brightness .9..1.1; no mask/blur/affine',
        downstream='200 uniform full-video frames, identical residual temporal head; original fit videos only',
        selection='SSL minimum fixed-monitor loss; KFE maximum development AP; earliest tie',
        threshold='calibration only; precision>=.85, maximize recall, minimum10 predictions')


def load_inputs(args,reference):
    if reference['protocol']!=poses.PROTOCOL or not reference['visual_review']['approved']:
        raise ValueError('Require reviewed CVCSPC core reference')
    for name,expected in reference['code_sha256'].items():
        if shared.sha256(Path(__file__).with_name(name))!=expected:raise ValueError('Code changed: '+name)
    if shared.sha256(args.m0/'dataset.json')!=reference['m0_dataset_sha256']:raise ValueError('Wrong M0 data')
    manifest=args.reference.with_name('pose_manifest.json')
    if shared.sha256(manifest)!=reference['pose_manifest_sha256']:raise ValueError('Wrong pose manifest')
    data=shared.load_data(args.data,reference)
    ssl=json.loads(manifest.read_text(encoding='utf-8'))
    if ssl['m0_dataset_sha256']!=reference['m0_dataset_sha256']:raise ValueError('Pose/M0 references differ')
    for row in ssl['samples']:
        if row['group'] in reference['protected_source_components']:raise ValueError('Protected source in SSL')
    if args.smoke:
        ssl=dict(ssl,samples=sum(([r for r in ssl['samples'] if r['partition']==p][:4] for p in ('ssl_train','ssl_validation')),[]))
        data=dict(data,samples=[next(r for r in data['samples'] if r['partition']==p and r['label']==label)
                               for p in shared.base.PARTITIONS for label in (0,1)])
    return ssl,data


def build_encoder(initial=None):
    model=resnet18(weights=None)
    if initial is not None:model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True),strict=True)
    model.fc=nn.Identity();return model


def initial_path(reference):
    path=Path(__file__).with_name(reference['initialization']['file'])
    if shared.sha256(path)!=reference['initialization']['sha256']:raise ValueError('Wrong ImageNet initialization')
    return path


def cache_ssl(args,rows,config,budget):
    root=args.output/'ssl_frames';root.mkdir(exist_ok=True)
    for number,row in enumerate(rows):
        budget.check();folder=root/row['id'];folder.mkdir(exist_ok=True)
        signature=dict(source=row['sha256'],frames=row['frames'],size=config['size'])
        marker=folder/'index.json'
        if marker.is_file():
            info=json.loads(marker.read_text(encoding='utf-8'))
            if info['signature']!=signature:raise ValueError('SSL frame cache belongs to another recipe')
            if not all((folder/name).is_file() for name in info['images']):raise ValueError('Incomplete SSL frame cache')
            continue
        if shared.sha256(args.m0/row['video'])!=row['sha256']:raise ValueError('SSL source changed')
        indices=sorted(set(row['frames']));images=poses.read_frames(args.m0/row['video'],indices,config['size'])
        hashes={}
        for index,image in zip(indices,images):
            name=f'{index:06}.jpg'
            ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(image,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
            if not ok:raise ValueError('Cannot encode SSL frame')
            content=encoded.tobytes();(folder/name).write_bytes(content);hashes[name]=hashlib.sha256(content).hexdigest()
        shared.save_json(marker,dict(signature=signature,images=hashes))
        if number%20==0 or number+1==len(rows):emit(args.output,dict(stage='ssl_frame_cache',video=number+1,total=len(rows)))


class Triplets(Dataset):
    def __init__(self,root,rows,training):
        self.root=root;self.rows=rows;self.training=training;self.epoch=0
        self.indices={r['id']:json.loads((root/r['id']/'index.json').read_text(encoding='utf-8')) for r in rows}
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        seed=42+index+(self.epoch*1000003 if self.training else 7000001)
        pair=poses.triplet(self.rows,index,seed);a,b=self.rows[index],self.rows[pair['peer_index']]
        rng=random.Random(seed+812);images=[]
        for row,frame in zip((a,b,b),pair['frame_indices']):
            name=f'{frame:06}.jpg';path=self.root/row['id']/name;content=path.read_bytes()
            if hashlib.sha256(content).hexdigest()!=self.indices[row['id']]['images'][name]:raise ValueError('Cached SSL frame changed')
            image=cv2.imdecode(np.frombuffer(content,np.uint8),cv2.IMREAD_COLOR)
            if image is None:raise ValueError('Cannot decode cached frame')
            x=torch.from_numpy(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/255
            if self.training:
                if rng.random()<.5:x=x.flip(-1)
                x=(x*rng.uniform(.9,1.1)).clamp(0,1)
            images.append((x-MEAN)/STD)
        return torch.stack(images)


class Residual1D(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(width,width,3,padding=dilation,dilation=dilation),nn.GroupNorm(8,width),nn.ReLU(),
            nn.Conv1d(width,width,3,padding=dilation,dilation=dilation),nn.GroupNorm(8,width))
    def forward(self,x):return F.relu(x+self.body(x))


class TemporalHead(nn.Module):
    def __init__(self,width=128):
        super().__init__();self.norm=nn.LayerNorm(512)
        self.body=nn.Sequential(nn.Conv1d(512,width,1),nn.ReLU(),*(Residual1D(width,d) for d in (1,2,4)),nn.AdaptiveAvgPool1d(1))
        self.fc=nn.Sequential(nn.Flatten(),nn.Dropout(.2),nn.Linear(width,1))
    def forward(self,x):return self.fc(self.body(self.norm(x.transpose(1,2)).transpose(1,2)))


class Features(Dataset):
    def __init__(self,root,rows):self.root=root;self.rows=rows;self.epoch=0
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];item=torch.load(self.root/(row['id'].replace(':','_')+'.pt'),map_location='cpu',weights_only=True)
        return item['features'].float().T,torch.tensor(float(row['label']))


def batches(dataset,batch,workers,shuffle=False):
    return DataLoader(dataset,batch_size=batch,num_workers=workers,shuffle=shuffle,
        generator=torch.Generator().manual_seed(42+dataset.epoch),worker_init_fn=worker_setup,
        pin_memory=torch.cuda.is_available(),persistent_workers=False)


def scaler_for(device):
    options=dict(enabled=device=='cuda',init_scale=1024.)
    return torch.amp.GradScaler('cuda',**options) if hasattr(torch.amp,'GradScaler') else torch.cuda.amp.GradScaler(**options)


def optimizer_steps(optimizer):
    return min(int(state['step']) for state in optimizer.state.values()) if optimizer.state else 0


@torch.inference_mode()
def predict_head(model,dataset,args):
    model.eval();scores=[]
    for x,_ in batches(dataset,32,args.workers):
        with torch.autocast(device_type=args.device,enabled=args.device=='cuda'):
            scores.extend(model(x.to(args.device)).flatten().sigmoid().float().cpu().tolist())
    return [dict(id=r['id'],group=r['group'],label=r['label'],score=s) for r,s in zip(dataset.rows,scores)]


def ssl_pass(model,loader,args,optimizer=None,scaler=None,output=None,budget=None):
    model.train(optimizer is not None);total=count=correct=0;std=[]
    for step,x in enumerate(loader,1):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            if (args.output/'pause_requested').exists():raise StopRun('pause_requested')
        with torch.set_grad_enabled(optimizer is not None),torch.autocast(device_type=args.device,enabled=args.device=='cuda'):
            embedding=model(x.to(args.device).flatten(0,1)).reshape(len(x),3,512)
            loss,ap,an=distance_ratio_loss(*embedding.unbind(1))
        if not torch.isfinite(loss):raise ValueError('Nonfinite SSL loss')
        if optimizer is not None:scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
        total+=float(loss.detach())*len(x);count+=len(x);correct+=int((ap<an).sum())
        std.append(float(embedding.detach().float().flatten(0,1).std(dim=0).mean()))
        if output is not None and (step==1 or step%20==0):
            emit(output,dict(stage='pose_ssl',epoch=loader.dataset.epoch,batch=step,batches=len(loader),loss=total/count))
    return dict(loss=total/count,rank_accuracy=correct/count,embedding_std=float(np.mean(std)),triplets=count)


def train_stage(args,config,tag,model,trainset,validset,budget,initialization_sha):
    root=args.output/tag;root.mkdir(parents=True,exist_ok=True)
    ssl=tag=='ssl';epochs=config['ssl_epochs' if ssl else 'head_epochs'];batch=config['ssl_batch' if ssl else 'head_batch']
    recipe=dict(config,stage=tag,initialization_sha256=initialization_sha)
    torch.manual_seed(42+817);model.to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['ssl_lr' if ssl else 'head_lr'])
    scaler=scaler_for(args.device);history=[];completed=0;best=math.inf if ssl else -math.inf;best_epoch=0
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config['positive_loss_weight'],device=args.device))
    last=root/'last_state.pt'
    def checkpoint(epoch):
        return dict(protocol=poses.PROTOCOL,config=recipe,epoch=epoch,model={k:v.detach().cpu() for k,v in model.state_dict().items()})
    def save_last():
        state=checkpoint(completed);state.update(history=history,best=best,best_epoch=best_epoch,optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else [])
        save_pt(last,state)
    if last.is_file():
        state=torch.load(last,map_location='cpu',weights_only=True)
        if state['config']!=recipe:raise ValueError('Resume recipe changed: '+tag)
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        history=state['history'];completed=state['epoch'];best=state['best'];best_epoch=state['best_epoch']
        torch.set_rng_state(state['rng'])
        if args.device=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
    else:
        shared.save_json(root/'config.json',recipe);save_pt(root/'initial.pt',checkpoint(0));save_last()
    try:
        for epoch in range(completed+1,epochs+1):
            budget.check();trainset.epoch=epoch
            previous_steps=optimizer_steps(optimizer)
            loader=batches(trainset,batch,args.workers,True)
            if ssl:
                training=ssl_pass(model,loader,args,optimizer,scaler,args.output,budget)
                metrics=ssl_pass(model,batches(validset,batch,args.workers),args)
                objective=metrics['loss'];improved=objective<best
            else:
                model.train();total=count=0
                for x,y in loader:
                    if (args.output/'pause_requested').exists():raise StopRun('pause_requested')
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=args.device,enabled=args.device=='cuda'):
                        loss=criterion(model(x.to(args.device)).flatten(),y.to(args.device))
                    if not torch.isfinite(loss):raise ValueError('Nonfinite KFE loss')
                    scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
                    total+=float(loss.detach())*len(y);count+=len(y)
                training=dict(loss=total/count)
                metrics=shared.targeted_metrics(predict_head(model,validset,args),.5)
                objective=metrics['average_precision'];improved=objective>best
            training['optimizer_steps']=optimizer_steps(optimizer)-previous_steps
            if training['optimizer_steps']==0:raise ValueError('No optimizer update completed; do not count this epoch as trained')
            completed=epoch;history.append(dict(epoch=epoch,training=training,monitor=metrics))
            if improved:best=objective;best_epoch=epoch;save_pt(root/'best.pt',checkpoint(epoch))
            save_last();shared.save_json(root/'history.json',history)
            emit(args.output,dict(stage=tag,planned_epochs=epochs,**history[-1]));budget.save()
    finally:
        shared.save_json(root/'training_summary.json',dict(completed_epochs=completed,planned_epochs=epochs,selected_epoch=best_epoch,
            status='complete' if completed==epochs else 'incomplete',selection='SSL monitor loss' if ssl else 'development AP'))
    return root/'best.pt'


def feature_cache(args,config,arm,checkpoint,rows,budget):
    root=args.output/'features'/arm;root.mkdir(parents=True,exist_ok=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=build_encoder();model.load_state_dict(state['model'],strict=True);model.requires_grad_(False).to(args.device).eval()
    encoder_sha=shared.sha256(checkpoint)
    for number,row in enumerate(rows):
        budget.check();path=root/(row['id'].replace(':','_')+'.pt')
        signature=dict(encoder_sha256=encoder_sha,source=row['sha256'],frames=config['frames'],size=config['size'])
        if path.is_file():
            existing=torch.load(path,map_location='cpu',weights_only=True)
            if existing['signature']!=signature or existing['features'].shape!=(config['frames'],512):raise ValueError('Wrong cached image features')
            continue
        capture=cv2.VideoCapture(str(args.data/row['path']))
        fps,count=capture.get(cv2.CAP_PROP_FPS),int(capture.get(cv2.CAP_PROP_FRAME_COUNT));capture.release()
        if fps<=0 or count<1:raise ValueError('Cannot read KFE video')
        indices=np.clip(np.rint(np.linspace(0.,row['duration'],config['frames'],endpoint=False)*fps).astype(int),0,count-1)
        unique=sorted(set(indices.tolist()));images=poses.read_frames(args.data/row['path'],unique,config['size']);features=[]
        with torch.inference_mode():
            for start in range(0,len(images),64):
                x=torch.from_numpy(images[start:start+64]).permute(0,3,1,2).float()/255
                with torch.autocast(device_type=args.device,enabled=args.device=='cuda'):
                    features.append(model(((x-MEAN)/STD).to(args.device)).float().cpu())
        positions={index:i for i,index in enumerate(unique)};values=torch.cat(features)[[positions[i] for i in indices]]
        if not torch.isfinite(values).all():raise ValueError('Nonfinite image features')
        save_pt(path,dict(signature=signature,features=values.half(),indices=indices.tolist()))
        if number%20==0 or number+1==len(rows):emit(args.output,dict(stage='features_'+arm,video=number+1,total=len(rows)))
    del model
    if args.device=='cuda':torch.cuda.empty_cache()
    return root,encoder_sha


def evaluate(args,config,data,reference):
    result={};predictions={};head_initial=[]
    for arm in ARMS:
        root=args.output/('head_'+arm);best=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
        model=TemporalHead();model.load_state_dict(best['model']);model.to(args.device).eval()
        initial=torch.load(root/'initial.pt',map_location='cpu',weights_only=True)
        digest=hashlib.sha256()
        for name,value in sorted(initial['model'].items()):digest.update(name.encode());digest.update(value.numpy().tobytes())
        head_initial.append(digest.hexdigest());parts={}
        for part in ('calibration','external_validation'):
            dataset=Features(args.output/'features'/arm,[r for r in data['samples'] if r['partition']==part])
            parts[part]=predict_head(model,dataset,args)
        threshold=shared.base.select_threshold(parts['calibration'])
        result[arm]=dict(selected_epoch=best['epoch'],threshold=threshold,
            **{part:shared.targeted_metrics(rows,threshold) for part,rows in parts.items()})
        predictions[arm]=parts
        for part,rows in parts.items():shared.save_json(root/(part+'_predictions.json'),rows)
        shared.save_json(root/'evaluation.json',result[arm])
    if head_initial[0]!=head_initial[1]:raise ValueError('Temporal-head initial weights differ')
    comparison=dict(protocol=poses.PROTOCOL,smoke=args.smoke,results=result,
        historical_rgb_candidates=reference['historical_rgb_candidates'],same_head_initialization=True,
        cvcspc_minus_imagenet={k:result['cvcspc']['external_validation'][k]-result['imagenet']['external_validation'][k]
            if result['cvcspc']['external_validation'][k] is not None and result['imagenet']['external_validation'][k] is not None else None
            for k in ('precision','recall','f1','average_precision')},
        threshold_selected_on='calibration_only',comparison_is_blind=False,formal_test_evaluated=False,
        paper_equivalent_result=False,source_identity_and_view_independence_certified=False)
    shared.save_json(args.output/'comparison.json',comparison);return comparison


def preflight(args,config,reference):
    if not args.smoke and (args.device!='cuda' or not torch.cuda.is_available()):raise ValueError('Formal run needs CUDA')
    torch.manual_seed(42);model=build_encoder(None if args.smoke else initial_path(reference)).to(args.device).train()
    optimizer=torch.optim.Adam(model.parameters(),lr=config['ssl_lr']);scaler=scaler_for(args.device)
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    steps=0;start=time.monotonic()
    for _ in range(16):
        x=torch.randn(config['ssl_batch']*3,3,config['size'],config['size'],device=args.device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=args.device,enabled=args.device=='cuda'):
            z=model(x).reshape(config['ssl_batch'],3,512);loss=distance_ratio_loss(*z.unbind(1))[0]
        scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
        steps=optimizer_steps(optimizer)
        if steps>=2:break
    if steps<2:raise ValueError('Memory check did not complete two real optimizer updates')
    result=dict(optimizer_steps=steps,probe_seconds=time.monotonic()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None,
        random_tensor_memory_probe_only=True,model_discarded=True)
    del model,optimizer,scaler
    if args.device=='cuda':torch.cuda.empty_cache()
    return result


def export_results(output):
    if not (output/'comparison.json').is_file():raise ValueError('Wait for the complete paired experiment')
    targets=[]
    for kind in ('reports','weights'):
        target=output.parent/(output.name+'_'+kind+'.zip')
        if not target.exists():
            temporary=target.with_suffix('.partial.zip')
            with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED if kind=='reports' else zipfile.ZIP_STORED) as z:
                if kind=='reports':
                    for path in output.rglob('*'):
                        if path.is_file() and path.suffix in ('.json','.csv','.log') and not any(p in path.parts for p in ('ssl_frames','features')):
                            z.write(path,output.name+'/'+path.relative_to(output).as_posix())
                else:
                    for name in ('ssl/initial.pt','ssl/best.pt','head_imagenet/best.pt','head_cvcspc/best.pt'):
                        z.write(output/name,output.name+'/'+name)
            with zipfile.ZipFile(temporary) as z:
                if z.testzip() is not None:raise ValueError('Export CRC failure')
            temporary.replace(target)
        targets.append(dict(path=str(target),bytes=target.stat().st_size,sha256=shared.sha256(target)))
    return targets


def run(args,reference,ssl,data,config):
    args.output.mkdir(parents=True,exist_ok=True)
    with shared.pair_lock(args.output):
        signature=args.output/'config.json'
        if signature.is_file() and json.loads(signature.read_text(encoding='utf-8'))!=config:raise ValueError('Existing run has other settings')
        shared.save_json(signature,config);shared.save_json(args.output/'experiment.json',reference)
        if (args.output/'comparison.json').is_file():return json.loads((args.output/'comparison.json').read_text(encoding='utf-8'))
        plan=args.output/'plan.json'
        if not plan.is_file() or json.loads(plan.read_text(encoding='utf-8'))['config']!=config:raise ValueError('Run matching preflight before training')
        (args.output/'pause_requested').unlink(missing_ok=True);budget=Budget(args.output,args.max_hours)
        try:
            cache_ssl(args,ssl['samples'],config,budget)
            sets=[Triplets(args.output/'ssl_frames',[r for r in ssl['samples'] if r['partition']==p],p=='ssl_train') for p in ('ssl_train','ssl_validation')]
            torch.manual_seed(42);encoder=build_encoder(None if args.smoke else initial_path(reference))
            best=train_stage(args,config,'ssl',encoder,*sets,budget,None if args.smoke else reference['initialization']['sha256'])
            del encoder
            for arm,checkpoint in zip(ARMS,(args.output/'ssl/initial.pt',best)):
                root,encoder_sha=feature_cache(args,config,arm,checkpoint,data['samples'],budget)
                sets=[Features(root,[r for r in data['samples'] if r['partition']==p]) for p in ('fit','development')]
                torch.manual_seed(42+817);head=TemporalHead()
                train_stage(args,config,'head_'+arm,head,*sets,budget,encoder_sha);del head
            result=evaluate(args,config,data,reference);budget.save('complete')
            (args.output/'failure.json').unlink(missing_ok=True)
            shared.save_json(args.output/'exports.json',export_results(args.output));return result
        except StopRun as error:
            return budget.save(str(error))
        except KeyboardInterrupt:
            return budget.save('interrupted; resume from last complete unit')
        except BaseException as error:
            budget.save('failed');shared.save_json(args.output/'failure.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()));raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('audit','preflight','run','status','pause','export'))
    parser.add_argument('--m0',type=Path);parser.add_argument('--data',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu',choices=('cpu','cuda'))
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--max-hours',type=float,default=8.)
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args(argv)
    if args.max_hours<=0 or args.workers<0:parser.error('Invalid budget or worker count')
    torch.set_num_threads(4);cv2.setNumThreads(1)
    if args.command=='status':
        result=shared.status(args.output);result.pop('arms');result.pop('pair_complete')
        result['complete']=(args.output/'comparison.json').is_file()
        for name in ('progress.json','run_state.json'):
            if (args.output/name).is_file():result[name]=json.loads((args.output/name).read_text(encoding='utf-8'))
    elif args.command=='pause':
        args.output.mkdir(parents=True,exist_ok=True);(args.output/'pause_requested').write_text('pause at next safe boundary')
        result=dict(pause_requested=True,note='Wait until runner_active is false before stopping the instance')
    elif args.command=='export':result=export_results(args.output)
    else:
        if args.m0 is None or args.data is None:parser.error('--m0 and --data required')
        reference=json.loads(args.reference.read_text(encoding='utf-8'));ssl,data=load_inputs(args,reference);config=settings(args,reference)
        if args.command=='audit':
            result=dict(ssl_videos=len(ssl['samples']),kfe_videos=len(data['samples']),kfe_fit=sum(r['partition']=='fit' for r in data['samples']),
                supervised_error_labels_used_in_ssl=False,formal_test_used=False,identity_and_view_independence_certified=False)
        elif args.command=='preflight':
            args.output.mkdir(parents=True,exist_ok=True)
            with shared.pair_lock(args.output):
                target=args.output/'plan.json'
                if target.is_file():
                    result=json.loads(target.read_text(encoding='utf-8'))
                    if result['config']!=config:raise ValueError('Preflight recipe changed')
                else:
                    result=dict(config=config,memory_probe=preflight(args,config,reference));shared.save_json(target,result)
        else:result=run(args,reference,ssl,data,config)
    print(json.dumps(result,ensure_ascii=False),flush=True);return result


if __name__=='__main__':main()
