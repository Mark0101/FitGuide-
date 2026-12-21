"""Real-weight V-JEPA 2.1 Base resource checks, never J0--J3 model training."""
from __future__ import annotations

import argparse
import gc
import hashlib
import html
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import zipfile

DEPS=Path(__file__).with_name('deps')
if DEPS.is_dir():sys.path.insert(0,str(DEPS))

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint

try:
    from . import train_md as md,train_md_m2 as shared,cvcspc_data as media
except ImportError:
    import train_md as md
    import train_md_m2 as shared
    import cvcspc_data as media

PROTOCOL='vjepa21_base_real_update_probe_v1'
CASES=[dict(name='f16_last2',frames=16,scope='last2'),dict(name='f32_last2',frames=32,scope='last2'),
       dict(name='f16_video_all',frames=16,scope='video_all')]
MEAN=torch.tensor([.485,.456,.406])[:,None,None,None]
STD=torch.tensor([.229,.224,.225])[:,None,None,None]


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_assets(assets):
    reference=read_json(assets/'reference.json')
    if reference['protocol']!=PROTOCOL:raise ValueError('Wrong V-JEPA probe bundle')
    if [r['label'] for r in reference['classification']]!=[0,1]:raise ValueError('Expected one negative and one positive fit video')
    if any(r['partition']!='fit' for r in reference['classification']) or reference['md']['partition']!='ssl_train':
        raise ValueError('Probe videos must come from training partitions')
    for name,expected in reference['files'].items():
        if shared.sha256(assets/name)!=expected:raise ValueError('Asset changed: '+name)
    for name,expected in reference['code_sha256'].items():
        if shared.sha256(Path(__file__).with_name(name))!=expected:raise ValueError('Probe implementation changed: '+name)
    return reference


def build_encoder(assets,reference):
    if (assets/'deps').is_dir():sys.path.insert(0,str((assets/'deps').resolve()))
    sys.path.insert(0,str((assets/'official').resolve()))
    from app.vjepa_2_1.models.vision_transformer import vit_base
    encoder=vit_base(img_size=(384,384),patch_size=16,num_frames=64,tubelet_size=2,
        use_sdpa=True,use_silu=False,wide_silu=True,uniform_power=False,use_rope=True,
        img_temporal_dim_size=1,interpolate_rope=True,use_activation_checkpointing=True)
    state=torch.load(assets/'encoder.pt',map_location='cpu',weights_only=True)
    if state['original_checkpoint_sha256']!=reference['original_checkpoint']['sha256']:raise ValueError('Wrong official checkpoint provenance')
    encoder.load_state_dict(state['encoder'],strict=True)
    if encoder.embed_dim!=768 or len(encoder.blocks)!=12:raise ValueError('Expected V-JEPA2.1 ViT-B/16')
    return encoder


def configure_scope(encoder,scope):
    encoder.requires_grad_(False)
    if scope not in ('last2','video_all'):raise ValueError('Unknown unfreezing scope')
    for block in (encoder.blocks[-2:] if scope=='last2' else encoder.blocks):block.requires_grad_(True)
    encoder.norms_block[-1].requires_grad_(True)
    if scope=='video_all':
        encoder.patch_embed.requires_grad_(True);encoder.video_mod_embed.requires_grad_(True)
    # The unused image branch and intermediate output norms remain frozen in both cases.
    return [p for p in encoder.parameters() if p.requires_grad]


def frozen_hash(encoder):
    h=hashlib.sha256()
    for name,p in encoder.named_parameters():
        if not p.requires_grad:h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def pooled_features(encoder,x):
    tokens=encoder(x)
    expected=(x.shape[2]//2)*(x.shape[3]//16)*(x.shape[4]//16)
    if not isinstance(tokens,torch.Tensor) or tuple(tokens.shape)!=(len(x),expected,768):
        raise ValueError('Unexpected official encoder token output')
    if not torch.isfinite(tokens).all():raise ValueError('Nonfinite V-JEPA features')
    return tokens.mean(dim=1),list(tokens.shape)


def read_inputs(assets,reference,frames):
    clips=[]
    for row in reference['classification']:
        x=shared.base.read_clip(assets/row['file'],0.,row['duration'],frames,384)
        raw=(x*shared.base.STD+shared.base.MEAN).clamp(0,1)
        clips.append((raw-MEAN)/STD)
    row=reference['md']
    indices=[np.rint(np.linspace(a,b,frames)).astype(int).tolist() for a,b in ((0,row['turn_frame']),(row['turn_frame'],row['frames']-1))]
    first,second=[torch.from_numpy(media.read_frames(assets/row['file'],ix,384)).permute(0,3,1,2).float()/255 for ix in indices]
    rng=random.Random(42)
    raw=[first,first,second.flip(0)]
    triplet=[]
    for x in raw:
        x,_=md.augment_clip(x,rng)
        triplet.append((x.permute(1,0,2,3)-MEAN)/STD)
    return clips,triplet


def perform_updates(encoder,head,clips,triplet,task,dtype,device='cuda'):
    encoder.train();head.train()
    params=[p for p in encoder.parameters() if p.requires_grad]+(list(head.parameters()) if task=='classification' else [])
    optimizer=torch.optim.Adam(params,lr=1e-4)
    scaler=(torch.amp.GradScaler('cuda',enabled=dtype==torch.float16,init_scale=1024.) if hasattr(torch.amp,'GradScaler')
            else torch.cuda.amp.GradScaler(enabled=dtype==torch.float16,init_scale=1024.))
    backbone_parameter=next(p for p in encoder.blocks[-1].parameters() if p.requires_grad)
    before=backbone_parameter.detach().cpu().clone();head_before=head[-1].weight.detach().cpu().clone()
    steps=[];attempts=0;token_shape=None
    while len(steps)<2 and attempts<12:
        attempts+=1;optimizer.zero_grad(set_to_none=True)
        if device=='cuda':torch.cuda.synchronize()
        started=time.perf_counter()
        with torch.autocast(device_type=device,dtype=dtype,enabled=device=='cuda'):
            if task=='classification':
                index=len(steps)%2
                value,token_shape=pooled_features(encoder,clips[index][None].to(device))
                loss=F.binary_cross_entropy_with_logits(head(value).flatten(),torch.tensor([float(index)],device=device))
            else:
                values=[]
                for x in triplet:
                    value,token_shape=pooled_features(encoder,x[None].to(device));values.append(value)
                loss=md.distance_ratio_loss(*values)[0]
        if not torch.isfinite(loss):raise ValueError('Nonfinite probe loss')
        old_steps=min(int(s['step']) for s in optimizer.state.values()) if optimizer.state else 0
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        finite=all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)
        if not finite and not scaler.is_enabled():raise ValueError('Nonfinite gradients')
        scaler.step(optimizer);scaler.update()
        new_steps=min(int(s['step']) for s in optimizer.state.values()) if optimizer.state else 0
        if device=='cuda':torch.cuda.synchronize()
        if new_steps>old_steps:
            steps.append(dict(step=len(steps)+1,loss=float(loss.detach()),seconds=time.perf_counter()-started,finite_gradients=finite))
            print(json.dumps(dict(task=task,**steps[-1])),flush=True)
    delta=float((backbone_parameter.detach().cpu()-before).abs().max())
    head_delta=float((head[-1].weight.detach().cpu()-head_before).abs().max())
    if len(steps)!=2 or delta<=0 or (task=='classification' and head_delta<=0):
        raise ValueError('Real encoder/head parameter updates were not verified')
    return dict(successful_optimizer_steps=len(steps),attempts=attempts,steps=steps,
        backbone_max_abs_change=delta,classifier_max_abs_change=head_delta if task=='classification' else None,
        output_token_shape=token_shape)


def worker(args):
    reference=verify_assets(args.assets)
    if not torch.cuda.is_available():raise ValueError('Real-weight resource verification requires CUDA')
    torch.set_num_threads(4);torch.manual_seed(42)
    result=dict(protocol=PROTOCOL,case=args.case,task=args.task,frames=args.frames,size=384,batch_size=1,
        scope=args.scope,activation_checkpointing=True,feature_pooling='mean of all final-layer tokens',
        gpu=torch.cuda.get_device_name(0),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        torch=str(torch.__version__),source_commit=reference['source_commit'],encoder_sha256=reference['files']['encoder.pt'],
        accuracy_evaluated=False,weights_saved=False)
    try:
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        result['amp_dtype']=str(dtype)
        encoder=build_encoder(args.assets,reference);trainable=configure_scope(encoder,args.scope)
        result['encoder_parameters']=sum(p.numel() for p in encoder.parameters())
        result['trainable_encoder_parameters']=sum(p.numel() for p in trainable)
        frozen_before=frozen_hash(encoder)
        encoder.to('cuda');head=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,1)).cuda()
        clips,triplet=read_inputs(args.assets,reference,args.frames)
        result['free_bytes_before_updates']=torch.cuda.mem_get_info()[0]
        torch.cuda.reset_peak_memory_stats()
        result.update(perform_updates(encoder,head,clips,triplet,args.task,dtype))
        result['peak_allocated_bytes']=torch.cuda.max_memory_allocated();result['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
        result['frozen_parameters_unchanged']=frozen_before==frozen_hash(encoder)
        if not result['frozen_parameters_unchanged']:raise ValueError('Frozen encoder parameters changed')
        result['passed']=True
    except torch.cuda.OutOfMemoryError as error:
        result.update(passed=False,error_type='cuda_out_of_memory',error=str(error),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except BaseException as error:
        result.update(passed=False,error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
    shared.save_json(args.result,result);print(json.dumps(result),flush=True)
    return result


def report(output,reference,rows):
    feasible=[]
    for case in CASES:
        pair=[r for r in rows if r['case']==case['name']]
        if len(pair)==2 and all(r['passed'] for r in pair):feasible.append(case['name'])
    summary=dict(protocol=PROTOCOL,model='V-JEPA2.1 ViT-B/16 384',source_commit=reference['source_commit'],
        encoder_sha256=reference['files']['encoder.pt'],results=rows,common_feasible_cases=feasible,
        all_six_checks_finished=len(rows)==6,a10_observed=bool(rows) and all('A10' in r.get('gpu','') for r in rows),
        accuracy_evaluated=False,j0_j3_training_started=False,formal_recipe_selected=False)
    shared.save_json(output/'summary.json',summary)
    table=[]
    for r in rows:
        table.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (
            r['case'],r['task'],r['passed'],r.get('gpu',''),
            round(r.get('peak_allocated_bytes',0)/1024**3,2),
            [round(s['seconds'],2) for s in r.get('steps',[])],r.get('error','')) )+'</tr>')
    page='''<!doctype html><meta charset="utf-8"><title>V-JEPA真实更新验证</title><style>body{font:15px/1.7 system-ui;max-width:1150px;margin:25px auto}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px}</style><h1>V-JEPA 2.1-Base 真实更新验证</h1><p>这份报告只说明指定GPU和输入设置下能否进行真实更新，不说明健身错误识别效果，也不自动选定J0～J3正式配方。耗时包含预热影响，不能直接当作整轮训练速度。</p>'''
    page+='<p>同时通过分类与MD更新的配置：'+html.escape(', '.join(feasible) or '无')+'</p>'
    page+='<table><tr><th>配置</th><th>任务</th><th>通过</th><th>GPU</th><th>峰值已分配GiB</th><th>两步耗时秒</th><th>错误</th></tr>'+''.join(table)+'</table>'
    (output/'report.html').write_text(page,encoding='utf-8')
    target=output.parent/(output.name+'_reports.zip')
    temporary=target.with_suffix('.partial.zip')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in output.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.log','.html'):z.write(p,output.name+'/'+p.relative_to(output).as_posix())
    temporary.replace(target)
    return summary


def run_suite(args):
    reference=verify_assets(args.assets);args.output.mkdir(parents=True,exist_ok=True)
    signature=dict(reference_sha256=shared.sha256(args.assets/'reference.json'),cases=args.cases,
        runtime=dict(torch=str(torch.__version__),cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'))
    with shared.pair_lock(args.output):
        path=args.output/'signature.json'
        if path.exists() and read_json(path)!=signature:raise ValueError('Existing resource checks use another bundle/case list')
        shared.save_json(path,signature)
        for case in CASES:
            if case['name'] not in args.cases:continue
            for task in ('classification','md'):
                name=case['name']+'_'+task;target=args.output/(name+'.json')
                if target.exists():continue
                shared.save_json(args.output/'progress.json',dict(case=case['name'],task=task))
                command=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker','--assets',str(args.assets.resolve()),
                    '--output',str(args.output.resolve()),'--case',case['name'],'--frames',str(case['frames']),
                    '--scope',case['scope'],'--task',task,'--result',str(target.resolve())]
                print('Starting',name,flush=True)
                with (args.output/(name+'.log')).open('w',encoding='utf-8') as log:
                    try:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=900,check=False)
                    except subprocess.TimeoutExpired:
                        shared.save_json(target,dict(case=case['name'],task=task,passed=False,error_type='timeout',error='Resource check exceeded 15 minutes'))
                if not target.exists():
                    shared.save_json(target,dict(case=case['name'],task=task,passed=False,error_type='worker_failed',error='See task log'))
                print(json.dumps(read_json(target)),flush=True)
        rows=[read_json(p) for p in args.output.glob('f*_*.json')]
        return report(args.output,reference,rows)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','worker','status'))
    parser.add_argument('--assets',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',default=[c['name'] for c in CASES])
    parser.add_argument('--case');parser.add_argument('--frames',type=int,choices=(16,32))
    parser.add_argument('--scope',choices=('last2','video_all'));parser.add_argument('--task',choices=('classification','md'))
    parser.add_argument('--result',type=Path)
    args=parser.parse_args(argv)
    if args.command=='status':
        result=shared.status(args.output);result.pop('arms');result.pop('pair_complete')
        result['complete']=(args.output/'summary.json').is_file()
        if (args.output/'progress.json').is_file():result['progress']=read_json(args.output/'progress.json')
    elif args.command=='worker':result=worker(args)
    else:
        if not set(args.cases)<={c['name'] for c in CASES}:parser.error('Unknown resource-check case')
        result=run_suite(args)
    print(json.dumps(result,ensure_ascii=False),flush=True);return result


if __name__=='__main__':main()
