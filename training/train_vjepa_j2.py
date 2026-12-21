"""J2: official V-JEPA EMA, deterministic full-video inputs, last-two-block finetuning."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json

from pathlib import Path
import time
import traceback
import copy
import zipfile

import torch

try:
    from . import vjepa_probe as probe
    from . import train_vjepa_j0 as baseline
    from . import train_vjepa_md as adaptation
    from .train_cvcspc import Budget,StopRun,optimizer_steps
except ImportError:
    import vjepa_probe as probe
    import train_vjepa_j0 as baseline
    import train_vjepa_md as adaptation
    from train_cvcspc import Budget,StopRun,optimizer_steps

shared=probe.shared
PROTOCOL='fitness_aqa_vjepa_j2_v1'
Model=baseline.Model
state_hash=baseline.state_hash
Videos=baseline.Videos
loader=baseline.loader
amp_settings=baseline.amp_settings
optimizer_for=baseline.optimizer_for
update=baseline.update
predict=baseline.predict
restore_delta=baseline.restore_delta
export_results=baseline.export_results


def build(args,reference):
    model=baseline.build(args,reference)
    adaptation.load_selected(model.encoder,args.md_run,reference,args.smoke)
    return model


def configuration(args,reference,model):
    md=probe.read_json(args.md_run/'md_summary.json')
    config=dict(reference['common_recipe'],protocol=PROTOCOL,arm='J2',smoke=args.smoke,
        epochs=2 if args.smoke else reference['common_recipe']['epochs'],
        downstream_augmentation='none',md_adaptation=True,md_checkpoint_sha256=md['checkpoint_sha256'],
        md_selected_epoch=md['selected_epoch'],md_dataset_sha256=reference['md_dataset_sha256'],
        initial_head_sha256=state_hash(model.head.state_dict()),encoder_sha256=reference['encoder_sha256'],
        reference_sha256=shared.sha256(args.reference),torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else 'cpu',device=args.device,
        amp_dtype='bfloat16' if args.device=='cuda' and torch.cuda.is_bf16_supported() else 'float16' if args.device=='cuda' else 'float32')
    if not args.smoke:
        old=reference['j0_baseline']['config']
        for key in (*reference['common_recipe'],'initial_head_sha256','torch','amp_dtype'):
            if key!='epochs' and config[key]!=old[key]:raise ValueError('J0 comparison setting differs: '+key)
        if config['epochs']!=10:raise ValueError('J2 comparison requires 10 epochs')
    return config


def load_inputs(args):
    reference=probe.read_json(args.reference)
    if reference['protocol']!=PROTOCOL:raise ValueError('Wrong J2 reference')
    for name,expected in reference['code_sha256'].items():
        if shared.sha256(Path(__file__).with_name(name))!=expected:raise ValueError('J2 code changed: '+name)
    for name,expected in reference['baseline_files'].items():
        if shared.sha256(args.reference.parent/name)!=expected:raise ValueError('J0 baseline file changed: '+name)
    original=probe.verify_assets(args.assets)
    if original!=reference['probe_reference']:raise ValueError('Wrong frozen V-JEPA assets')
    data=shared.load_data(args.data,reference)
    for part in ('calibration','external_validation'):
        old=probe.read_json(args.reference.parent/'j0_reference'/(part+'_predictions.json'))
        expected={r['id']:(r['group'],r['label']) for r in data['samples'] if r['partition']==part}
        if len(old)!=len(expected) or {r['id']:(r['group'],r['label']) for r in old}!=expected:
            raise ValueError('J0 comparison sample IDs or labels differ')
    if args.smoke:
        data=dict(data,samples=[r for p in shared.base.PARTITIONS for y in (0,1)
            for r in [r for r in data['samples'] if r['partition']==p and r['label']==y][:4 if p=='fit' else 2]])
    return reference,data


def delta_checkpoint(model,config,epoch):
    return dict(protocol=PROTOCOL,config=config,epoch=epoch,
        encoder_trainable={n:p.detach().cpu().clone() for n,p in model.encoder.named_parameters() if p.requires_grad},
        head={n:p.detach().cpu().clone() for n,p in model.head.state_dict().items()})


def preflight(args,reference,data):
    args.output.mkdir(parents=True,exist_ok=True)
    with shared.pair_lock(args.output):
        model=build(args,reference);config=configuration(args,reference,model)
        target=args.output/'plan.json'
        if target.is_file():
            plan=probe.read_json(target)
            if plan['config']!=config:raise ValueError('Preflight settings changed')
            return plan
        frozen=probe.frozen_hash(model.encoder);model.to(args.device).train()
        params=next(p for p in model.encoder.blocks[-1].parameters() if p.requires_grad)
        before=params.detach().cpu().clone();head_before=state_hash(model.head.state_dict())
        dtype,scaler=amp_settings(config);optimizer=optimizer_for(model)
        rows=[r for r in data['samples'] if r['partition']=='fit'];examples=Videos(args.data,rows,config);examples.epoch=1
        ix=[next(i for i,r in enumerate(rows) if r['label']==y) for y in (0,1)]
        x=torch.stack([examples[i][0] for i in ix*2]);y=torch.tensor([0.,1.,0.,1.])
        if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
        attempts=0
        while optimizer_steps(optimizer)<2 and attempts<12:
            update(model,x,y,optimizer,scaler,dtype,args.device);attempts+=1
        if optimizer_steps(optimizer)<2 or float((params.detach().cpu()-before).abs().max())<=0:raise ValueError('No real batch4 classification updates')
        if state_hash(model.head.state_dict())==head_before:raise ValueError('Classification head did not change')
        if probe.frozen_hash(model.encoder)!=frozen:raise ValueError('Frozen parameters changed')
        classification=dict(steps=optimizer_steps(optimizer),batch_size=4,distinct_examples=2,head_updated=True,frozen_unchanged=True,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None)
        del model,optimizer,scaler,x,y,params;torch.cuda.empty_cache() if args.device=='cuda' else None
        # MD is only a matching batch4 resource check here, not J2 adaptation.
        encoder=probe.build_encoder(args.assets,reference['probe_reference']);probe.configure_scope(encoder,'last2')
        frozen=probe.frozen_hash(encoder);encoder.to(args.device).train()
        _,triplet=probe.read_inputs(args.assets,reference['probe_reference'],32)
        triplet=[t[None].expand(4,-1,-1,-1,-1).contiguous() for t in triplet]
        params=next(p for p in encoder.blocks[-1].parameters() if p.requires_grad);before=params.detach().cpu().clone()
        optimizer=torch.optim.AdamW([p for p in encoder.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
        dtype,scaler=amp_settings(config)
        if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=args.device,dtype=dtype,enabled=args.device=='cuda'):
                values=[probe.pooled_features(encoder,t.to(args.device))[0] for t in triplet]
                loss=probe.md.distance_ratio_loss(*values)[0]
            if not torch.isfinite(loss):raise ValueError('Nonfinite MD check loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            finite=all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in encoder.parameters() if p.requires_grad)
            if not finite and not scaler.is_enabled():raise ValueError('Nonfinite MD check gradients')
            scaler.step(optimizer);scaler.update()
            if optimizer_steps(optimizer)>=2:break
        if optimizer_steps(optimizer)<2 or float((params.detach().cpu()-before).abs().max())<=0:raise ValueError('No real batch4 MD updates')
        if probe.frozen_hash(encoder)!=frozen:raise ValueError('Frozen MD parameters changed')
        md_result=dict(steps=optimizer_steps(optimizer),batch_size=4,distinct_cycles=1,frozen_unchanged=True,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None)
        plan=dict(config=config,classification_batch4=classification,md_batch4=md_result,
            probe_models_discarded=True,no_automatic_batch_change=True)
        shared.save_json(target,plan);return plan


def train(args,reference,data):
    args.output.mkdir(parents=True,exist_ok=True)
    with shared.pair_lock(args.output):
        model=build(args,reference);config=configuration(args,reference,model)
        plan=probe.read_json(args.output/'plan.json')
        if plan['config']!=config:raise ValueError('Run matching batch4 preflight first')
        if (args.output/'evaluation.json').is_file():
            result=probe.read_json(args.output/'evaluation.json')
            if result['best_delta_sha256']!=shared.sha256(args.output/'best.pt'):raise ValueError('Completed model changed')
            shared.save_json(args.output/'exports.json',export_results(args.output))
            (args.output/'failure.json').unlink(missing_ok=True)
            return result
        (args.output/'pause_requested').unlink(missing_ok=True)
        if (args.output/'config.json').is_file() and probe.read_json(args.output/'config.json')!=config:raise ValueError('Existing run settings changed')
        shared.save_json(args.output/'config.json',config);shared.save_json(args.output/'experiment.json',reference)
        budget=Budget(args.output,args.max_hours);frozen=probe.frozen_hash(model.encoder);model.to(args.device)
        optimizer=optimizer_for(model);dtype,scaler=amp_settings(config)
        sets={p:Videos(args.data,[r for r in data['samples'] if r['partition']==p],config) for p in shared.base.PARTITIONS}
        history=[];completed=0;best=-1.;best_epoch=0;last=args.output/'last_state.pt'
        def save_last():
            state=delta_checkpoint(model,config,completed)
            state.update(optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),history=history,best=best,best_epoch=best_epoch,
                rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if args.device=='cuda' else [])
            probe.md.save_pt(last,state)
        if last.is_file():
            state=torch.load(last,map_location='cpu',weights_only=True);restore_delta(model,state,config)
            optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
            completed=state['epoch'];history=state['history'];best=state['best'];best_epoch=state['best_epoch'];torch.set_rng_state(state['rng'])
            if args.device=='cuda':torch.cuda.set_rng_state_all(state['cuda_rng'])
        else:save_last()
        try:
            for epoch in range(completed+1,config['epochs']+1):
                budget.check();model.train();sets['fit'].epoch=epoch;loss_sum=seen=0;before_steps=optimizer_steps(optimizer)
                start=time.monotonic();batches=loader(sets['fit'],args,True)
                for step,(x,y) in enumerate(batches,1):
                    if (args.output/'pause_requested').exists():raise StopRun('pause_requested')
                    loss,_=update(model,x,y,optimizer,scaler,dtype,args.device);loss_sum+=loss*len(y);seen+=len(y)
                    if step==1 or step%20==0:
                        progress=dict(stage='J2_training',epoch=epoch,planned_epochs=config['epochs'],batch=step,batches=len(batches),loss=loss_sum/seen)
                        shared.save_json(args.output/'progress.json',progress);print(json.dumps(progress),flush=True);budget.check()
                actual=optimizer_steps(optimizer)-before_steps
                if actual!=len(batches):raise ValueError('Incomplete real optimizer updates this epoch')
                metrics=shared.targeted_metrics(predict(model,sets['development'],args,config),.5)
                completed=epoch;entry=dict(epoch=epoch,loss=loss_sum/seen,optimizer_steps=actual,development=metrics,epoch_seconds=time.monotonic()-start)
                history.append(entry)
                if metrics['average_precision']>best:
                    best=metrics['average_precision'];best_epoch=epoch;probe.md.save_pt(args.output/'best.pt',delta_checkpoint(model,config,epoch))
                save_last();shared.save_json(args.output/'history.json',history);print(json.dumps(entry),flush=True)
            budget.check()
            if probe.frozen_hash(model.encoder)!=frozen:raise ValueError('Frozen backbone changed')
            state=torch.load(args.output/'best.pt',map_location='cpu',weights_only=True);restore_delta(model,state,config)
            result=evaluate(args,reference,config,model,sets,state['epoch'])
            budget.save('complete');(args.output/'failure.json').unlink(missing_ok=True)
            shared.save_json(args.output/'training_summary.json',dict(completed_epochs=completed,planned_epochs=config['epochs'],
                selected_epoch=best_epoch,status='complete',best_development_AP=best))
            shared.save_json(args.output/'exports.json',export_results(args.output));return result
        except StopRun as error:return budget.save(str(error))
        except KeyboardInterrupt:return budget.save('interrupted; resume from last complete epoch')
        except BaseException as error:
            budget.save('failed');shared.save_json(args.output/'failure.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()));raise
        finally:
            shared.save_json(args.output/'training_summary.json',dict(completed_epochs=completed,planned_epochs=config['epochs'],selected_epoch=best_epoch,
                status='complete' if (args.output/'evaluation.json').is_file() else 'incomplete',best_development_AP=best))


def evaluate(args,reference,config,model,sets,epoch):
    from sklearn.metrics import precision_recall_curve
    rows={p:predict(model,sets[p],args,config) for p in ('calibration','external_validation')}
    threshold=shared.base.select_threshold(rows['calibration'])
    result=dict(protocol=PROTOCOL,arm='J2',smoke=args.smoke,selected_epoch=epoch,threshold=threshold,
        threshold_selected_on='calibration_only',comparison_is_blind=False,formal_test_evaluated=False,
        **{p:shared.targeted_metrics(v,threshold) for p,v in rows.items()},
        external_validation_at_0_5=shared.targeted_metrics(rows['external_validation'],.5),
        encoder_sha256=reference['encoder_sha256'],best_delta_sha256=shared.sha256(args.output/'best.pt'),
        checkpoint_format='official encoder.pt + strictly validated trainable encoder delta + head; not standalone full encoder',
        historical_rgb_candidates=reference['historical_rgb_candidates'],comparison_epochs=10)
    result['j0_comparison']=comparison(reference,rows,result,args)
    for part,predictions in rows.items():
        shared.save_json(args.output/(part+'_predictions.json'),predictions)
        with (args.output/(part+'_predictions.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['id','group','label','score']);writer.writeheader();writer.writerows(predictions)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for axis,(part,predictions) in zip(axes,rows.items()):
        p,r,t=precision_recall_curve([v['label'] for v in predictions],[v['score'] for v in predictions])
        with (args.output/(part+'_pr.csv')).open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['precision','recall']);writer.writerows(zip(p,r))
        axis.plot(r,p,label=f"AP={result[part]['average_precision']:.3f}")
        if not args.smoke:
            old=probe.read_json(args.reference.parent/'j0_reference'/(part+'_predictions.json'))
            op,orr,_=precision_recall_curve([v['label'] for v in old],[v['score'] for v in old])
            axis.plot(orr,op,label=f"J0@10 AP={reference['j0_baseline']['evaluation'][part]['average_precision']:.3f}")
        axis.axhline(.85,color='gray',linestyle='--');axis.axvline(.7,color='gray',linestyle=':')
        axis.set(xlabel='Recall',ylabel='Precision',title=part,xlim=(0,1),ylim=(0,1));axis.legend()
    fig.tight_layout();fig.savefig(args.output/'pr_curves.png',dpi=140);plt.close(fig)
    page='<!doctype html><meta charset="utf-8"><title>J2结果</title><h1>V-JEPA J2开发对照结果</h1><p>开发集AP选轮次；仅校准集选阈值。valid已用于开发比较，不是独立验收。小规模检查不代表效果。</p><img src="pr_curves.png" style="max-width:100%"><pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre>'
    (args.output/'report.html').write_text(page,encoding='utf-8');shared.save_json(args.output/'evaluation.json',result)
    return result


def comparison(reference,rows,result,args):
    if args.smoke:return dict(eligible=False,reason='Smoke subset is not a J0 accuracy comparison')
    old=reference['j0_baseline'];details={}
    for part,predictions in rows.items():
        baseline_rows=probe.read_json(args.reference.parent/'j0_reference'/(part+'_predictions.json'))
        identity=lambda values:{r['id']:(r['group'],r['label']) for r in values}
        if len(predictions)!=len(baseline_rows) or identity(predictions)!=identity(baseline_rows):
            raise ValueError('J0/J2 comparison sample IDs or labels differ')
        previous=shared.targeted_metrics(baseline_rows,old['evaluation']['threshold'])
        if previous!=old['evaluation'][part]:raise ValueError('J0 saved metrics differ from predictions')
        details[part]=dict(J0=previous,J2=result[part],J2_minus_J0={k:result[part][k]-previous[k]
            if result[part][k] is not None else None for k in ('average_precision','precision','recall','f1')})
    lookup={r['id']:r for r in baseline_rows};transitions=[]
    for row in rows['external_validation']:
        before=lookup[row['id']];cut=result['threshold']
        transitions.append(dict(row,j0_score=before['score'],j0_positive=before['score']>=old['evaluation']['threshold'],
            j1_positive=row['score']>=cut if cut is not None else None))
    shared.save_json(args.output/'paired_predictions.json',transitions)
    shared.save_json(args.output/'j0_reference.json',old)
    return dict(eligible=True,comparison_epochs=10,historical_control_reused=True,
        original_J0_observed_epochs=old['observed_training_epochs'],J0_selected_epoch=old['selected_epoch'],
        only_training_factor_changed='MD adaptation initialization; no downstream augmentation',
        threshold_selected_on='calibration_only',comparison_is_blind=False,results=details)


def stage_args(args,name):
    child=copy.copy(args);child.output=args.output/name;child.md_run=args.output/'md'
    child.max_hours=args.max_md_hours if name=='md' else args.max_kfe_hours
    if name=='md':child.workers=0
    return child


def export_pipeline(output):
    md=probe.read_json(output/'md/md_summary.json')
    if md['status']!='complete' or not (output/'kfe/evaluation.json').is_file():raise ValueError('J2 is incomplete')
    evaluation=probe.read_json(output/'kfe/evaluation.json')
    if shared.sha256(output/'md/best_md.pt')!=md['checkpoint_sha256'] or shared.sha256(output/'kfe/best.pt')!=evaluation['best_delta_sha256']:
        raise ValueError('J2 selected weights changed')
    files=[]
    for kind in ('reports','weights'):
        target=output.parent/(output.name+'_'+kind+'.zip')
        if not target.exists():
            temporary=target.with_suffix('.partial.zip')
            paths=[output/p for p in ('md/best_md.pt','md/md_summary.json','md/config.json','kfe/best.pt','kfe/config.json','kfe/evaluation.json','experiment.json')] if kind=='weights' else [p for p in output.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.png','.html','.log')]
            with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED if kind=='weights' else zipfile.ZIP_DEFLATED) as z:
                for p in paths:z.write(p,output.name+'/'+p.relative_to(output).as_posix())
            with zipfile.ZipFile(temporary) as z:
                if z.testzip() is not None:raise ValueError('J2 export CRC failure')
            temporary.replace(target)
        files.append(dict(path=str(target),bytes=target.stat().st_size,sha256=shared.sha256(target)))
    return files


def run_pipeline(args,reference,data,md_data):
    args.output.mkdir(parents=True,exist_ok=True)
    with shared.pair_lock(args.output):
        (args.output/'pause_requested').unlink(missing_ok=True)
        shared.save_json(args.output/'experiment.json',reference)
        md_args=stage_args(args,'md');kfe_args=stage_args(args,'kfe')
        summary=adaptation.train(md_args,reference,md_data)
        if summary['status']!='complete':return dict(stage='MD',complete=False,md=summary)
        if (args.output/'pause_requested').exists():return dict(stage='between_MD_and_KFE',complete=False,paused=True)
        preflight(kfe_args,reference,data)
        if (args.output/'pause_requested').exists():return dict(stage='before_KFE',complete=False,paused=True)
        result=train(kfe_args,reference,data)
        if not (kfe_args.output/'evaluation.json').exists():return dict(stage='KFE',complete=False,training=result)
        exports=export_pipeline(args.output);shared.save_json(args.output/'exports.json',exports)
        (args.output/'failure.json').unlink(missing_ok=True)
        return dict(stage='complete',complete=True,md=summary,kfe=result,exports=exports)


def status(output):
    result=shared.status(output);result.pop('arms');result.pop('pair_complete')
    for name in ('md/md_summary.json','md/progress.json','md/run_state.json','kfe/training_summary.json','kfe/progress.json','kfe/run_state.json','failure.json'):
        if (output/name).is_file():result[name]=probe.read_json(output/name)
    result['complete']=(output/'kfe/evaluation.json').is_file() and all((output.parent/(output.name+'_'+k+'.zip')).is_file() for k in ('reports','weights'))
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description='J2: one V-JEPA MD adaptation followed by KFE; no RGB control retraining')
    parser.add_argument('command',choices=('audit','preflight','run','train','status','pause','export'))
    parser.add_argument('--assets',type=Path);parser.add_argument('--data',type=Path);parser.add_argument('--md-data',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--max-md-hours',type=float,default=12.);parser.add_argument('--max-kfe-hours',type=float,default=6.)
    args=parser.parse_args(argv);torch.set_num_threads(4)
    if min(args.max_md_hours,args.max_kfe_hours)<=0 or args.workers<0:parser.error('Invalid budget/workers')
    if args.command=='status':result=status(args.output)
    elif args.command=='pause':
        for output in (args.output,args.output/'md',args.output/'kfe'):
            output.mkdir(parents=True,exist_ok=True);(output/'pause_requested').write_text('pause')
        result=dict(pause_requested=True,wait_for_runner_exit_before_stopping_instance=True)
    elif args.command=='export':result=export_pipeline(args.output)
    else:
        if args.assets is None or args.data is None or args.md_data is None:parser.error('--assets, --data, --md-data required')
        if args.command!='audit' and not args.smoke and args.device!='cuda':raise ValueError('Formal J2 requires CUDA')
        reference,data=load_inputs(args);md_data=adaptation.load_data(args.md_data,reference)
        if args.command=='audit':result=dict(original_kfe_videos=len(data['samples']),md_videos=len(md_data['samples']),
            md_partitions={p:sum(r['partition']==p for r in md_data['samples']) for p in ('ssl_train','ssl_validation')},
            KFE_downstream_augmentation=False,MD_internal_augmentation=probe.md.AUGMENTATION,formal_test_used=False)
        elif args.command=='preflight':
            resource_args=copy.copy(args);resource_args.output=args.output/'resources'
            result=baseline.preflight(resource_args,reference,data)
        else:
            try:result=run_pipeline(args,reference,data,md_data)
            except BaseException as error:
                args.output.mkdir(parents=True,exist_ok=True)
                shared.save_json(args.output/'failure.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()));raise
    print(json.dumps(result,ensure_ascii=False),flush=True);return result


if __name__=='__main__':main()


