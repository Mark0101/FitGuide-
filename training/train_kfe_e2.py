"""PAI E2: matched full-frame versus fixed person-region KFE continuation."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from . import train_kfe_video as base
    from .train_kfe_video_v2 import read_v2_dataset, load_initial, sha256, duration_bin
except ImportError:
    import train_kfe_video as base
    from train_kfe_video_v2 import read_v2_dataset, load_initial, sha256, duration_bin

PROTOCOL = 'kfe_e2_full_vs_person'
ARMS = ('full_frame', 'person_region')
TARGET_PRECISION, TARGET_RECALL = .80, .70


def read_clip(path, start, end, frames, size, roi, flip=False, brightness=1.):
    if roi == [0., 0., 1., 1.]:
        return base.read_clip(path, start, end, frames, size, flip=flip, brightness=brightness)
    if len(roi)!=4 or not 0<=roi[0]<roi[2]<=1 or not 0<=roi[1]<roi[3]<=1:
        raise ValueError('Invalid person region')
    cap = cv2.VideoCapture(str(path)); images = []
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not np.isfinite([fps,count]).all() or fps<=0 or count<1:
            raise ValueError('Unreadable video: '+str(path))
        indices = np.clip(np.rint(np.linspace(start,end,frames,endpoint=False)*fps).astype(int),0,int(count)-1)
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)); ok,image = cap.read()
            if not ok: raise ValueError('Failed to decode selected frame')
            h,w = image.shape[:2]
            x0,y0 = int(np.floor(roi[0]*w)),int(np.floor(roi[1]*h))
            x1,y1 = int(np.ceil(roi[2]*w)),int(np.ceil(roi[3]*h))
            image = cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
            h,w = image.shape[:2]; scale = size/max(h,w)
            rh,rw = max(1,round(h*scale)),max(1,round(w*scale))
            canvas = np.full((size,size,3),114,dtype=np.uint8)
            top,left = (size-rh)//2,(size-rw)//2
            canvas[top:top+rh,left:left+rw] = cv2.resize(image,(rw,rh),interpolation=cv2.INTER_AREA)
            images.append(canvas[:,::-1].copy() if flip else canvas)
    finally:
        cap.release()
    x = torch.from_numpy(np.stack(images)).permute(3,0,1,2).float()/255
    return ((x*brightness).clamp(0,1)-base.MEAN)/base.STD


def load_data(root, reference_path, regions_path):
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    if reference.get('protocol')!=PROTOCOL or sha256(root/'dataset.json')!=reference['source_dataset_sha256']:
        raise ValueError('E2 source dataset/reference mismatch')
    for name,expected in reference['runtime_sources'].items():
        path = Path(__file__).with_name(name)
        if sha256(path)!=expected: raise ValueError('Pinned runtime source changed: '+name)
    if sha256(regions_path)!=reference['regions_sha256']: raise ValueError('Frozen regions changed')
    regions = json.loads(regions_path.read_text(encoding='utf-8'))
    if (not regions['complete'] or regions['source_dataset_sha256']!=reference['source_dataset_sha256']
            or regions['detector_sha256']!=reference['detector_sha256'] or regions['policy']!=reference['region_policy']):
        raise ValueError('Incomplete or mismatched regions')
    data = read_v2_dataset(root)
    rows = [r for r in data['samples'] if not r['augmentation']]
    if set(regions['records'])!={r['id'] for r in rows}: raise ValueError('Regions must cover every original sample exactly')
    for row in rows:
        record = regions['records'][row['id']]
        roi = record['roi']
        if record['video_sha256']!=row['sha256'] or record['partition']!=row['partition']:
            raise ValueError('Region is not bound to the original video and partition')
        if len(roi)!=4 or not np.isfinite(roi).all() or not 0<=roi[0]<roi[2]<=1 or not 0<=roi[1]<roi[3]<=1:
            raise ValueError('Invalid crop coordinates')
    if data['initial_checkpoint_sha256']!=reference['initial_checkpoint_sha256']:
        raise ValueError('Wrong shared initial checkpoint')
    return data,regions,reference


def summarize(rows, threshold):
    if not rows: return dict(videos=0, precision=None, recall=None, f1=None)
    result = base.metrics(rows,threshold)
    result['target_met'] = bool(result.get('precision') is not None and result['precision']>=TARGET_PRECISION and result['recall']>=TARGET_RECALL)
    matrix = result.get('confusion_matrix')
    result['false_positive_rate'] = matrix['fp']/max(1,matrix['fp']+matrix['tn']) if matrix else None
    result['by_duration'] = {}
    for band in ('under_3s','3_to_4s','4s_plus'):
        sub = [r for r in rows if duration_bin(r['duration'])==band]
        if sub:
            item = base.metrics(sub,threshold)
            matrix = item.get('confusion_matrix')
            item['false_positive_rate'] = matrix['fp']/max(1,matrix['fp']+matrix['tn']) if matrix else None
            result['by_duration'][band] = item
    return result


class TrainingClips(base.TrainingVideos):
    def __init__(self, root, rows, config, regions):
        super().__init__(root,rows,config); self.regions = regions

    def __getitem__(self,index):
        row,cfg = self.rows[index],self.config
        rng = random.Random(cfg['seed']+self.epoch*1000003+index)
        start,end = base.training_window(row,cfg['seconds'],rng)
        roi = self.regions[row['id']]['roi'] if cfg['arm']=='person_region' else [0.,0.,1.,1.]
        x = read_clip(self.root/row['path'],start,end,cfg['frames'],cfg['size'],roi,
                      flip=rng.random()<.5,brightness=rng.uniform(.9,1.1))
        return x,torch.tensor(float(row['label']))


@torch.inference_mode()
def predictions(model,root,rows,cfg,regions,device):
    model.eval(); result = []
    for row in rows:
        roi = regions[row['id']]['roi'] if cfg['arm']=='person_region' else [0.,0.,1.,1.]
        segments = []
        for a,b in base.windows(row['duration'],cfg['seconds'],cfg['stride']):
            x = read_clip(root/row['path'],a,b,cfg['frames'],cfg['size'],roi).unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                score = float(model(x).flatten().sigmoid()[0].float().cpu())
            segments.append(dict(start=a,end=b,score=score))
        result.append(dict(id=row['id'],group=row['group'],label=row['label'],duration=row['duration'],
                           score=max(s['score'] for s in segments),segments=segments,
                           region_status=regions[row['id']]['status']))
    return result


def settings(args,reference):
    cfg = {key:getattr(args,key) for key in ('arm','epochs','batch_size','workers','seed','smoke')}
    cfg.update(protocol=PROTOCOL,model='r2plus1d_18',frames=4 if args.smoke else 16,
               size=32 if args.smoke else 160,seconds=2.,stride=1.,body_lr=1e-4,head_lr=1e-3,
               source_dataset_sha256=reference['source_dataset_sha256'],regions_sha256=reference['regions_sha256'],
               initial_checkpoint_sha256=reference['initial_checkpoint_sha256'],selection='development_AP',
               video_pooling='sliding_windows_max',offline_augmentation=False,
               online_flip_and_brightness=True,target_precision=TARGET_PRECISION,target_recall=TARGET_RECALL,
               torch_version=str(torch.__version__),runtime_sources=reference['runtime_sources'],
               trainer_sha256=sha256(__file__))
    return cfg


def subsets(data,smoke):
    groups = {part:[r for r in data['samples'] if r['partition']==part and not r['augmentation']]
              for part in ('fit','development','calibration','external_validation')}
    if smoke:
        groups = {part:[next(r for r in rows if r['label']==label) for label in (0,1)] for part,rows in groups.items()}
    return groups


def train(args,data,regions,reference,device):
    cfg = settings(args,reference)
    parts = subsets(data,args.smoke);fit,dev,cal = (parts[k] for k in ('fit','development','calibration'))
    cfg['positive_loss_weight'] = sum(r['label']==0 for r in fit)/sum(r['label']==1 for r in fit)
    if args.output.exists():
        if (args.output/'report.json').is_file() and json.loads((args.output/'config.json').read_text())==cfg:
            saved = json.loads((args.output/'report.json').read_text())
            if sha256(args.output/'best.pt')==saved['checkpoint_sha256']:
                print('Completed matching arm reused: '+str(args.output),flush=True); return
        raise ValueError('Existing arm is incomplete or different. Use a new pair directory; do not overwrite it.')
    torch.manual_seed(args.seed)
    model = base.build_model(False)
    initial_epoch = None if args.smoke else load_initial(model,args.data,data)
    model.to(device)
    dataset = TrainingClips(args.data,fit,cfg,regions['records'])
    loader = DataLoader(dataset,batch_size=args.batch_size,shuffle=True,num_workers=args.workers)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(cfg['positive_loss_weight'],device=device))
    body = [p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('fc.')]
    optimizer = torch.optim.AdamW([dict(params=body,lr=cfg['body_lr']),dict(params=model.fc.parameters(),lr=cfg['head_lr'])],weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    args.output.mkdir(parents=True);base.save_json(args.output/'config.json',cfg)
    history,best_ap,stale = [],-1.,0
    for epoch in range(1,args.epochs+1):
        torch.manual_seed(args.seed+epoch);dataset.epoch = epoch
        model.train();base.frozen_batch_norm(model);losses = []
        for step,(x,y) in enumerate(loader,1):
            optimizer.zero_grad(set_to_none=True);x,y = x.to(device),y.to(device)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                loss = criterion(model(x).flatten(),y)
            if not torch.isfinite(loss): raise ValueError('Non-finite loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(optimizer);scaler.update();losses.append(float(loss.detach().cpu()))
            if step%50==0: print(json.dumps(dict(arm=args.arm,epoch=epoch,step=step,steps=len(loader),loss=float(np.mean(losses)))),flush=True)
        dev_rows = predictions(model,args.data,dev,cfg,regions['records'],device)
        current = summarize(dev_rows,.8)
        entry = dict(arm=args.arm,epoch=epoch,loss=float(np.mean(losses)),development=current)
        history.append(entry);base.save_json(args.output/'history.json',history)
        ckpt = dict(state_dict=model.state_dict(),config=cfg,epoch=epoch,dataset_sha256=cfg['source_dataset_sha256'])
        torch.save(ckpt,args.output/'last.pt')
        if current['average_precision']>best_ap:
            best_ap,stale = current['average_precision'],0
            torch.save(ckpt,args.output/'best.pt');base.save_json(args.output/'development_predictions.json',dev_rows)
        else: stale += 1
        print(json.dumps(entry),flush=True)
        if stale>=3: break
    ckpt = torch.load(args.output/'best.pt',map_location=device,weights_only=True);model.load_state_dict(ckpt['state_dict'])
    cal_rows = predictions(model,args.data,cal,cfg,regions['records'],device)
    cutoff = base.select_threshold(cal_rows,minimum_precision=TARGET_PRECISION)
    base.save_json(args.output/'calibration_predictions.json',cal_rows)
    report = dict(protocol=PROTOCOL,arm=args.arm,smoke=args.smoke,selected_epoch=ckpt['epoch'],
                  initial_epoch=initial_epoch,checkpoint_sha256=sha256(args.output/'best.pt'),threshold=cutoff,
                  calibration=summarize(cal_rows,cutoff),fixed_08_calibration=summarize(cal_rows,.8),
                  threshold_selected_on='calibration_only',comparison_is_blind=False,formal_test_evaluated=False)
    base.save_json(args.output/'report.json',report)


def check_pair(configs):
    if set(configs)!=set(ARMS): raise ValueError('Both E2 arms are required')
    shared = []
    for arm in ARMS:
        cfg = configs[arm]
        if cfg['arm']!=arm or cfg['protocol']!=PROTOCOL: raise ValueError('Wrong E2 arm or protocol')
        shared.append({k:v for k,v in cfg.items() if k!='arm'})
    if shared[0]!=shared[1]: raise ValueError('Paired training settings differ beyond input region')


def evaluate(args,data,regions,reference,device):
    configs = {arm:json.loads((args.output/arm/'config.json').read_text()) for arm in ARMS};check_pair(configs)
    reports = {}
    for arm in ARMS:
        cfg = configs[arm];directory = args.output/arm
        expected = settings(argparse.Namespace(**dict(vars(args),arm=arm)),reference)
        if any(cfg[k]!=v for k,v in expected.items()): raise ValueError('Evaluation settings differ from the trained E2 run')
        ckpt = torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
        report = json.loads((directory/'report.json').read_text())
        if ckpt['config']!=cfg or sha256(directory/'best.pt')!=report['checkpoint_sha256']:
            raise ValueError('Frozen checkpoint/config/report changed')
        model = base.build_model(False).to(device);model.load_state_dict(ckpt['state_dict'])
        rows = predictions(model,args.data,subsets(data,args.smoke)['external_validation'],cfg,regions['records'],device)
        base.save_json(directory/'external_validation_predictions.json',rows)
        reports[arm] = dict(checkpoint_sha256=report['checkpoint_sha256'],calibrated=summarize(rows,report['threshold']),fixed_08=summarize(rows,.8))
        base.save_json(directory/'external_validation.json',reports[arm]);del model
    result = dict(protocol=PROTOCOL,step='E2',complete=not args.smoke,smoke=args.smoke,
                  comparison_is_blind=False,formal_test_evaluated=False,source_dataset_sha256=reference['source_dataset_sha256'],
                  regions_sha256=reference['regions_sha256'],target_precision=TARGET_PRECISION,target_recall=TARGET_RECALL,
                  same_initial_weights_and_training_settings=True,models=reports,
                  roi_coverage=Counter(r['status'] for r in regions['records'].values()),
                  purpose='Single-seed human-region training comparison; formal acceptance remains E5')
    result['person_minus_full'] = {mode:{key:reports['person_region'][mode][key]-reports['full_frame'][mode][key]
                                          if reports['person_region'][mode][key] is not None and reports['full_frame'][mode][key] is not None else None
                                      for key in ('precision','recall','f1','average_precision')}
                                 for mode in ('fixed_08','calibrated')}
    base.save_json(args.output/'pair_summary.json',result)
    render_report(args.output,result)
    print(json.dumps(result),flush=True)


def render_report(out,result):
    tables = []
    for mode,title in [('fixed_08','固定0.8阈值'),('calibrated','各自在校准集确定的阈值')]:
        lines = []
        for arm in ARMS:
            item = result['models'][arm][mode]
            def fmt(x): return '未找到满足条件的阈值' if x is None else f'{x:.1%}'
            lines.append(f'<tr><td>{arm}</td><td>{fmt(item["precision"])}</td><td>{fmt(item["recall"])}</td><td>{fmt(item["f1"])}</td><td>{fmt(item["average_precision"])}</td></tr>')
        tables.append('<h2>'+title+'</h2><table><tr><th>输入组</th><th>精确率</th><th>召回率</th><th>F1</th><th>AP</th></tr>'+''.join(lines)+'</table>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KFE E2训练对照</title><style>body{font:16px/1.7 system-ui,sans-serif;max-width:1000px;margin:30px auto;padding:0 18px;color:#183344}table{border-collapse:collapse;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f7;padding:15px}</style><h1>KFE E2：完整画面与人体区域训练对照</h1>'''
    page+='<p>两组从相同KFE初始权重开始，保持取窗、模型和训练设置一致。保留原来的窗口最高分汇总；本轮不混入新的时序训练方法。正式目标为错误类精确率≥80%、召回率≥70%。</p>'
    page+='<p>本次使用此前反复分析过的评估集，不是盲测或产品验收。人体框来自独立检测器；自动选人仍可能出错，粗框内也含背景。失败或多人歧义时保留完整画面，不丢弃样本。</p>'
    if result['smoke']:page+='<p>本页为随机权重、极少样本的程序小检查，不代表正式E2效果。</p>'
    page+=''.join(tables)+'<h2>完整结果：含时长分组和误报率</h2><pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre></html>'
    (out/'report.html').write_text(page,encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('audit','train','evaluate-pair'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('experiment.json'))
    parser.add_argument('--regions',type=Path,default=Path(__file__).with_name('regions.json'))
    parser.add_argument('--output',type=Path,default=Path('runs/e2'))
    parser.add_argument('--arm',choices=ARMS,default='full_frame')
    parser.add_argument('--epochs',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if min(args.epochs,args.batch_size)<1 or args.workers<0: raise ValueError('Invalid training settings')
    data,regions,reference = load_data(args.data,args.reference,args.regions)
    if args.command=='audit':
        base.check_dataset(args.data,data)
        print(json.dumps(dict(step='E2',original_partitions=dict(Counter(r['partition'] for r in data['samples'] if not r['augmentation'])),
                              regions=regions['counts'],formal_test_read=False)),flush=True);return
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda' and not args.smoke: raise ValueError('Run formal E2 in the existing PAI GPU instance')
    torch.set_num_threads(4)
    if args.command=='train':train(args,data,regions,reference,device)
    else:evaluate(args,data,regions,reference,device)


if __name__=='__main__': main()
