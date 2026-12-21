"""Read-only appearance interventions on a frozen development cohort after M4."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import traceback
import zipfile

import cv2
import numpy as np
import torch
from torchvision.models.video import r2plus1d_18

try:
    from . import train_md_m2 as m2
except ImportError:
    import train_md_m2 as m2

PROTOCOL = 'kfe_appearance_stability_v1'
BACKGROUND = ('original','background_roundtrip','background_hue_plus','background_hue_minus','background_blur')
GARMENT = ('garment_roundtrip','garment_hue_plus','garment_hue_minus')
TITLES = dict(original='原始输入',background_roundtrip='背景颜色转换对照',background_hue_plus='背景色相＋30°',
    background_hue_minus='背景色相－30°',background_blur='背景轻度模糊',garment_roundtrip='衣服区域转换对照',
    garment_hue_plus='衣服局部色相＋30°',garment_hue_minus='衣服局部色相－30°')


def images_from_clip(x):
    return ((x*m2.base.STD+m2.base.MEAN).clamp(0,1)*255).round().byte().permute(1,2,3,0).numpy()


def rectangle_mask(shape, roi, width, height):
    size = shape[-1]
    scale = size/max(width,height); rw,rh = max(1,round(width*scale)),max(1,round(height*scale))
    left,top = (size-rw)//2,(size-rh)//2
    x0,y0,x1,y1 = roi
    mask = np.zeros((size,size),bool)
    mask[top+int(np.floor(y0*rh)):top+int(np.ceil(y1*rh)),
         left+int(np.floor(x0*rw)):left+int(np.ceil(x1*rw))] = True
    return mask


def appearance_masks(x, case):
    rgb = images_from_clip(x); size = x.shape[-1]
    width,height = case['width'],case['height']
    visible = rectangle_mask(x.shape,[0,0,1,1],width,height)
    a,b,c,d = case['roi']; dx,dy = .04,.04
    expanded = [max(0,a-dx),max(0,b-dy),min(1,c+dx),min(1,d+dy)]
    protected = rectangle_mask(x.shape,expanded,width,height)
    # Conservatively retain the whole possible barbell-height band and the foot/floor reference.
    protected |= rectangle_mask(x.shape,[0,max(0,b-.12),1,min(1,b+.72*(d-b)+.06)],width,height)
    protected |= rectangle_mask(x.shape,[0,max(0,d-.06),1,1],width,height)
    moving = (rgb.max(axis=0).astype(int)-rgb.min(axis=0).astype(int)).max(axis=-1)>30
    moving = cv2.dilate(moving.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    protected |= moving
    background = visible & ~protected
    garment = np.zeros(rgb.shape[:3],np.float32)
    policy = case.get('garment')
    if policy:
        spatial = rectangle_mask(x.shape,policy['roi'],width,height)
        for index,frame in enumerate(rgb):
            hsv = cv2.cvtColor(frame,cv2.COLOR_RGB2HSV).astype(np.float32)
            distance = np.abs(hsv[:,:,0]-policy['hue_center'])
            distance = np.minimum(distance,180-distance)
            hue_weight = np.clip((policy['hue_radius']+5-distance)/5,0,1)
            saturation = np.clip((hsv[:,:,1]-30)/25,0,1)
            value = np.clip((hsv[:,:,2]-20)/20,0,1)
            garment[index] = hue_weight*saturation*value*spatial
    return rgb,background,garment,visible


def transform(x, case, condition, masks=None):
    if masks is None: masks = appearance_masks(x,case)
    rgb,background,garment,visible = masks
    if condition == 'original': return x,dict(eligible=True,changed_fraction=0.,protected_pixels_unchanged=True)
    output = rgb.copy()
    is_background = condition.startswith('background_')
    if not is_background and not case.get('garment'):
        return x,dict(eligible=False,reason='no_reviewed_colored_garment',changed_fraction=0.)
    delta = 15 if condition.endswith('_plus') else -15 if condition.endswith('_minus') else 0
    for index,frame in enumerate(rgb):
        if condition == 'background_blur':
            converted = cv2.GaussianBlur(frame,(5,5),1.2)
        else:
            hsv = cv2.cvtColor(frame,cv2.COLOR_RGB2HSV)
            shift = delta if is_background else delta*garment[index]
            hsv[:,:,0] = (np.rint(hsv[:,:,0].astype(float)+shift)%180).astype(np.uint8)
            converted = cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
        if is_background:
            output[index,background] = converted[background]
        else:
            selected = garment[index]>0
            output[index,selected] = converted[selected]
    changed = (np.abs(output.astype(int)-rgb.astype(int)).max(axis=-1)>2)&visible[None]
    fraction = float(changed.sum()/(len(rgb)*max(1,int(visible.sum()))))
    raw = torch.from_numpy(output).permute(3,0,1,2).float()/255
    altered = (raw-m2.base.MEAN)/m2.base.STD
    allowed = np.broadcast_to(background,rgb.shape[:3]) if is_background else garment>0
    # Preserve every unselected float input exactly, including body protection and letterboxing.
    altered = torch.where(torch.from_numpy(allowed.copy())[None],altered,x)
    spatial_area = float(allowed.sum()/(len(rgb)*max(1,int(visible.sum()))))
    control = condition.endswith('roundtrip')
    eligible = spatial_area>=.01 and (control or fraction>=.005)
    assert torch.equal(altered[:,:,~torch.from_numpy(visible)],x[:,:,~torch.from_numpy(visible)])
    if is_background: assert torch.equal(altered[:,:,~torch.from_numpy(background)],x[:,:,~torch.from_numpy(background)])
    return altered,dict(eligible=eligible,changed_fraction=fraction,selected_fraction=spatial_area,
        protected_pixels_unchanged=True,reason='' if eligible else 'intervention_too_small_not_evidence_of_invariance')


def contact(x,case,path):
    conditions = list(BACKGROUND)+(list(GARMENT) if case.get('garment') else [])
    frames = [0,x.shape[1]//3,2*x.shape[1]//3,x.shape[1]-1]
    canvas = np.full((len(conditions)*185,4*170,3),245,np.uint8)
    masks = appearance_masks(x,case)
    for row,condition in enumerate(conditions):
        y,_ = transform(x,case,condition,masks)
        images = images_from_clip(y)
        cv2.putText(canvas,condition,(5,row*185+17),cv2.FONT_HERSHEY_SIMPLEX,.42,(25,25,25),1,cv2.LINE_AA)
        for col,index in enumerate(frames):
            im = cv2.resize(images[index],(160,160))
            canvas[row*185+23:row*185+183,col*170:col*170+160] = im
    path.parent.mkdir(parents=True,exist_ok=True)
    ok,encoded = cv2.imencode('.jpg',cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,87])
    if not ok: raise ValueError('Cannot encode diagnostic preview')
    path.write_bytes(encoded.tobytes())


def resolve_models(reference,m4_run,allow_smoke=False):
    if not (m4_run/'comparison.json').is_file(): raise ValueError('M4尚未完成：需要先完成训练、比较和打包。')
    if m2.status(m4_run)['runner_active']: raise ValueError('M4后台仍在运行，请等待完成后再做外观诊断。')
    result = json.loads((m4_run/'comparison.json').read_text(encoding='utf-8'))
    if result['protocol'] != 'kfe_md_temporal_aux_v1' or (result['smoke'] and not allow_smoke):
        raise ValueError('Not a completed formal M4 result')
    if result['formal_test_evaluated']: raise ValueError('Unexpected test evaluation')
    output = {}
    for arm in ('video_only','temporal_aux'):
        info = result['checkpoints'][arm]; path = Path(info['path'])
        if not path.is_file() or m2.sha256(path) != info['sha256']: raise ValueError('M4 checkpoint missing or changed: '+arm)
        if arm == 'video_only' and not allow_smoke and info['sha256'] != reference['control_checkpoint_sha256']:
            raise ValueError('M3 control differs from the frozen reference')
        checkpoint = torch.load(path,map_location='cpu',weights_only=True)
        config = checkpoint['config']
        if not allow_smoke:
            if config['labeled_dataset_sha256'] != reference['dataset_sha256'] or (config['size'],config['frames']) != (160,32):
                raise ValueError('Unexpected inference recipe')
            if arm == 'temporal_aux':
                if config['protocol'] != 'kfe_md_temporal_aux_v1' or config['auxiliary_loss_weight'] != .5:
                    raise ValueError('M4 auxiliary recipe differs')
                if config['reference_sha256'] != reference['expected_m4_reference_sha256']:
                    raise ValueError('M4 training reference differs')
                for name,expected in reference['expected_m4_code_sha256'].items():
                    if config['implementation_sha256'].get(name) != expected: raise ValueError('Wrong M4 implementation: '+name)
        output[arm] = dict(path=path,sha256=info['sha256'],config=config,
                           threshold=result['results'][arm]['threshold'])
    return output


def association_audit(data,cohort):
    rows = [r for r in data['samples'] if not r.get('augmentation')]
    groups = defaultdict(Counter)
    for row in rows: groups[(row['partition'],row['group'])][str(row['label'])]+=1
    repeated = [{'partition':p,'source_group':g,'label_counts':dict(counts)}
                for (p,g),counts in groups.items() if sum(counts.values())>=2]
    return dict(original_videos=len(rows),cohort_size=len(cohort),
        known_person_ids=sum(bool(r.get('person_id')) for r in rows),known_scene_ids=sum(bool(r.get('scene_id')) for r in rows),
        repeated_source_groups=repeated,
        conclusion='Source IDs are not person/scene IDs. This manifest cannot quantify person or gym-label association. No identity inferred from clothes.',
        cohort_selection='fixed balanced development probe, not a prevalence sample')


def summarize(records,models):
    result = dict(protocol=PROTOCOL,training_performed=False,threshold_search=False,formal_test_used=False,
        purpose='Exploratory appearance sensitivity, not accuracy acceptance or proof of causal shortcut learning.',models={})
    for arm,model in models.items():
        normal = {r['id']:r['score'] for r in records if r['arm']==arm and r['condition']=='original'}
        original_logits = {r['id']:r['logit'] for r in records if r['arm']==arm and r['condition']=='original'}
        controls = {(r['id'],r['condition']):r for r in records if r['arm']==arm and r['condition'].endswith('roundtrip')}
        conditions = {}
        for condition in BACKGROUND+GARMENT:
            rows = [r for r in records if r['arm']==arm and r['condition']==condition and r['eligible']]
            if not rows: conditions[condition]=dict(videos=0);continue
            shifts = [r['score']-normal[r['id']] for r in rows]
            control_condition = 'background_roundtrip' if condition.startswith('background_') else 'garment_roundtrip'
            # Matched conversion controls distinguish appearance shifts from RGB/HSV rounding.
            paired = [r['score']-controls[(r['id'],control_condition)]['score'] for r in rows] if condition!='original' else []
            cutoff = model['threshold']
            conditions[condition]=dict(videos=len(rows),mean_absolute_score_change=float(np.mean(np.abs(shifts))),
                median_absolute_score_change=float(np.median(np.abs(shifts))),mean_score_change=float(np.mean(shifts)),
                mean_absolute_logit_change=float(np.mean([abs(r['logit']-original_logits[r['id']]) for r in rows])),
                mean_absolute_change_vs_conversion_control=float(np.mean(np.abs(paired))) if paired else None,
                shifts_over_0_1=sum(abs(s)>=.1 for s in shifts),
                decision_flips=sum((r['score']>=cutoff)!=(normal[r['id']]>=cutoff) for r in rows) if cutoff is not None else None,
                mean_changed_fraction=float(np.mean([r['changed_fraction'] for r in rows])))
        result['models'][arm]=dict(checkpoint_sha256=model['sha256'],threshold=model['threshold'],conditions=conditions)
    return result


def render_report(output,reference,summary,records):
    blocks=[]
    for arm,model in summary['models'].items():
        lines=[]
        for condition,metrics in model['conditions'].items():
            if not metrics['videos']:continue
            paired=metrics['mean_absolute_change_vs_conversion_control']
            paired_text=f'{paired:.4f}' if paired is not None else '—'
            lines.append(f'<tr><td>{TITLES[condition]}</td><td>{metrics["videos"]}</td><td>{metrics["mean_absolute_score_change"]:.4f}</td><td>{paired_text}</td><td>{metrics["shifts_over_0_1"]}</td><td>{metrics["decision_flips"]}</td></tr>')
        blocks.append(f'<h2>{arm}</h2><table><tr><th>输入条件</th><th>有效视频数</th><th>平均分数变化绝对值</th><th>相对转换对照的变化</th><th>变化≥0.1的段数</th><th>原阈值判定翻转</th></tr>'+''.join(lines)+'</table>')
    cards=[]
    for case in reference['cohort']:
        subset=[r for r in records if r['id']==case['id']]
        lines=''.join(f'<tr><td>{r["arm"]}</td><td>{TITLES[r["condition"]]}</td><td>{r["score"]:.4f}</td><td>{r["changed_fraction"]:.1%}</td><td>{r["eligible"]}</td></tr>' for r in subset)
        name=case['id'].replace(':','_')+'.jpg'
        cards.append(f'<details><summary>{html.escape(case["id"])} · KFE标签{case["label"]}</summary><img src="contacts/{name}" alt="原始及受控外观变化输入"><table><tr><th>模型</th><th>条件</th><th>错误分数</th><th>实际变化面积</th><th>有效干预</th></tr>{lines}</table></details>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KFE外观稳定性诊断</title><style>body{max-width:1100px;margin:25px auto;padding:0 16px;font:15px/1.7 system-ui;background:#f5f6f8;color:#18313c}table{width:100%;border-collapse:collapse;background:white;margin:12px 0}td,th{padding:9px;text-align:left;border-bottom:1px solid #ddd}details{padding:14px;margin:12px 0;background:white}summary{cursor:pointer}img{max-width:100%;height:auto}.note{background:#fff3cd;padding:12px}</style><h1>KFE外观稳定性诊断</h1>'''
    page+='<p>冻结的24段开发视频，比较M3整段模型和M4辅助监督模型；不训练、不选阈值、不读取正式test。</p>'
    page+='<p class="note">背景只改保护区外像素，保留人体粗框、杠铃运动高度带、脚下参考区及明显运动像素。衣服局部变色只用于经过复核的有色衣服样本；不是精确衣服分割。改变幅度不足的输入不作为稳定证据。色彩转换对照用于识别数值舍入影响。灰度衣服、全部背景及人物身份依赖并未被完整排除；这不是业务精确率／召回率验收。</p>'
    page+='<p><strong>怎样决定下一步：</strong>先逐例检查处理是否保留动作细节；再比较转换对照、正负方向变色及多个视频。只有预测变化明显超过转换误差且在多个有效干预中出现，才支持优先复现CVCSPC（跨视角、跨人物姿态对比学习）。0.1仅为浏览线索，不是统计检验或自动通过标准。一次分数波动不能定位内部特征问题；全部条件稳定也不能排除未测试的外观依赖。CVCSPC仍需单独验证效果，不保证召回率提升。</p>'
    page+=''.join(blocks)+'<h2>逐视频输入及预测</h2>'+''.join(cards)
    page+='<p>人物／场景ID在现有清单中缺失，来源编号不能代替人物身份。请结合association_audit.json及appearance_review.csv理解这项限制。</p></html>'
    (output/'appearance_report.html').write_text(page,encoding='utf-8')


def export_results(output):
    if not (output/'summary.json').is_file():raise ValueError('Diagnostic is incomplete; do not export partial results as complete')
    target=output.parent/(output.name+'_reports.zip')
    if not target.exists():
        temporary=target.with_suffix('.partial.zip')
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(output.rglob('*')):
                if path.is_file() and path.suffix in ('.json','.csv','.jpg','.html','.log'):
                    archive.write(path,output.name+'/'+path.relative_to(output).as_posix())
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:raise ValueError('Diagnostic result CRC failure')
        temporary.replace(target)
    return dict(path=str(target),bytes=target.stat().st_size,sha256=m2.sha256(target))


def run(args,reference):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    with m2.pair_lock(output):
        if not reference['visual_review']['approved']:raise ValueError('Intervention preview review is incomplete')
        if m2.sha256(args.data/'dataset.json')!=reference['dataset_sha256']:raise ValueError('Wrong frozen dataset')
        models=resolve_models(reference,args.m4_run,allow_smoke=args.smoke)
        signature=dict(reference_sha256=m2.sha256(args.reference),models={a:m['sha256'] for a,m in models.items()},smoke=args.smoke)
        if (output/'signature.json').exists():
            if json.loads((output/'signature.json').read_text(encoding='utf-8'))!=signature:raise ValueError('Existing diagnostic uses other models or settings')
        else:m2.save_json(output/'signature.json',signature)
        if (output/'summary.json').exists():return json.loads((output/'summary.json').read_text(encoding='utf-8'))
        data=m2.base.read_dataset(args.data)
        m2.save_json(output/'association_audit.json',association_audit(data,reference['cohort']))
        records=[]
        try:
            for arm,info in models.items():
                checkpoint=torch.load(info['path'],map_location='cpu',weights_only=True)
                model=r2plus1d_18(weights=None);model.fc=torch.nn.Linear(model.fc.in_features,1)
                model.load_state_dict(checkpoint['model'],strict=True);model.to(args.device).eval()
                for index,case in enumerate(reference['cohort']):
                    if case['partition']!='development' or case.get('augmentation'):raise ValueError('Only original development cases allowed')
                    path=args.data/case['path']
                    if m2.sha256(path)!=case['sha256']:raise ValueError('Diagnostic video changed')
                    cache=output/'cases'/arm/(case['id'].replace(':','_')+'.json')
                    if cache.is_file():records.extend(json.loads(cache.read_text(encoding='utf-8')));continue
                    x=m2.base.read_clip(path,0.,case['duration'],32,160)
                    masks=appearance_masks(x,case)
                    contact(x,case,output/'contacts'/(case['id'].replace(':','_')+'.jpg'))
                    local=[]
                    for condition in BACKGROUND+(GARMENT if case.get('garment') else ()):
                        y,metadata=transform(x,case,condition,masks)
                        with torch.inference_mode(),torch.autocast(device_type=args.device,enabled=args.device=='cuda'):
                            value=model(y[None].to(args.device)).flatten()
                            score=float(value.sigmoid().float().cpu());logit=float(value.float().cpu())
                        local.append(dict(id=case['id'],label=case['label'],arm=arm,condition=condition,score=score,logit=logit,**metadata))
                    expected=case.get('control_reference_score')
                    if arm=='video_only' and expected is not None and abs(local[0]['score']-expected)>.02:
                        raise ValueError('Original control inference differs by >0.02; diagnose runtime before interpreting interventions')
                    cache.parent.mkdir(parents=True,exist_ok=True);m2.save_json(cache,local);records.extend(local)
                    m2.save_json(output/'progress.json',dict(model=arm,video=index+1,total=len(reference['cohort'])))
                    print(json.dumps(dict(model=arm,video=index+1,total=len(reference['cohort']))),flush=True)
                del model
                if args.device=='cuda':torch.cuda.empty_cache()
            with (output/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as stream:
                keys=['id','label','arm','condition','score','logit','eligible','changed_fraction']
                writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(records)
            with (output/'appearance_review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['id','label','source_group','person_id_unknown','scene_id_unknown'])
                for case in reference['cohort']:writer.writerow([case['id'],case['label'],case['group'],'',''])
            summary=summarize(records,models);summary['smoke']=args.smoke
            m2.save_json(output/'records.json',records);render_report(output,reference,summary,records)
            m2.save_json(output/'summary.json',summary)
            (output/'failure.json').unlink(missing_ok=True)
            m2.save_json(output/'exports.json',export_results(output))
            return summary
        except BaseException as error:
            m2.save_json(output/'failure.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
            raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run','ready','status','export'))
    parser.add_argument('--data',type=Path)
    parser.add_argument('--m4-run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('appearance_reference.json'))
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args(argv);torch.set_num_threads(4)
    if args.command=='status':
        result=m2.status(args.output);result.pop('arms');result.pop('pair_complete')
        result['complete']=(args.output/'summary.json').is_file()
        if (args.output/'progress.json').is_file():result['progress']=json.loads((args.output/'progress.json').read_text(encoding='utf-8'))
    elif args.command=='export':result=export_results(args.output)
    else:
        if args.data is None or args.m4_run is None:parser.error('--data and --m4-run are required')
        reference=json.loads(args.reference.read_text(encoding='utf-8'))
        if reference['protocol']!=PROTOCOL:raise ValueError('Wrong appearance reference')
        for name,expected in reference['code_sha256'].items():
            if m2.sha256(Path(__file__).with_name(name))!=expected:raise ValueError('Diagnostic implementation changed')
        if args.command=='ready':
            models=resolve_models(reference,args.m4_run,allow_smoke=args.smoke)
            result=dict(m4_complete=True,models={a:dict(path=str(m['path']),sha256=m['sha256'],threshold=m['threshold']) for a,m in models.items()},inference_performed=False)
        else:result=run(args,reference)
    print(json.dumps(result,ensure_ascii=False));return result


if __name__=='__main__':main()
