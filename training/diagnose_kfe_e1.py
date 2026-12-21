"""E1 frozen-model interventions; no training, threshold search or test videos."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

try:
    from . import train_kfe_video as baseline
except ImportError:
    import train_kfe_video as baseline

CONDITIONS = ('original', 'hide_background', 'hide_person_region', 'static_middle', 'shuffle_time')
TITLES = dict(original='原始输入', hide_background='保留人体区域／遮挡外围',
              hide_person_region='遮挡人体区域／保留外围', static_middle='重复窗口中间帧', shuffle_time='打乱窗口帧顺序')
THRESHOLD = .8


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def region_mask(width, height, size, roi):
    if len(roi)!=4 or not 0<=roi[0]<roi[2]<=1 or not 0<=roi[1]<roi[3]<=1:
        raise ValueError('Invalid reviewed person region')
    scale=size/max(width,height)
    rw,rh=max(1,round(width*scale)),max(1,round(height*scale))
    left,top=(size-rw)//2,(size-rh)//2
    x0,y0=left+int(np.floor(roi[0]*rw)),top+int(np.floor(roi[1]*rh))
    x1,y1=left+int(np.ceil(roi[2]*rw)),top+int(np.ceil(roi[3]*rh))
    body=torch.zeros((size,size),dtype=torch.bool);body[y0:y1,x0:x1]=True
    visible=torch.zeros_like(body);visible[top:top+rh,left:left+rw]=True
    return body,visible


def intervene(x, condition, masks, seed):
    if condition=='original': return x
    if condition=='static_middle': return x[:,x.shape[1]//2:x.shape[1]//2+1].expand_as(x).clone()
    if condition=='shuffle_time':
        order=list(range(x.shape[1]));random.Random(seed).shuffle(order)
        return x[:,order].clone()
    body,visible=masks
    mask=visible&~body if condition=='hide_background' else body if condition=='hide_person_region' else None
    if mask is None: raise ValueError('Unknown intervention')
    fill=(torch.full_like(baseline.MEAN,114/255)-baseline.MEAN)/baseline.STD
    return torch.where(mask[None,None],fill,x)


def metrics(rows):
    tp=sum(r['label']==1 and r['score']>=THRESHOLD for r in rows)
    fp=sum(r['label']==0 and r['score']>=THRESHOLD for r in rows)
    fn=sum(r['label']==1 and r['score']<THRESHOLD for r in rows)
    tn=sum(r['label']==0 and r['score']<THRESHOLD for r in rows)
    p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.
    return dict(videos=len(rows),precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,
                tp=tp,fp=fp,fn=fn,tn=tn)


def summary(rows, reference, smoke):
    result=dict(protocol='kfe_pose_motion_e1',step='E1',smoke=smoke,complete=not smoke,
                threshold=THRESHOLD,threshold_search=False,training_performed=False,
                cohort_size=len(rows)//(2*len(CONDITIONS)),partitions=['development'],test_videos_read=0,
                cohort_is_balanced_probe_not_business_validation=True,models={})
    for arm in ('original','augmented'):
        arm_rows=[r for r in rows if r['arm']==arm]
        normal={r['id']:r for r in arm_rows if r['condition']=='original'}
        reproducibility=[abs(r['score']-r['reference_score']) for r in normal.values()]
        if max(reproducibility)>.02:
            raise ValueError('Original inference differs from saved predictions by >0.02; diagnose runtime/preprocessing first')
        modes={}
        for condition in CONDITIONS:
            cases=[r for r in arm_rows if r['condition']==condition]
            shifts=[r['score']-normal[r['id']]['score'] for r in cases]
            item=metrics(cases)
            item.update(mean_absolute_score_change=float(np.mean(np.abs(shifts))),
                        mean_score_change=float(np.mean(shifts)),
                        mean_true_class_margin_change=float(np.mean([(2*r['label']-1)*s for r,s in zip(cases,shifts)])),
                        decision_flips=sum((r['score']>=THRESHOLD)!=(normal[r['id']]['score']>=THRESHOLD) for r in cases))
            modes[condition]=item
        result['models'][arm]=dict(checkpoint_sha256=reference['models'][arm]['sha256'],
                                   original_max_score_difference=max(reproducibility),conditions=modes)
    return result


def contact(x, row, masks, out):
    thumb=150
    image=Image.new('RGB',(thumb*6,145*len(CONDITIONS)),(240,244,246));draw=ImageDraw.Draw(image)
    for i,condition in enumerate(CONDITIONS):
        y=intervene(x,condition,masks,f"42:{row['id']}:0.000000")
        rgb=((y*baseline.STD+baseline.MEAN).clamp(0,1)*255).byte().permute(1,2,3,0).numpy()
        for j,index in enumerate([0,3,6,9,12,15]):
            frame=Image.fromarray(rgb[index]);frame.thumbnail((140,115))
            image.paste(frame,(j*thumb+(thumb-frame.width)//2,i*145+23))
        draw.text((4,i*145+4),condition,fill=(20,35,45))
    name=row['id'].replace(':','_')+'.jpg'
    image.save(out/'contacts'/name,quality=88)
    return name


def render_report(out, result, rows):
    tables=[]
    for arm,title in [('original','A 原片组'),('augmented','B 离线增强组')]:
        cells=[]
        for mode,item in result['models'][arm]['conditions'].items():
            cells.append(f'<tr><td>{TITLES[mode]}</td><td>{item["precision"]:.1%}</td><td>{item["recall"]:.1%}</td><td>{item["mean_absolute_score_change"]:.3f}</td><td>{item["decision_flips"]}</td><td>{item["fp"]}/{item["fn"]}</td></tr>')
        tables.append(f'<h2>{title}</h2><table><thead><tr><th>输入条件</th><th>精确率</th><th>召回率</th><th>平均分数变化绝对值</th><th>判定翻转</th><th>误报／漏报</th></tr></thead><tbody>'+''.join(cells)+'</tbody></table>')
    cards=[]
    ids=list(dict.fromkeys(r['id'] for r in rows))
    for identifier in ids:
        subset=[r for r in rows if r['id']==identifier];first=subset[0]
        body=''.join(f'<tr><td>{r["arm"]}</td><td>{TITLES[r["condition"]]}</td><td>{r["score"]:.4f}</td><td>{r["score"]-next(v["score"] for v in subset if v["arm"]==r["arm"] and v["condition"]=="original"):+.4f}</td></tr>' for r in subset)
        cards.append(f'<details><summary>{html.escape(identifier)} · {"error" if first["label"] else "noerror"} · {first["duration"]:.2f}s · 人体区域占画面 {first["region_area_fraction"]:.0%}</summary><img src="contacts/{first["contact"]}" alt="五种输入干预逐帧示例"><table><tr><th>模型</th><th>条件</th><th>错误分数</th><th>相对原输入</th></tr>{body}</table></details>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KFE E1 姿态与运动诊断</title><style>body{font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;margin:28px auto;max-width:1100px;padding:0 18px;color:#193344;background:#f4f6f8}table{border-collapse:collapse;width:100%;background:white;margin:12px 0 24px}td,th{text-align:left;padding:10px;border-bottom:1px solid #dce5ec}th{font-size:13px}details{background:white;padding:14px;margin:12px 0;border-radius:10px}summary{cursor:pointer}img{display:block;width:100%;height:auto}p{max-width:90ch}.notice{border-left:4px solid #267b70;padding:12px;background:#e8f2ef}@media(max-width:700px){td,th{padding:6px;font-size:12px}body{padding:0 10px}}</style><h1>KFE E1：模型对人体区域与时间顺序的敏感性</h1>'''
    page+=f'<p>固定两组模型、{result["cohort_size"]}段开发原片、阈值0.8；没有训练、调阈值或读取正式测试视频。'+('本报告为2段技术小检查，不能作为E1完整结论。' if result['smoke'] else '')+'</p>'
    page+='<p class="notice">这是刻意平衡类别和时长的小规模诊断，不是精确率80%／召回率70%的产品验收。遮挡造成分布变化，人体区域框内也可能包含背景；不同遮挡面积不可当作严格等量干预。静态帧会移除其它姿态时刻，乱序也会产生不自然输入，因此这些结果只提供线索，不能单独证明模型已经理解人体姿态或运动。</p>'
    page+=''.join(tables)+'<h2>逐视频结果与输入对照</h2><p>原始输入重现与既有预测分数逐条核对。每个例子使用固定、人工复核的人体区域框；它不是人体骨架标注。原始列与遮挡列保留同样的灰色补边。</p>'+''.join(cards)+'</html>'
    (out/'report.html').write_text(page,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--pair',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('e1_reference.json'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    ref=json.loads(args.reference.read_text(encoding='utf-8'))
    if args.output.exists(): raise ValueError('Use a new E1 output directory; existing results are not overwritten')
    if digest(args.data/'dataset.json')!=ref['source_dataset_sha256']: raise ValueError('Wrong reused PAI dataset')
    if digest(baseline.__file__)!=ref['models']['original']['config']['implementation_sha256']['v1']:
        raise ValueError('Baseline preprocessing source differs from the paired training runtime')
    if ref['protocol']!='kfe_pose_motion_e1' or ref['roi_review'].get('reviewed') is not True: raise ValueError('Reviewed E1 reference required')
    selected=ref['cohort']
    if args.smoke:selected=[next(r for r in selected if r['label']==label) for label in (0,1)]
    if any(r['partition']!='development' or r['augmentation'] for r in selected): raise ValueError('E1 accepts original development samples only')
    for row in selected:
        path=(args.data/row['path']).resolve()
        if not path.is_relative_to(args.data.resolve()) or digest(path)!=row['sha256']: raise ValueError('Selected video path/hash differs')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda' and not args.smoke: raise ValueError('Run full E1 on the existing PAI GPU instance')
    torch.set_num_threads(4);models={}
    for arm in ('original','augmented'):
        path=args.pair/arm/'best.pt'
        if digest(path)!=ref['models'][arm]['sha256']: raise ValueError('Wrong '+arm+' checkpoint')
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        if checkpoint['config']!=ref['models'][arm]['config']: raise ValueError('Checkpoint configuration differs')
        model=baseline.build_model(False);model.load_state_dict(checkpoint['state_dict'],strict=True)
        models[arm]=model.to(device).eval()
    args.output.mkdir(parents=True);(args.output/'contacts').mkdir()
    (args.output/'e1_reference.json').write_text(json.dumps(ref,ensure_ascii=False,indent=2),encoding='utf-8')
    rows=[]
    with torch.inference_mode():
        for i,row in enumerate(selected):
            cap=cv2.VideoCapture(str(args.data/row['path']));width,height=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));cap.release()
            masks=region_mask(width,height,160,row['roi'])
            scores={(arm,c):[] for arm in models for c in CONDITIONS};contact_file=None
            for start,end in baseline.windows(row['duration'],2.,1.):
                x=baseline.read_clip(args.data/row['path'],start,end,16,160)
                if contact_file is None:contact_file=contact(x,row,masks,args.output)
                for condition in CONDITIONS:
                    y=intervene(x,condition,masks,f"42:{row['id']}:{start:.6f}").unsqueeze(0).to(device)
                    for arm,model in models.items():
                        with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                            score=float(model(y).flatten().sigmoid()[0].float().cpu())
                        scores[arm,condition].append(dict(start=start,end=end,score=score))
            for (arm,condition),segments in scores.items():
                top=max(segments,key=lambda s:s['score'])
                rows.append(dict(id=row['id'],label=row['label'],duration=row['duration'],arm=arm,condition=condition,
                                 score=top['score'],segments=segments,reference_score=row['reference_scores'][arm],
                                 region_area_fraction=(row['roi'][2]-row['roi'][0])*(row['roi'][3]-row['roi'][1]),
                                 peak_overlaps_annotation=any(min(top['end'],b)>max(top['start'],a) for a,b in row['intervals']) if row['label'] else None,
                                 contact=contact_file))
            print(json.dumps(dict(step='E1',done=i+1,total=len(selected),id=row['id'])),flush=True)
            (args.output/'predictions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    result=summary(rows,ref,args.smoke)
    result['runtime']=dict(torch=torch.__version__,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
                           baseline_sha256=digest(baseline.__file__),runner_sha256=digest(__file__))
    (args.output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    render_report(args.output,result,rows)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
