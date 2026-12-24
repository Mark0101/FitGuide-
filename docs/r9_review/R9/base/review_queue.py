"""Combine two heads at the same observed bottom. Leave reference labels blank for human review."""
import csv
import random
from pathlib import Path

def build(events):
    groups=[]
    for e in sorted(events,key=lambda r:r['bottom_s']):
        task=next(iter(e['results']))
        if not groups or e['bottom_s']-groups[-1][0]['bottom_s']>.20 or task in groups[-1][0]['results']:
            groups.append([])
        groups[-1].append(e)
    result=[]
    for group in groups:
        t=sum(row['bottom_s'] for row in group)/len(group)
        support=[r['support'] for r in group]
        if 'split' in support:reason='两路判断不一致'
        elif any(r['interrupted'] for r in group):reason='姿态观测中断'
        elif 'single' in support or len(group)<2:reason='证据不完整'
        elif any(next(iter(r['results'].values()))['confidence']=='低' for r in group):reason='低置信'
        else:reason='一致样本抽查'
        result.append(dict(start_s=round(max(t-1.4,0),3),bottom_s=round(t,3),end_s=round(t+1.4,3),reason=reason))
    return result

def write_queue(path,events,max_rows):
    if max_rows<1:raise ValueError('Review budget must be positive')
    all_rows=build(events)
    order=['两路判断不一致','姿态观测中断','证据不完整','低置信','一致样本抽查']
    rng=random.Random(20261219)
    rng.shuffle(all_rows)
    ordered=sorted(all_rows,key=lambda q:order.index(q['reason']))
    unique=[]
    for item in ordered:
        if all(abs(item['bottom_s']-r['bottom_s'])>=.74 for r in unique):
            unique.append(item)
    audits=[q for q in unique if q['reason']==order[-1]]
    reserve=min(len(audits),max_rows//5)
    review=[q for q in unique if q['reason']!=order[-1]][:max_rows-reserve]
    review+=audits[:max_rows-len(review)]
    with Path(path).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['start_s','bottom_s','end_s','reason','is_squat','shallow_depth','forward_lean','unclear','notes'])
        w.writeheader()
        w.writerows(review)
    return len(review)
