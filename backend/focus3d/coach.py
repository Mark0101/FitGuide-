"""Small, offline, demonstration-trained movement comparison head.

Compare a cycle with one selected reference style, not a population norm.
No extra detector, training server or optimization of the seven-class head.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from . import stages
from .cycles import SPECS, PHASES, FPS, measure, example_pose, phase_frames, labels_for_frames

FORMAT = 'FocusPose3D/coach-1'
GOOD = '标准'
# The floors are conservative engineering tolerances, not clinical thresholds.
# short name, units, minimum half-width, relative half-width
METRICS = {
    'amplitude': ('动作幅度','°',12.,.14),
    'period': ('单次用时','秒',.15,.20),
    'split': ('前半程占比','%',10.,0.),
    'balance': ('左右峰值差','°',9.,0.),
    'sway': ('躯干侧倾变化','°',5.,0.),
    'incline': ('向镜头倾角变化','°',9.,0.),
    'return': ('还原时角度','°',10.,0.),
    'spread': ('双脚展开增量','躯干长',.18,.18),
    'arm': ('上臂抬角中位数','°',12.,.12),
}
ONE_SIDED = {'balance','sway'}
HINTS = {
    '深蹲': '对照最低点的双膝屈曲和还原位置，不要为了追角度强行下蹲。',
    '开合跳': '对照展开时双臂的位置，再看双脚是否同步打开。',
    '交替抬膝': '分别对照左右大腿抬到最高处的位置。',
    '行走': '逐侧回看摆腿时的屈膝幅度。',
    '跑步': '逐侧回看摆腿时的屈膝幅度。',
    '挥手': '对照挥动侧手肘打开和收回的幅度。',
    'balance': '分别回看左右侧峰值，先确认两侧关节都拍清，再对照示范调整。',
    'sway': '先确认镜头没有晃动，再对照肩线中心相对骨盆的左右移动。',
    'incline': '检查机位是否相同，再对照躯干向镜头方向的倾斜变化。',
    'return': '回看还原时的姿势，和示范的结束位置对齐后再开始下一次。',
    'arm': '对照示范挥动时上臂的位置。',
    'spread': '比较收拢和展开时的脚间距，按示范调整两脚移动范围。',
    'shape': '回放标记的阶段，比较到达峰值前后角度变化的顺序。',
}


def names(action):
    keys = ['amplitude','period','split','sway']
    keys += ['arm'] if action=='挥手' else ['balance']
    if action=='深蹲':
        keys += ['incline','return']
    if action=='开合跳':
        keys += ['spread','return']
    return keys


def metric_name(key, action):
    if key=='amplitude':
        return SPECS[action][3]
    if key=='split':
        return {'深蹲':'下蹲用时占比','开合跳':'展开用时占比','挥手':'屈肘用时占比'}.get(action,'右峰到左峰用时占比')
    return METRICS[key][0]


def _setting(out):
    return dict(mode='双目' if str(out.get('stereo_status',''))=='fused' else '单目',
                body_prior=round(float(out.get('body_prior',0)),4),
                blend=round(float(out.get('blend',0)),4), backend=str(out.get('backend','')))


def _compatible(ref, cur):
    return all(ref[k]==cur[k] for k in ('mode','body_prior','blend')) and (
        not ref['backend'] or not cur['backend'] or ref['backend']==cur['backend'])


def _center_width(samples, floors):
    center = np.median(samples,axis=0)
    mad = np.median(np.abs(samples-center),axis=0)
    return center,np.maximum(3.0*mad,floors)


def _vector(row, keys):
    return np.array([row['values'][k] for k in keys],float)


def _deviations(x, model):
    z = (x-np.asarray(model['center']))/model['tolerance']
    for j,k in enumerate(names(model['action'])):
        if k in ONE_SIDED:
            z[...,j] = np.maximum(z[...,j],0)
    return z


def _text(value, limit, *, empty=False):
    return isinstance(value,str) and (empty or bool(value.strip())) and len(value)<=limit and value.isprintable()


def validate(m):
    """Only a bounded JSON schema, not a pickle or a script, may be deployed."""
    def check(condition):
        if not condition:
            raise ValueError('示范模型格式无效，请用 coach_train.py 重新生成')
    def values(v, shape, low=-1e4, high=1e4):
        raw = np.asarray(v)
        check(raw.shape==shape and np.issubdtype(raw.dtype,np.number) and raw.dtype.kind!='b')
        ar = raw.astype(float)
        check(np.isfinite(ar).all() and ar.min()>=low and ar.max()<=high)
    try:
        check(isinstance(m,dict) and m['format']==FORMAT and m['action'] in SPECS)
        d = len(names(m['action']))
        check(_text(m['name'],64) and type(m['count']) is int and m['count']>=3)
        check(type(m['sources']) is int and 0<m['sources']<=m['count'])
        cfg = m['settings']
        check(cfg['mode'] in ('单目','双目') and _text(cfg['backend'],32,empty=True))
        values([cfg['body_prior'],cfg['blend']],(2,),0,1)
        values([m['view']],(1,),0,4)
        values(m['center'],(d,)); values(m['tolerance'],(d,),.001)
        values(m['curve'],(PHASES,)); values(m['band'],(PHASES,),.001)
        if 'stage_reference' in m:
            values(m['stage_reference']['center'],(4,3))
            values(m['stage_reference']['radius'],(4,3),.001)
        check(isinstance(m['patterns'],list) and len(m['patterns'])<=32)
        pattern_labels=[]
        for p in m['patterns']:
            check(isinstance(p,dict) and type(p['count']) is int and p['count']>=2)
            pattern_labels.append(p['label'])
            check(_text(p['label'],40) and p['label']!=GOOD and _text(p['tip'],180,empty=True))
            values(p['z'],(d,))
        check(len(pattern_labels)==len(set(pattern_labels)))
        check(len(m['ghost'])==PHASES)
        for frame in m['ghost']:
            check(len(frame)==17)
            for joint in frame:
                if joint is not None:
                    values(joint,(3,),-10,10)
        # Reject NaN and infinity anywhere, even in optional metadata.
        json.dumps(m,allow_nan=False)
    except (KeyError,TypeError,OverflowError,IndexError) as e:
        raise ValueError('示范模型字段缺失或类型错误') from e
    return m


def load(path):
    path = Path(path)
    if path.stat().st_size > 1024*1024:
        raise ValueError('示范模型文件过大，预期为本程序生成的 JSON')
    return validate(json.loads(path.read_text('utf-8-sig')))


def save(model,path):
    path = Path(path)
    if path.suffix.lower()!='.json':
        raise ValueError('请给示范模型使用 .json 扩展名')
    text = json.dumps(validate(model),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x',encoding='utf8') as f:
        f.write(text)


def fit(action, examples, name='', *, verbose=False):
    """Input iterator: (source identifier, prediction dict, label, tip).

    Human labels are clip-level, not inferred from class probabilities.
    Retain only cycle statistics and the aggregate phase skeleton.
    """
    if action not in SPECS:
        raise ValueError('请选择一种受支持的周期动作，不对站立做逐次纠正')
    def prepared():
        for source, result, label, tip in examples:
            rows, reason = measure(result, action)
            if not rows:
                raise ValueError(f'{source}：{reason}')
            if np.mean(labels_for_frames(result)==action) < .60:
                raise ValueError(f'{source}：「{action}」占比不足 60%，请剪成单一动作')
            yield source, result, rows, label, tip
    return fit_cycles(action, prepared(), name, verbose=verbose)


def fit_cycles(action, examples, name='', *, verbose=False, strict_patterns=True):
    """Train from (source, result, rows, label, tip); rows are already measured.

    Used by the public clip-level fit() and by dataset adapters whose labels are
    per repetition rather than per clip (for example CFRep). Only aggregate
    statistics are retained. strict_patterns=False keeps the reference and
    skips a deviation label that lacks a consistent, observable prototype.
    """
    if action not in SPECS:
        raise ValueError('请选择一种受支持的周期动作，不对站立做逐次纠正')
    keys = names(action)
    data = defaultdict(list)
    tips, seen, good_poses, settings = {}, set(), [], None
    views, sources, stage_samples = [], 0, []
    for source, result, rows, label, tip in examples:
        if source in seen:
            raise ValueError(f'训练文件重复：{source}')
        seen.add(source)
        if not _text(label,40) or not _text(tip,180,empty=True) or (label==GOOD and tip):
            raise ValueError('标签需 1–40 字，提示最多 180 字；标准示范无需提示')
        if tip and tips.get(label,tip)!=tip:
            raise ValueError(f'同一标签「{label}」对应多条不同的提示')
        if tip:
            tips[label] = tip
        cfg = _setting(result)
        if settings and not _compatible(settings,cfg):
            raise ValueError('示范的单双目、体型先验、融合参数及已知前端须一致')
        if settings is None or cfg['backend']:
            settings = cfg
        if not rows:
            raise ValueError(f'{source}：没有可用的完整周期')
        if label==GOOD:
            sources += 1
            good_poses.extend(example_pose(result,row) for row in rows)
            stage_samples.extend(stages.local_values(result,row,action) for row in rows)
        views.extend(row['view'] for row in rows)
        data[label].extend(rows)
        if verbose:
            print(f'{Path(source).name} · {label}：采用 {len(rows)} 个周期')
    good = data.pop(GOOD,[])
    if len(good)<3:
        raise ValueError(f'需要至少 3 个完整、清晰的标准周期，目前只有 {len(good)} 个')
    view = float(np.median([r['view'] for r in good]))
    if np.max(np.abs(np.asarray(views)-view))>.24:
        raise ValueError('训练样本肩宽投影差别过大，请按相近机位和体型分别建模')
    samples = np.stack([_vector(r,keys) for r in good])
    med = np.median(samples,axis=0)
    floors = [max(METRICS[k][2],abs(med[i])*METRICS[k][3]) for i,k in enumerate(keys)]
    if np.percentile(samples[:,0],90)-np.percentile(samples[:,0],10) > max(30., .55*med[0]):
        raise ValueError('标准示范的幅度不一致，请把不同目标分成多个标准')
    center,tol = _center_width(samples,floors)
    curve,band = _center_width(np.stack([r['curve'] for r in good]),max(13.,.17*med[0]))
    # Only retain aggregate joints supported by at least half the cycles.
    pose = np.stack(good_poses)
    valid = np.isfinite(pose).all(-1).mean(0)>=.5
    skeleton = np.ma.median(np.ma.masked_invalid(pose),axis=0).filled(0.)
    ghost = [[v.round(4).tolist() if ok else None for v,ok in zip(ps,mask)]
             for ps,mask in zip(skeleton.astype(float),valid)]
    model = dict(format=FORMAT, name=name or action+'示范', action=action, count=len(good), sources=sources,
                 settings=settings, view=round(view,4), center=center.round(5).tolist(),
                 tolerance=tol.round(5).tolist(), curve=curve.round(3).tolist(),
                 band=band.round(3).tolist(), ghost=ghost, patterns=[],stage_reference=stages.template(stage_samples))
    for label,rows in data.items():
        if len(rows)<2:
            raise ValueError(f'「{label}」至少需 2 个有效周期')
        z = _deviations(np.stack([_vector(r,keys) for r in rows]),model)
        proto = np.median(z,axis=0)
        main = np.argmax(abs(proto))
        if abs(proto[main])<1.15 or np.mean(z[:,main]*np.sign(proto[main])>1)<.65:
            if strict_patterns:
                raise ValueError(f'「{label}」与示范缺少一致且可观测的差异，不能可靠学习此标签')
            continue
        model['patterns'].append(dict(label=label,tip=tips.get(label,''),count=len(rows),z=proto.round(4).tolist()))
    return validate(model)


def _match(z,patterns):
    """Nearest signed error prototype, with distance, margin and direction rejection."""
    distances = []
    for p in patterns:
        proto = np.asarray(p['z'])
        j = np.argmax(abs(proto))
        if z[j]*np.sign(proto[j]) <= 1:
            continue
        distance = np.linalg.norm(z-proto)/max(1.,np.linalg.norm(proto))
        cosine = z@proto/max(.001,np.linalg.norm(z)*np.linalg.norm(proto))
        if cosine>.78 and distance<.72:
            distances.append((distance,p))
    distances.sort(key=lambda a:a[0])
    if not distances or (len(distances)>1 and distances[1][0]-distances[0][0]<.16):
        return None
    return distances[0][1]


def _hint(key, direction, action):
    if key=='period':
        return '下一次把节奏放慢，对齐示范的起止时间。' if direction<0 else '回看是否多了一段停顿，再尝试跟随示范节拍。'
    if key=='split':
        return '峰值出现较早，可放慢前半程。' if direction<0 else '峰值出现较晚，回看前半程和还原各用了多久。'
    return HINTS[action if key=='amplitude' else key]


def _describe(row,action,model):
    keys = names(action)
    x = _vector(row,keys)
    items = []
    for k,v in zip(keys,x):
        items.append(dict(key=k,name=metric_name(k,action),unit=METRICS[k][1],value=round(float(v),2)))
    out = {k:row[k] for k in ('start','peak','end','side')}
    out.update(action=action, metrics=items, coverage=round(row['coverage'],3),
               curve=row['curve'].round(2).tolist(), focus=row['peak'], grade='仅测量',
               label='', message='未载入同动作示范，仅显示测量结果。', tip='', phase='')
    if not model:
        return out
    if abs(model['view']-row['view'])>.24:
        out.update(grade='暂不比较',message='肩宽投影与示范相差较大，请核对机位、朝向与体型。')
        return out
    z = _deviations(x,model)
    for m,v,c,s,d in zip(items,x,model['center'],model['tolerance'],z):
        lo = 0 if m['key'] in ONE_SIDED else c-s
        if m['key'] not in ('incline','spread'):
            lo = max(0,lo)
        m.update(target=round(c,2),low=round(lo,2),high=round(c+s,2),delta=round(float(v-c),2),
                 flag='偏小' if d < -1 else '偏大' if d > 1 else '范围内')
    amp = z[0]
    out['degree'] = '幅度偏小' if amp < -1 else '幅度偏大' if amp>1 else '幅度接近'
    j = int(np.argmax(abs(z)))
    severity = abs(z[j])
    shape = (row['curve']-model['curve']) / model['band']
    # A single outlier is not a phase discrepancy: require 3 adjacent points.
    persistence = np.minimum.reduce([abs(shape[:-2]),abs(shape[1:-1]),abs(shape[2:])])
    q = int(np.argmax(persistence))+1
    mismatch = persistence[q-1]
    if mismatch>1:
        phase = '前半程' if q<8 else '峰值附近' if q<=12 else '后半程'
        out['phase'] = phase+'：'+SPECS[action][4]+('高于' if shape[q]>0 else '低于')+'示范范围'
        out['focus'] = int(round(phase_frames(row['start'],row['peak'],row['end'])[q]))
    if max(severity,mismatch)<=1:
        out.update(grade='接近示范',message='所测指标和主要运动轨迹在示范容差内。',tip='可保持本次幅度和节奏。')
        return out
    out['grade'] = '明显差异' if max(severity,mismatch)>=1.8 else '轻微差异'
    if severity<=1:
        out.update(message=out['phase'],tip=HINTS['shape'])
        return out
    key, unit = keys[j],items[j]['unit']
    delta = abs(items[j]['delta'])
    phrase = ('短' if z[j]<0 else '长') if key=='period' else ('小' if z[j]<0 else '大')
    if key=='split':
        unit = ' 个百分点'
    out.update(message=f"{items[j]['name']}比示范中位值{phrase} {delta:g}{unit}。", tip=_hint(key,z[j],action))
    if key=='return':
        out['focus'] = row['end']
    elif key=='sway':
        out['focus'] = int(row.get('sway_focus',row['peak']))
    elif key=='balance':
        vals=row['values']
        lower = '左' if vals.get('left',vals.get('right',0.)) < vals.get('right',vals.get('left',0.)) else '右'
        out['message'] += f'本次{lower}侧峰值较低。'
        out['tip'] = f'本次{lower}侧峰值较低，'+out['tip']
        out['focus'] = row['peak']
    elif key not in ('split','period'):
        out['focus'] = row['peak']
    pattern = _match(z,model['patterns'])
    if pattern:
        out.update(label=pattern['label'],tip=pattern['tip'] or out['tip'])
    return out


def review(result, standard=None, *, start=0.):
    if standard is not None:
        validate(standard)
    labels = [standard['action']] if standard else [a for a in SPECS if a in result['window_action']]
    report = dict(version=2,offset=float(start),standard=standard,rows=[],reason='',confidence='低',
                  phases={k:list(SPECS[k][5]) for k in labels},traces={k:SPECS[k][4] for k in labels})
    if standard and not _compatible(standard['settings'],_setting(result)):
        report['reason'] = '单双目、体型先验、融合参数或视频前端与示范不一致；请用相同设置重试。'
        return report
    for action in labels:
        rows,reason = measure(result,action)
        for row in rows:
            item = stages.annotate(result,row,action,standard,_describe(row,action,standard))
            item['view']=round(row['view'],4)
            report['rows'].append(item)
        if reason:
            report['reason'] = reason
    report['rows'].sort(key=lambda row:row['start'])
    if report['rows']:
        report['reason'] = ''
        report['confidence']=min((r['confidence'] for r in report['rows']),key=stages.LEVELS.index)
    elif not report['reason']:
        report['reason'] = '站立、未锁定、不确定或自定义动作不作周期纠正。'
    return report


def attach(result, standard=None, *, start=0.):
    report = review(result,standard,start=start)
    result['review_json'] = np.asarray(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    return report


def _safe_cell(x):
    if isinstance(x,str) and x.lstrip().startswith(('=','-','+','@')):
        return "'"+x
    return x


def write_reports(folder,report):
    folder=Path(folder)
    (folder/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    with (folder/'reps.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['序号','动作','侧别','起始秒','峰值秒','还原秒','复核秒','有效占比','幅度','对照结果','示例标签','主要差异','阶段差异','提示',
                    *[m[0]+' ('+m[1]+')' for m in METRICS.values()],'置信度','依据'])
        for i,row in enumerate(report['rows'],1):
            metrics={m['key']:m['value'] for m in row['metrics']}
            ts=[round(report['offset']+row[k]/FPS,4) for k in ('start','peak','end','focus')]
            values=[i,row['action'],row['side'],*ts,row['coverage'],row.get('degree',''),row['grade'],row['label'],row['message'],row['phase'],row['tip'],
                    *[metrics.get(k,'') for k in METRICS]]
            w.writerow(map(_safe_cell,values+[row.get('confidence',''),row.get('evidence','')]))
    with (folder/'stages.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['次数','动作','阶段','起始秒','结束秒(不含)','复核秒','用时秒','角度','置信度','依据','结果','差异','建议'])
        for i,r in enumerate(report['rows'],1):
            for s in r.get('stages',[]):
                ts=[round(report['offset']+k/FPS,4) for k in [s['start'],s['end']+1,s['focus']]]
                w.writerow(map(_safe_cell,[i,r['action'],s['name'],*ts,s['seconds'],s['angle_deg'],s['confidence'],s['evidence'],s['status'],s['message'],s['tip']]))
