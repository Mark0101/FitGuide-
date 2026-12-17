"""Stage-wise comparisons. Confidence measures evidence, not probability of correctness."""
import numpy as np
from .cycles import phase_frames, FPS, SPECS, ALTERNATE

STAGES = {'深蹲':('下蹲段','最低点','起身段','还原段'),
          '开合跳':('展开段','最大展开','收拢段','还原段'),
          '挥手':('屈肘段','屈肘峰值','伸肘段','还原段')}
LEVELS = ['低','中','高']


def intervals(row):
    """Partition actual frame indices using sustained 90% / 12% excursions."""
    a,p,b = (row[k] for k in ('start','peak','end'))
    curve = np.interp(np.arange(a,b+1),phase_frames(a,p,b),row['curve'])
    peak = curve[p-a]
    left = right = p
    while left>a+1 and curve[left-1-a] >= peak-.1*(peak-curve[0]):
        left -= 1
    while right<b-2 and curve[right+1-a] >= peak-.1*(peak-curve[-1]):
        right += 1
    restore = b
    while restore>right+2 and curve[restore-1-a] <= curve[-1]+.12*(peak-curve[-1]):
        restore -= 1
    return [(a,left-1),(left,right),(right+1,restore-1),(restore,b)]


def local_values(result,row,action):
    times = phase_frames(row['start'],row['peak'],row['end'])
    values = []
    for j,(lo,hi) in enumerate(intervals(row)):
        sl = slice(lo,hi+1)
        angle = np.interp(np.arange(lo,hi+1),times,row['curve'])
        lean = result['torso_deg'][sl,0]
        lean = lean[np.isfinite(lean)]
        sway = float(np.ptp(lean)) if len(lean)>1 else 0.
        center = [np.median(angle),angle.max(),np.median(angle),angle[-1]][j]
        values.append([(hi-lo+1)/FPS,center,sway])
    return np.asarray(values)


def template(samples):
    x=np.stack(samples)
    center=np.median(x,axis=0)
    mad=np.median(abs(x-center),axis=0)
    radius=np.maximum(3*mad, np.maximum(abs(center)*[.26,.14,0],[.12,11.,5.]))
    return dict(center=center.round(5).tolist(),radius=radius.round(5).tolist())


def evidence(result,row,action,lo,hi,model):
    ids = [5,6,11,12]
    if action=='挥手':
        s=0 if row['side']=='左' else 1
        ids.extend([7+s,9+s])
    else:
        ids.extend([13,14] if action=='交替抬膝' else [13,14,15,16])
        if action=='开合跳':
            ids.extend([7,8])
    sl = slice(lo,hi+1)
    q = np.nan_to_num(result['quality'][sl],nan=0.)
    locked = result['chosen'][sl,0]>=0
    obs = result['observed'][sl][:,ids] & locked[:,None]
    support = obs.all(1).mean()
    score = float(np.quantile(q,.2))
    sensor=float(np.mean(result['joint_score'][sl][:,ids])) if 'joint_score' in result else float(obs.mean())
    reason = []
    lvl=2
    if support<1 or score<.60 or sensor<.67:
        lvl=1
        reason.append('关键点有遮挡或跟踪质量波动')
    if support<.72 or score<.36 or sensor<.42 or not locked.all():
        lvl=0
        reason.append('阶段内直接观测不足')
    if model:
        if abs(model['view']-row['view'])>.24:
            lvl=0
            reason.append('机位差异过大')
        elif abs(model['view']-row['view'])>.16:
            lvl=min(1,lvl)
            reason.append('拍摄视角偏移')
        if model['sources']<2 or model['count']<6:
            lvl=min(lvl,1)
            reason.append('示范样本较少')
    if 'window_probs' in result and 'classes' in result and action in result['classes']:
        centers=np.asarray(result['start_frame'])+(min(len(result['pose']),48)-1)/2
        wi=int(np.argmin(abs(centers-(lo+hi)/2)))
        prob=float(result['window_probs'][wi,list(result['classes']).index(action)])
        if prob<.62:
            lvl=min(lvl,1)
            reason.append('类别分数接近')
    return dict(confidence=LEVELS[lvl],evidence='、'.join(reason) or '跟踪稳定，关键关节清晰',
                direct=round(float(support),3),track_q20=round(score,3),joint_support=round(sensor,3))


def annotate(result,row,action,model,out):
    labels=STAGES.get(action,('右侧过渡','左侧峰值','左侧过渡','右侧还原'))
    values=local_values(result,row,action)
    ref=model.get('stage_reference') if model else None
    stages=[]
    for i,(lo,hi) in enumerate(intervals(row)):
        ev=evidence(result,row,action,lo,hi,model)
        focus=[(lo+hi)//2,row['peak'],(lo+hi)//2,hi][i]
        item=dict(name=labels[i],start=lo,end=hi,focus=focus,seconds=round(values[i,0],3),
                  angle_deg=round(values[i,1],2),status='仅测量',message='未加载分段示范。',tip='',**ev)
        if ev['confidence']=='低' or out['grade']=='暂不比较':
            item.update(confidence='低',status='暂不判断',message=ev['evidence'],tip='请核对机位及遮挡后重拍。')
        elif model:
            if ref:
                c=np.asarray(ref['center'][i])
                t=np.asarray(ref['radius'][i])
            else:
                # Compatible with v3 references: compare only the measured phase curve.
                mapped=np.interp(np.arange(lo,hi+1),phase_frames(row['start'],row['peak'],row['end']),model['curve'])
                c=np.array([0.,[np.median(mapped),mapped.max(),np.median(mapped),mapped[-1]][i],0.])
                t=np.array([1e6,np.median(model['band']),1e6])
                item.update(confidence='中',evidence='旧版示范仅支持阶段角度比较')
            z=(values[i]-c)/t
            z[2]=max(z[2],0)
            j=int(np.argmax(abs(z)))
            key=['阶段用时',SPECS[action][4],'躯干侧倾变化'][j]
            unit=['秒','°','°'][j]
            delta=round(float(values[i,j]-c[j]),2)
            item.update(metric=key,unit=unit,delta=delta,target=round(float(c[j]),2))
            if abs(z[j])<=1:
                item.update(status='接近示范',message='观测指标在示范容差内。')
            else:
                direction=('长' if delta>0 else '短') if j==0 else ('大' if delta>0 else '小')
                cue=['对照示范回放这一段的起止节奏。',
                     ['对照前段的关节变化轨迹。','回看峰值时的动作幅度，按既定目标复核。',
                      '对照回程中段的关节角度。','回看结束姿势与起始姿势的差异。'][i],
                     '检查画面倾斜，再比较肩部相对骨盆的移动。'][j]
                item.update(status='差异',message=f'{key}比示范{direction} {abs(delta):g}{unit}。',tip=cue)
                if abs(z[j])<1.2:
                    item.update(confidence='中',evidence='偏差接近容差边界')
        stages.append(item)
    out['stages']=stages
    weakest=min(stages,key=lambda e:LEVELS.index(e['confidence']))
    out['confidence']=weakest['confidence']
    out['evidence']=weakest['evidence']
    if out['label'] and model:
        examples=next((p['count'] for p in model['patterns'] if p['label']==out['label']),0)
        if examples<5 and out['confidence']=='高':
            out.update(confidence='中',evidence='该偏差的训练周期较少')
    if out['confidence']=='低':
        out.pop('degree',None)
        out.update(grade='暂不比较',label='',message=out['evidence'],phase='',
                   tip='先复核视频清晰度，暂不依据本次调整动作。')
        for metric in out['metrics']:
            if 'flag' in metric:
                metric['flag']='暂不判断'
    return out

