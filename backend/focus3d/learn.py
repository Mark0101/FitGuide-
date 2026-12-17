"""Train custom clip-level action, score and deviation heads on a fixed 3D lifter.

No original images, identity labels or file paths are included in the NPZ.
See LEARN.md for sampling, evaluation and the definition of confidence.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .pipeline import predict, read_npz
import numpy as np
from . import biomech
from .student import dist2

HERE = Path(__file__).resolve().parent
UNKNOWN = '不确定'
VERSION = 'focus-clip-1'
MAX_CENTERS = 384


def _manifest(path):
    path = Path(path)
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        if not {'path','subject','action','split'} <= columns or len(columns)!=len(reader.fieldnames):
            raise ValueError('清单需要唯一的 path,subject,action,split 列，可选 score,fault,seed,source')
        rows = []
        owners, paths, digests = {},set(),set()
        for line,row in enumerate(reader,2):
            if None in row:
                raise ValueError(f'第 {line} 行列数错误')
            row = {k:(v or '').strip() for k,v in row.items()}
            split = row['split']
            if split not in ('train','test') or not all(row[k] for k in ('path','subject','action')):
                raise ValueError(f'第 {line} 行缺少路径、人员或动作，split 应为 train 或 test')
            for name in ['action','fault']:
                val = row.get(name,'')
                if val==UNKNOWN or len(val)>100 or any(ord(ch)<32 for ch in val):
                    raise ValueError(f'第 {line} 行 {name} 无效，保留“不确定”供系统拒识')
            for key in ['subject','source']:
                if row.get(key) and owners.setdefault((key,row[key].casefold()),split)!=split:
                    raise ValueError(f'第 {line} 行 {key} 跨越训练和测试集，存在数据泄漏')
            score = float(row['score']) if row.get('score') else None
            if score is not None and not 0<=score<=100:
                raise ValueError(f'第 {line} 行 score 应为 0–100 或留空')
            file = (path.parent/row['path']).resolve()
            if file in paths or not file.is_file():
                raise ValueError(f'第 {line} 行文件不存在或重复 {file.name}')
            paths.add(file)
            with file.open('rb') as g:
                digest = hashlib.sha256()
                for buf in iter(lambda:g.read(1<<20), b''):
                    digest.update(buf)
            if digest.digest() in digests:
                raise ValueError(f'第 {line} 行文件内容重复，请去重')
            digests.add(digest.digest())
            rows.append(dict(path=file,subject=row['subject'].casefold(),split=split,
                             action=row['action'],fault=row.get('fault') or None,score=score,
                             seed=int(row.get('seed') or 0),line=line))
    names = {r['action'] for r in rows if r['split']=='train'}
    if not names or not all(r['action'] in names for r in rows):
        raise ValueError('训练集必须包含全部待评价动作')
    return rows


def _read(path, base, backend, seed, people, body_prior,single_person=False):
    path = Path(path)
    if path.suffix.lower()=='.npz':
        d = read_npz(path,('xy','app','seed_idx','fps','backend','single_centered'))
        if not {'xy','app','seed_idx'} <= d.keys() or d['xy'].ndim!=5 or d['xy'].shape[1]!=1:
            raise ValueError(f'{path.name} 请提供单目 input.npz，含 xy、app、seed_idx')
    else:
        from coach_train import read_video
        if not 0<=seed<people<=10:
            raise ValueError('视频目标编号范围 0 至 people−1，人数最多 10')
        d=read_video(path,backend,seed,1 if single_person else people)
    if single_person:
        from single_subject import center_single
        d=center_single(d)
    result=predict(d,base,body_prior=body_prior)
    result['single_centered']=bool(d.get('single_centered',False))
    return result


def _unobserved(err):
    """Detector failures are abstentions, malformed input still stops training."""
    return str(err).startswith(('首帧目标至少需','无法估计躯干长度','首帧没有清晰可选的目标'))


def _sample(result):
    """Confidence-masked kinematics + three-part temporal contrast + excursions."""
    p = np.asarray(result['pose'],float)
    n = len(p)
    q = np.asarray(result['quality'],float).reshape(n)
    seen = np.asarray(result['observed'],bool)
    chosen = np.asarray(result['chosen']).reshape(n)
    if p.shape!=(n,17,3) or seen.shape!=(n,17) or not n or float(result.get('fps',20))!=20:
        raise ValueError('需要 20 Hz 的 COCO17 三维骨架')
    direct = (chosen>=0) & np.isfinite(p).all((1,2)) & np.isfinite(q)
    q = np.where(direct,np.clip(q,0,1),0)
    obs = seen & direct[:,None]
    visibility = float(obs[:,5:].mean())
    coverage = float(direct.mean())
    evidence = min(coverage,visibility, float(q[direct].mean()) if direct.any() else 0.)
    sig,w = biomech.signals(p,obs*q[:,None])
    x = None
    if (n>=12 and coverage>=.5 and visibility>=.32 and evidence>=.20 and biomech.enough_support(w)):
        z = biomech.describe(sig,w)
        mask = w > .05
        extra = []
        # Keep movement order. Mean-impute a missing phase only after fitting the training scaler.
        for ids in np.array_split(np.arange(n),3):
            count = mask[ids].sum(0)
            mean = biomech._average(sig[ids],w[ids])
            extra.append(np.where(count>=2,.55*(mean-z[:24]),np.nan))
        excursion = np.full((2,24),np.nan)
        for j,valid in enumerate(mask.T):
            if valid.sum()>=4:
                excursion[:,j]=np.quantile(sig[valid,j],[.1,.9])
        # Anatomical left/right differences matter to quality even if class is unchanged.
        asym = np.abs(sig[:,:8:2]-sig[:,1:8:2])
        joint = np.minimum(w[:,:8:2],w[:,1:8:2])
        diff = np.where((joint>.05).sum(0)>=3,biomech._average(asym,joint),np.nan)
        x = np.concatenate([z,*extra,(excursion[1]-excursion[0]),diff,
                            [.18*np.log(n/20)]]).astype(float)
    return dict(x=x,coverage=coverage,evidence=evidence,visible=visibility,
                backend=str(result.get('backend','')),prior=float(result.get('body_prior',0.)),
                single=bool(result.get('single_centered',False)),
                blended=bool(float(result.get('blend',0.)) or 'stereo_chosen' in result))


def _fit_head(x,y,subject,regression=False,width=1.):
    """Class/person reweighting, deterministic Nyström kernel ridge regression."""
    n = len(x)
    if regression:
        target = y.astype(float)[:,None]
        labels = np.array([],str)
        code = np.zeros(n,int)
    else:
        labels,code = np.unique(y.astype(str),return_inverse=True)
        target = np.eye(len(labels))[code]
    pair = list(zip(code,subject))
    counts = Counter(pair)
    groups = Counter(k for k,_ in counts)
    wt = np.array([1/(groups[k]*counts[k,u]) for k,u in pair])
    wt /= wt.sum()
    valid = np.isfinite(x)
    denom = (valid*wt[:,None]).sum(0).clip(1e-8)
    mu = (np.where(valid,x,0)*wt[:,None]).sum(0)/denom
    raw = np.where(valid,x-mu,0)
    sd = np.maximum(np.sqrt((raw**2*wt[:,None]).sum(0)/denom),.11)
    data = np.clip(raw/sd,-6,6)
    # Prefer a balanced set of exemplars, while retaining every row in the normal equations.
    if n>MAX_CENTERS:
        rng = np.random.default_rng(3612)
        first = np.array([rng.choice(np.flatnonzero(code==k)) for k in sorted(groups)])
        if len(first)>MAX_CENTERS:
            raise ValueError(f'单个分类头最多支持 {MAX_CENTERS} 种标签')
        weights = wt.copy()
        weights[first] = 0
        rest = rng.choice(n,MAX_CENTERS-len(first),replace=False,p=weights/weights.sum())
        centers = data[np.r_[first,rest]]
    else:
        centers = data
    cc = dist2(centers,centers)
    spread = float(np.median(cc[cc>1e-5])) if np.any(cc>1e-5) else .0
    base = max(7.,spread)
    radius = base*width
    gram = np.exp(-cc/radius)
    z = np.exp(-dist2(data,centers)/radius)
    bias = wt@target
    ridge = .12/max(3.,np.sqrt(n*3))
    mat = z.T@(wt[:,None]*z) + ridge*gram + 1e-6*np.eye(len(centers))
    coef = np.linalg.solve(mat,z.T@(wt[:,None]*(target-bias)))
    return dict(labels=labels,mu=mu,sd=sd,centers=centers,coef=coef,bias=bias,
                radius=radius,base=base,subject_count=len(set(subject)),n=n,
                label_people=np.array([len(set(subject[code==k])) for k in range(len(labels))],int))


def _run_head(x,h):
    a = np.clip(np.where(np.isfinite(x),x-h['mu'],0.)/h['sd'],-6,6)
    d = dist2(np.atleast_2d(a),h['centers'])
    sim = np.exp(-d/h['radius'])
    raw = sim@h['coef']+h['bias']
    if len(h['labels']):
        raw = np.exp(5.*(raw-raw.max(1,keepdims=True)))
        raw /= raw.sum(1,keepdims=True)
    return raw, np.exp(-d.min(1)/h['base'])


def _head(rows,field):
    rows = [r for r in rows if r.get(field) is not None]
    reg = field=='score'
    if field=='fault' and len({r[field] for r in rows})<2:
        return None
    if reg and (len(rows)<4 or len({r[field] for r in rows})<2):
        return None
    x = np.stack([r['x'] for r in rows])
    y = np.asarray([r[field] for r in rows])
    group = np.asarray([r['subject'] for r in rows])
    # Only training subjects take part in kernel scale selection.
    people = np.unique(group)
    trials = []
    if len(people)>=3 and (reg or len(np.unique(y))>1):
        for width in (.5,1.5):
            errors = []
            for people_val in np.array_split(people,min(4,len(people))):
                val = np.isin(group,people_val)
                if not reg and set(y[val])-set(y[~val]):
                    continue
                h = _fit_head(x[~val],y[~val],group[~val],reg,width)
                raw,_ = _run_head(x[val],h)
                if reg:
                    err = np.abs(raw[:,0]-y[val])
                else:
                    err = ((raw-(y[val,None]==h['labels']))**2).sum(1)
                errors.extend(float(np.mean(err[group[val]==g])) for g in people_val)
            if len(errors)==len(people):
                trials.append((float(np.mean(errors)),width))
    err,width = min(trials) if trials else (-1.,1.)
    h = _fit_head(x,y,group,reg,width)
    h.update(cv_error=err,multiplier=width)
    return h


def _unpack(model,key):
    key += '_'
    return {k[len(key):]:v for k,v in model.items() if k.startswith(key)}


def _class(x,h,evidence):
    raw,aff = _run_head(x,h)
    prob = raw[0]
    j = int(prob.argmax())
    margin = float(prob[j]-np.partition(prob,-2)[-2]) if len(prob)>1 else 1.
    label = str(h['labels'][j])
    reasons = []
    if aff[0]<.105:
        reasons.append('偏离训练样本')
    if margin<.09 or prob[j]<min(.50,2./len(prob)):
        reasons.append('类别差距不足')
    level = '低'
    people = h.get('label_people')
    enough_people = people is not None and j < len(people) and people[j] >= 3
    cv_error = float(h.get('cv_error', -1.))
    if not reasons and evidence>=.51 and margin>.22 and aff[0]>.19:
        level='中'
        if (len(prob)>1 and evidence>=.75 and margin>.56 and aff[0]>.4 and
                enough_people and 0<=cv_error<.24):
            level='高'
    return (None if reasons else label),level,dict(zip(map(str,h['labels']),map(float,prob))),reasons


def _infer(s,m):
    x,e = s['x'],s['evidence']
    out = dict(action=UNKNOWN,confidence='低',reason='',coverage=s['coverage'],
               score=None,score_confidence=None,fault=None,fault_confidence=None,probabilities={})
    if x is None:
        out['reason']=s.get('error','帧数、稳定跟踪或有效关节观测不足')
        return out
    mismatch = (len(m['backends']) and s['backend'] not in m['backends'])
    if mismatch or abs(s['prior']-float(m['prior']))>1e-5 or s['blended'] or s['single']!=bool(m.get('single_person',False)):
        out['reason']='单人模式、检测器、体型先验或视角融合与训练配置不一致'
        return out
    head = _unpack(m,'act')
    label,confidence,probs,reasons = _class(x,head,e)
    out.update(confidence=confidence,probabilities=probs)
    if label is not None:
        out['action']=label
        j = list(head['labels']).index(label)
        reg,fault = _unpack(m,'score'+str(j)),_unpack(m,'fault'+str(j))
        if len(probs)==1:
            reasons.append('单类模式，只检验与目标样本的相似性')
        if confidence=='低' or s['visible']<.55:
            reasons.append('证据偏弱，暂不提供质量判断')
        else:
            if reg:
                raw,a = _run_head(x,reg)
                if a[0]>.16:
                    out['score']=round(float(np.clip(raw[0,0],0,100)),1)
                    out['score_confidence']='高' if (confidence=='高' and a[0]>.40 and
                        0<=reg['cv_error']<=8 and reg['n']>=12) else '中' if a[0]>.27 else '低'
                else:
                    reasons.append('超出评分示例范围')
            if fault:
                tag,level,_,why = _class(x,fault,e)
                if tag is not None:
                    out['fault']=tag
                    out['fault_confidence']=confidence if level=='高' else level
                else:
                    reasons.append('偏差类型证据不足')
    out['reason']='，'.join(reasons)
    return out


def infer(result, model):
    """One labelled action per clip. Returns a JSON-safe prediction."""
    return _infer(_sample(result),model)


def load_model(path):
    m = read_npz(path)
    if str(m.get('version',''))!=VERSION or 'act_labels' not in m:
        raise ValueError('需要由 learn.py 生成的独立动作模型')
    # Older demo weights may predate these calibration fields; keep them usable
    # with conservative confidence (high confidence requires >=3 people/label).
    if 'act_label_people' not in m:
        m['act_label_people'] = np.zeros(len(m['act_labels']),int)
    if 'act_cv_error' not in m:
        m['act_cv_error'] = np.asarray(-1.)
    if 'act_multiplier' not in m:
        m['act_multiplier'] = np.asarray(1.)
    return m


def _metrics(items):
    n = len(items)
    if not n:
        return None
    present = [r for r in items if r['prediction']['action']!=UNKNOWN]
    correct = sum(r['prediction']['action']==r['action'] for r in present)
    f1 = []
    per_class = {}
    for name in sorted(set(r['action'] for r in items)):
        tp = sum(r['prediction']['action']==r['action']==name for r in items)
        true = sum(r['action']==name for r in items)
        guess = sum(r['prediction']['action']==name for r in items)
        f1.append(2*tp/(true+guess))
        per_class[name]=dict(count=true,correct=tp,recall=tp/true,f1=f1[-1])
    scored = [r for r in items if r['score'] is not None]
    scored_both = [r for r in scored if r['prediction']['score'] is not None and
                   r['prediction']['action']==r['action']]
    err = np.asarray([r['prediction']['score']-r['score'] for r in scored_both])
    faults = [r for r in items if r['fault'] is not None]
    hit = sum(r['prediction']['fault']==r['fault'] and r['prediction']['action']==r['action'] for r in faults)
    return dict(count=n,correct=correct,accuracy=correct/n,coverage=len(present)/n,
                accepted_accuracy=correct/len(present) if present else None,
                macro_f1=float(np.mean(f1)),per_class=per_class,
                score_labels=len(scored),scored=len(err),score_coverage=len(err)/len(scored) if scored else None,
                score_wrong_action=sum(r['prediction']['score'] is not None and
                                       r['prediction']['action']!=r['action'] for r in scored),
                mae=float(np.mean(abs(err))) if len(err) else None,
                rmse=float(np.sqrt(np.mean(err**2))) if len(err) else None,
                fault_labels=len(faults),fault_accuracy=hit/len(faults) if faults else None,
                fault_coverage=sum(r['prediction']['fault'] is not None for r in faults)/len(faults) if faults else None)


def train_csv(path, *, model=HERE/'focus.npz', backend='mediapipe', people=6, body_prior=0., single_person=False, verbose=False):
    rows = _manifest(path)
    base = read_npz(model)
    for row in rows:
        if verbose:
            print('处理清单行',row['line'],row['path'].name,flush=True)
        try:
            result = _read(row['path'],base,backend,row['seed'],people,body_prior,single_person)
            row.update(_sample(result))
        except (ValueError,KeyError,IndexError) as e:
            if _unobserved(e):
                row.update(x=None,coverage=0.,evidence=0.,error=str(e))
            else:
                raise ValueError(f"清单第 {row['line']} 行，{e}") from e
    train = [r for r in rows if r['split']=='train']
    keep = [r for r in train if r['x'] is not None]
    if not keep or set(r['action'] for r in keep)!=set(r['action'] for r in train):
        raise ValueError('某个训练类别缺少有效观测，请检查训练片段')
    if len({r['single'] for r in keep})>1:
        raise ValueError('已居中单人和普通训练数据请分开使用')
    m = dict(version=np.asarray(VERSION),prior=np.asarray(body_prior),single_person=np.asarray(keep[0]['single']),
             backends=np.asarray(sorted(set(r['backend'] for r in keep if r['backend'])),str))
    report = dict(train_clips=len(train),usable=len(keep),train_people=len({r['subject'] for r in train}),
                  excluded_train_lines=[r['line'] for r in train if r['x'] is None],heads={},warnings=[])
    if len(m['backends'])>1:
        report['warnings'].append('训练使用多个检测器，请按前端分别检查留出表现')
    def add(key,h):
        if h is None:
            return
        m.update({key+'_'+k:np.asarray(v) for k,v in h.items()})
        report['heads'][key] = dict(samples=int(h['n']),labels=h['labels'].tolist(),
            subjects=int(h['subject_count']),width=h['multiplier'],
            train_group_cv_loss=h['cv_error'] if h['cv_error']>=0 else None)
    add('act',_head(keep,'action'))
    for j,name in enumerate(m['act_labels']):
        group = [r for r in keep if r['action']==name]
        add('score'+str(j),_head(group,'score'))
        add('fault'+str(j),_head(group,'fault'))
        for kind in ['score','fault']:
            if kind+str(j) not in report['heads'] and any(r[kind] is not None for r in group):
                report['warnings'].append(f'{name} 的 {kind} 标注不足或缺乏变化，已停用该输出')
    test = [r for r in rows if r['split']=='test']
    report['test_people']=len({r['subject'] for r in test})
    report['samples'] = [dict(line=r['line'],action=r['action'],score=r['score'],fault=r['fault'],
                               prediction=_infer(r,m)) for r in test]
    report['test']=_metrics(report['samples'])
    if not test:
        report['warnings'].append('没有独立测试数据，不报告识别率或评分误差')
    elif report['test_people']==1:
        report['warnings'].append('测试集只有一个人员编号，无法反映跨人群泛化')
    report['by_subject']=[_metrics([s for s,r in zip(report['samples'],test) if r['subject']==person])
                          for person in sorted({r['subject'] for r in test})]
    return m,report


def demo(folder):
    """Write a small synthetic dataset with known, arbitrary rubric scores."""
    from coach_demo import simulate, BASE, SHORT
    from pipeline import mono
    from synthetic import make_scene
    folder.mkdir(parents=True,exist_ok=False)
    manifest = folder/'samples.csv'
    with manifest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['path','subject','action','split','score','fault'])
        for i in range(6):
            group = 'train' if i<4 else 'test'
            for j,(motion,score,fault) in enumerate([(BASE,90,'示例标准'),(SHORT,55,'示例幅度偏小'),(None,'','')]):
                p = folder/f's{i}_{j}.npz'
                d = simulate(80000+3*i+j,[motion]*2) if motion else mono(make_scene(91000+i,4))
                np.savez_compressed(p,**d)
                w.writerow([p.name,f'sim{i}','自设屈伸' if motion else '自设跳跃',group,score,fault])
    return manifest


def main():
    p=argparse.ArgumentParser(description='自定义动作分类、条件质量评分与偏差识别')
    sub=p.add_subparsers(dest='op',required=True)
    for command in ['train','predict','demo']:
        q=sub.add_parser(command)
        q.add_argument('input',type=Path)
        if command=='demo':
            continue
        q.add_argument('--model',type=Path,default=HERE/'focus.npz',help='骨架底座')
        from video_to_npz import BACKENDS
        q.add_argument('--backend',choices=BACKENDS,default='mediapipe')
        q.add_argument('--single-person',action='store_true',help='只适用于确定始终单人的视频或 K=1 的 NPZ')
        q.add_argument('--people',type=int,default=6)
        if command=='train':
            q.add_argument('--out',type=Path,required=True)
            q.add_argument('--report',type=Path)
            q.add_argument('--body-prior',type=float,default=0.)
        else:
            q.add_argument('--learned',type=Path,required=True)
            q.add_argument('--seed',type=int,default=0)
    a=p.parse_args()
    try:
        if a.op=='predict':
            m=load_model(a.learned)
            r=_read(a.input,read_npz(a.model),a.backend,a.seed,a.people,float(m['prior']),a.single_person)
            print(json.dumps(infer(r,m),ensure_ascii=False,indent=2,allow_nan=False))
            return
        if a.op=='demo':
            a.input=demo(a.input)
            a.model,a.backend,a.people,a.body_prior=HERE/'focus.npz','mediapipe',6,0.
            a.single_person=False
            a.out,a.report=a.input.parent/'learned.npz',None
        report=a.report or a.out.with_suffix('.json')
        if a.out.suffix!='.npz' or report.suffix!='.json' or a.out.exists() or report.exists():
            raise ValueError('请指定尚不存在的 .npz 权重文件和 .json 测试报告')
        model,details=train_csv(a.input,model=a.model,backend=a.backend,people=a.people,
                                body_prior=a.body_prior,single_person=a.single_person,verbose=True)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        report.parent.mkdir(parents=True,exist_ok=True)
        text=json.dumps(details,ensure_ascii=False,indent=2,allow_nan=False)
        with a.out.open('xb') as f:
            np.savez_compressed(f,**model)
        with report.open('x',encoding='utf8') as f:
            f.write(text)
        print('已保存',a.out,report)
        print('留出测试',details['test'] or '没有独立测试样本')
        for warning in details['warnings']:
            print('提示',warning)
    except (OSError,ValueError,ImportError,KeyError,RuntimeError,IndexError) as e:
        p.error(str(e))


if __name__=='__main__':
    main()
