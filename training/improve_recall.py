"""Controlled recall experiments on existing data; no test media or pose extraction."""
import argparse
import copy
import hashlib
import html
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torchvision.transforms import ColorJitter
from torch.utils.data import DataLoader, Dataset

from . import train_rgb_quality as old
from .pose_features import cache_name, _angle
from .improve_pose import bounded_fill

OUT = Path('reports/recall_v2')
MODELS = Path('models/recall_v2')
SCORE_KIND = 'negative_log_complement_v1'


def supported_pose(row):
    cached = Path('data/processed/pose_v2')/cache_name(row.sample_id)
    if not cached.exists():
        return False
    with np.load(cached) as z:
        return bool(dict(zip(z['quality_codes'].tolist(),z['quality_values'])).get('Knees',0.) >= .45)


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def isolate(frame, hashes):
    df = frame.copy(); parent = {g:g for g in df.source_group.unique()}
    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]; g = parent[g]
        return g
    by_hash = {}
    for group, content in hashes:
        if content in by_hash:
            parent[find(group)] = find(by_hash[content])
        by_hash[content] = group
    df['content_group'] = df.source_group.map(find)
    priority = {'fit':0, 'development':1, 'calibration':2, 'validation':3}
    winner = df.groupby('content_group').partition.agg(lambda s:max(s, key=priority.get))
    df['included'] = df.partition.eq(df.content_group.map(winner))
    canonical = df[df.included].groupby('content_group').source_group.min()
    df['included'] &= df.source_group.eq(df.content_group.map(canonical))
    return df


def prepare():
    path = OUT/'partitions.csv'
    if path.exists():
        return pd.read_csv(path)
    df = pd.read_csv('reports/rgb_quality_v1/partitions.csv')
    assert not df.split.eq('test').any()
    hashes = []; seen = set()
    for i, r in enumerate(df.itertuples()):
        paths = [old.ROOT/r.source_path]
        if r.error_code == 'SS':
            clip = r.sample_id.split(':')[-1].rsplit('_', 1)[0]
            paths.append(old.ROOT/f'Squat/Labeled_Dataset/media/videos/{clip}.mp4')
        for source in paths:
            key = (r.source_group, str(source))
            if key in seen:
                continue
            seen.add(key); hashes.append((r.source_group, r.exercise+':'+digest(source)))
        if i%2000 == 0:
            print('hash audit', i, len(df), flush=True)
    clean = isolate(df, hashes)
    clean.to_csv(path, index=False)
    write_json(OUT/'duplicate_audit.json', dict(hashes_checked=len(hashes), excluded_samples=int((~clean.included).sum()), excluded_sources=sorted(clean.loc[~clean.included, 'source_group'].unique()), policy='validation > calibration > development > fit; entire lower-priority source excluded', test_media_used=False))
    return clean


def choose_cut(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    best = None
    for cut in np.unique(scores):
        pred = scores >= cut; tp = int((pred & (y == 1)).sum())
        if pred.sum() >= 10 and tp/pred.sum() >= .85:
            rank = (tp/max(1, y.sum()), float(cut))
            if best is None or rank > best:
                best = rank
    return None if best is None else best[1]


def rank(y, scores):
    cut = choose_cut(y, scores)
    recall = 0. if cut is None else float(((scores >= cut) & (np.asarray(y) == 1)).sum()/np.sum(y))
    return recall, float(average_precision_score(y, scores))


def complement(logits):
    return torch.sigmoid(-logits.double()).cpu().numpy()


def score_complement(q):
    return -np.log(np.clip(q, np.finfo(float).tiny, 1.))


def pool_complement(q):
    return old.temporal_score(score_complement(q))


def pose_summary(row):
    path = Path('data/processed/pose_v2')/cache_name(row.sample_id)
    if not path.exists():
        return np.full(54,np.nan,dtype=np.float32)
    with np.load(path) as z:
        values = dict(zip(z['summary_names'].tolist(), z['summary']))
        coverage = dict(zip(z['quality_codes'].tolist(), z['quality_values'])).get(row.error_code, 0.)
    features = []
    for joint in ['elbow', 'knee', 'hip', 'shoulder']:
        for stat in ['mean', 'std', 'min', 'max', 'q25', 'q75']:
            a, b = (values[f'{side}_{joint}_angle_{stat}'] for side in ['left', 'right'])
            finite = [x for x in [a, b] if np.isfinite(x)]
            features.extend([float(np.mean(finite)) if finite else np.nan, abs(a-b)])
    features.extend(values['trunk_inclination_'+s] for s in ['mean', 'std', 'min', 'max', 'q25', 'q75'])
    return np.asarray(features if coverage >= .45 else [np.nan]*54, dtype=np.float32)


def pose_sequence(row):
    with np.load(Path('data/processed/pose_v3')/cache_name(row.sample_id)) as z:
        t = z['times']; xy = z['pixels'].astype(float); v = z['visibility']
        xy[(v < .5) | ~np.isfinite(xy).all(2)] = np.nan
    features = []
    for shoulder, hip, knee, ankle in [(11,23,25,27), (12,24,26,28)]:
        scale = np.linalg.norm(xy[:, shoulder]-xy[:, hip], axis=1)
        scale[scale < 1e-6] = np.nan
        angle = _angle(xy, hip, knee, ankle)/180
        relation = (xy[:, knee]-xy[:, hip])/scale[:, None]
        base = bounded_fill(np.column_stack([angle, relation]), t)
        velocity = np.full_like(base, np.nan)
        velocity[1:] = np.diff(base, axis=0)/np.diff(t)[:, None]
        features.extend([base, velocity])
    x = np.column_stack(features)
    # Interpolation only across nearby observed samples; missing edges stay missing.
    grid = np.arange(0, t[-1]+1e-8, 1/8)
    result = np.full((len(grid), x.shape[1]), np.nan)
    for i, u in enumerate(grid):
        right = np.searchsorted(t, u)
        if right < len(t) and abs(t[right]-u) < 1e-6:
            result[i] = x[right]
        elif 0 < right < len(t) and t[right]-t[right-1] <= .2+1e-8:
            a = (u-t[right-1])/(t[right]-t[right-1])
            result[i] = x[right-1]*(1-a)+x[right]*a
    return grid, result.astype('float32')


class Data(Dataset):
    def __init__(self, frame, code, recipe, training=False, normalizer=None):
        self.rows = list(frame.itertuples(index=False)); self.code = code; self.recipe = recipe; self.training = training
        self.items = []; self.videos = []; self.extra = []; self.supported = []
        labels = json.loads((old.ROOT/'OHP/Labeled_Dataset/Labels/error_knees.json').read_text(encoding='utf-8-sig')) if code == 'Knees' else None
        self.jitter = ColorJitter(brightness=.1, contrast=.1, saturation=.1)
        for i, row in enumerate(self.rows):
            if code != 'Knees':
                self.items.append((i, 0)); self.extra.append(pose_summary(row)); self.supported.append(True); continue
            t, x = pose_sequence(row); y, mask = old.frame_targets(t, labels[row.sample_id.split(':')[-1]], row.label)
            supported = supported_pose(row)
            self.supported.append(bool(supported))
            if training and not supported:
                mask[:] = False
            self.videos.append((x, t, y, mask))
            for start in range(0, max(1, len(t)-8), 8):
                if not training or mask[start:start+16].any():
                    self.items.append((i, start))
        raw = np.concatenate([v[0] for v,ok in zip(self.videos,self.supported) if ok]) if code == 'Knees' else np.asarray(self.extra)
        if normalizer is None:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                mean = np.nanmean(raw, axis=0); std = np.nanstd(raw, axis=0)
            self.normalizer = (np.nan_to_num(mean), np.where(np.isfinite(std)&(std > 1e-5), std, 1))
        else:
            self.normalizer = normalizer
        self.dim = raw.shape[1]*2

    def normalized(self, x):
        mean, std = self.normalizer; valid = np.isfinite(x)
        return np.concatenate([np.where(valid, np.clip((x-mean)/std, -10, 10), 0), valid.astype(float)], axis=-1).astype('float32')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, start = self.items[k]; row = self.rows[i]
        if self.code != 'Knees':
            f = cv2.imread(str(old.ROOT/row.source_path))
            if f is None:
                raise ValueError('Image decode failed '+row.sample_id)
            x = torch.from_numpy(old.resized_rgb(f)).permute(2,0,1).float()/255
            if self.training:
                x = self.jitter(x)
                if torch.rand(()) < .5:
                    x = x.flip(-1)
            x = (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
            extra = torch.from_numpy(self.normalized(self.extra[i]))
            return x, extra, torch.tensor(float(row.label)), torch.tensor(True), i, start
        x, t, y, known = self.videos[i]; ids = np.minimum(np.arange(start, start+16), len(t)-1)
        mask = known[ids] & (np.arange(start, start+16) < len(t))
        return torch.from_numpy(self.normalized(x[ids])), torch.zeros(1), torch.tensor(y[ids]), torch.tensor(mask), i, start


class Model(torch.nn.Module):
    def __init__(self, code, recipe, dim):
        super().__init__(); self.temporal = code == 'Knees'
        if self.temporal:
            self.head = torch.nn.Sequential(torch.nn.Conv1d(dim,128,3,padding=1),torch.nn.ReLU(),torch.nn.Dropout(.3),torch.nn.Conv1d(128,128,3,padding=1),torch.nn.ReLU(),torch.nn.Conv1d(128,1,1))
        else:
            self.rgb = old.RGBQuality(); self.rgb.head = torch.nn.Identity()
            self.pose = torch.nn.Sequential(torch.nn.Linear(dim,64),torch.nn.ReLU()) if recipe == 'B' else None
            self.head = torch.nn.Sequential(torch.nn.Dropout(.3),torch.nn.Linear(576 if self.pose else 512,1))

    def train(self, mode=True):
        super().train(mode)
        if not self.temporal:
            self.rgb.train(mode)
        return self

    def forward(self, x, extra):
        if self.temporal:
            return self.head(x.transpose(1,2)).squeeze(1)
        f = self.rgb.encoder(x)
        if self.pose is not None:
            p = self.pose(extra) * extra[:,extra.shape[1]//2:].any(1,keepdim=True)
            f = torch.cat([f,p], dim=1)
        return self.head(f).squeeze(1)


def predict(model, data, device, legacy=False):
    model.eval(); temporal = data.code == 'Knees'
    sums = [np.zeros(len(v[1])) for v in data.videos] if temporal else np.zeros(len(data.rows))
    counts = [np.zeros_like(s) for s in sums] if temporal else np.zeros_like(sums)
    with torch.inference_mode():
        for x, extra, _, _, ids, starts in DataLoader(data, batch_size=(4 if legacy else 16) if temporal else 32):
            z = model(x.to(device)) if legacy else model(x.to(device), extra.to(device))
            q = complement(z)
            for value, i, start in zip(q, ids.tolist(), starts.tolist()):
                if temporal:
                    n = min(16, len(sums[i])-start); sums[i][start:start+n] += value[:n]; counts[i][start:start+n] += 1
                else:
                    sums[i] += value; counts[i] += 1
    if temporal:
        if any((c == 0).any() for c in counts):
            raise ValueError('Uncovered frame')
        result = np.array([pool_complement(s/c) for s,c in zip(sums,counts)])
        if not legacy:
            result[~np.asarray(data.supported)] = -1.
        return result
    return score_complement(sums/counts)


def report_metrics(data, scores, cut):
    y = np.asarray([r.label for r in data.rows]); m = old.metrics(y, scores, float('inf') if cut is None else cut)
    m.update(ap=float(average_precision_score(y, scores)), confidence_intervals=old.grouped_intervals(data.rows,scores,float('inf') if cut is None else cut))
    supported = np.asarray(getattr(data,'supported',[True]*len(y)))
    m['rejected_samples'] = int((~supported).sum())
    m['rejected_positive'] = int(((~supported)&(y == 1)).sum())
    if supported.any() and not supported.all():
        m['supported_only'] = old.metrics(y[supported],scores[supported],float('inf') if cut is None else cut)
    return m


def fit(df, code, recipe, seed, smoke=False):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    rows = df[(df.error_code == code) & df.included].copy(); parts = {}
    for name in ['fit','development','calibration','validation']:
        p = rows[rows.partition == name]
        if smoke:
            if code == 'Knees':
                p = p[[supported_pose(r) for r in p.itertuples(index=False)]]
            p = p.groupby('label', group_keys=False).head(2)
        parts[name] = Data(p,code,recipe,name == 'fit',None if name == 'fit' else parts['fit'].normalizer)
    train = parts['fit']; device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Model(code,recipe,train.dim).to(device)
    params = [{'params':[p for p in model.parameters() if p.requires_grad], 'lr':1e-3}] if model.temporal else [{'params':[p for p in model.rgb.encoder.parameters() if p.requires_grad], 'lr':1e-4},{'params':list(model.head.parameters())+(list(model.pose.parameters()) if model.pose else []),'lr':1e-3}]
    optimizer = torch.optim.AdamW(params, weight_decay=1e-3)
    known_labels = [r.label for r,ok in zip(train.rows,train.supported) if ok]
    if set(known_labels) != {0,1}:
        raise ValueError('Both supported training classes are required')
    pos = sum(known_labels)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(known_labels)-pos)/pos,device=device),reduction='none')
    weights = np.ones(len(train.rows))
    if model.temporal:
        for i, (_,_,_,mask) in enumerate(train.videos):
            weights[i] = 1/max(1,sum(int(mask[s:s+16].sum()) for j,s in train.items if j == i))
    best = (-1.,-1.); state = None; stale = 0; history = []
    key = f'{code}_{recipe}_{seed}'+('_smoke' if smoke else '')
    for epoch in range(2 if smoke else 20):
        model.train(); total = 0.; batches = 0
        for x, extra, y, mask, ids, _ in DataLoader(train,batch_size=16 if model.temporal else 32,shuffle=True):
            optimizer.zero_grad(); raw = criterion(model(x.to(device),extra.to(device)),y.to(device))
            if model.temporal:
                loss = (raw*mask.to(device)*torch.tensor(weights[ids.numpy()],dtype=raw.dtype,device=device)[:,None]).sum()/len(ids)
            else:
                loss = raw.mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
            total += float(loss.detach()); batches += 1
            if smoke and batches == 2:
                break
        scores = predict(model,parts['development'],device); devrank = rank([r.label for r in parts['development'].rows],scores)
        history.append(dict(epoch=epoch+1,loss=total/batches,development_recall_at_p85=devrank[0],development_ap=devrank[1]))
        print(key, history[-1], flush=True); write_json(OUT/f'{key}_history.json',history)
        if devrank > best:
            best = devrank; stale = 0; state = copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()})
        else:
            stale += 1
        if stale >= 5:
            break
    model.load_state_dict(state)
    cp = predict(model,parts['calibration'],device); cut = choose_cut([r.label for r in parts['calibration'].rows],cp)
    artifact = dict(state_dict=state,code=code,recipe=recipe,seed=seed,dim=train.dim,input_type='video' if code == 'Knees' else 'image',normalizer=[torch.tensor(x) for x in train.normalizer],score_kind=SCORE_KIND,threshold_score=cut,advice_enabled=False,smoke=smoke)
    path = MODELS/f'{key}.pt'; torch.save(artifact,path)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state_dict'])
    np.testing.assert_allclose(predict(model,parts['calibration'],device),cp,rtol=1e-6,atol=1e-6)
    report = dict(code=code,recipe=recipe,seed=seed,smoke=smoke,development_rank=list(best),threshold_score=cut,score_kind=SCORE_KIND,test_used=False,model=str(path))
    for name in ['development','calibration','validation']:
        data = parts[name]; scores = cp if name == 'calibration' else predict(model,data,device)
        report[name] = report_metrics(data,scores,cut)
        pred = scores >= (float('inf') if cut is None else cut); y = np.array([r.label for r in data.rows])
        pd.DataFrame(dict(sample_id=[r.sample_id for r in data.rows],source_path=[r.source_path for r in data.rows],source_group=[r.source_group for r in data.rows],label=y,decision_score=scores,input_supported=data.supported,prediction=pred,outcome=np.where(y == pred,'correct',np.where(pred,'false_positive','false_negative')))).to_csv(OUT/f'{key}_{name}.csv',index=False)
    v = report['validation']; report['target_met'] = bool(not smoke and cut is not None and v['precision'] >= .85 and v['recall'] >= .7)
    if not smoke:
        base = pd.read_csv(OUT/f'{code}_pose_baseline_predictions.csv')
        current = pd.read_csv(OUT/f'{key}_validation.csv').set_index('sample_id').loc[base.sample_id]
        report['common_with_pose_baseline'] = dict(samples=len(base),metrics=old.metrics(current.label,current.decision_score,float('inf') if cut is None else cut),ap=float(average_precision_score(current.label,current.decision_score)),note='Common validation IDs; RGB can use more fit samples, not a pure architecture ablation.')
    write_json(OUT/f'{key}_report.json',report); print('RESULT',key,v,flush=True)
    return report


def replay():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    records = []
    frame = pd.read_csv('reports/rgb_quality_v1/partitions.csv')
    for name in ['calibration','validation']:
        data = old.Samples(frame[(frame.error_code == 'Knees') & (frame.partition == name)],'Knees')
        # Adapter keeps the original RGB inputs and existing caches unchanged.
        class Adapter(Dataset):
            code = 'Knees'
            def __init__(self):
                self.rows = data.rows; self.videos = data.videos
            def __len__(self): return len(data)
            def __getitem__(self,i):
                x,y,m,j,s = data[i]; return x,torch.zeros(1),y,m,j,s
        model = old.RGBQuality(True,pretrained=False).to(device)
        model.load_state_dict(torch.load('models/rgb_quality_v1/Knees_42.pt',map_location='cpu',weights_only=True)['state_dict'])
        scores = predict(model,Adapter(),device,legacy=True)
        y = np.array([r.label for r in data.rows])
        if name == 'calibration': cut = choose_cut(y,scores)
        result = report_metrics(Adapter(),scores,cut); records.append(dict(partition=name,threshold_score=cut,metrics=result))
        pd.DataFrame(dict(sample_id=[r.sample_id for r in data.rows],label=y,decision_score=scores)).to_csv(OUT/f'Knees_numeric_replay_{name}.csv',index=False)
    write_json(OUT/'numeric_replay.json',dict(score_kind=SCORE_KIND,diagnostic_only=True,test_used=False,results=records))


def baseline(df, code):
    from .train_quality_candidates import data_for, estimator
    rows = df[(df.error_code == code) & df.included]
    frame, x = data_for(rows.exercise.iloc[0],code,rows)
    names = frame.sample_id.map(rows.set_index('sample_id').partition).to_numpy()
    model = estimator('extra_trees',42)
    model.fit(x[names == 'fit'],frame.loc[names == 'fit','label'])
    cp = model.predict_proba(x[names == 'calibration'])[:,1]
    cut = choose_cut(frame.loc[names == 'calibration','label'],cp)
    selected = frame[names == 'validation']; p = model.predict_proba(x[names == 'validation'])[:,1]
    dev = rows[rows.partition == 'development']
    dp = pd.Series(model.predict_proba(x[names == 'development'])[:,1],index=frame.loc[names == 'development','sample_id'])
    devrank = rank(dev.label.to_numpy(),dev.sample_id.map(dp).fillna(-1).to_numpy())
    pd.DataFrame(dict(sample_id=selected.sample_id,label=selected.label,probability=p)).to_csv(OUT/f'{code}_pose_baseline_predictions.csv',index=False)
    write_json(OUT/f'{code}_pose_baseline.json',dict(development_rank=list(devrank),threshold=cut,metrics=old.metrics(selected.label,p,float('inf') if cut is None else cut),ap=float(average_precision_score(selected.label,p)),accepted_validation_samples=len(selected),full_validation_samples=int(rows.partition.eq('validation').sum()),test_used=False))
    return list(devrank)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--prepare-only',action='store_true'); p.add_argument('--replay-only',action='store_true'); a = p.parse_args()
    torch.set_num_threads(4); OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    if a.replay_only: replay(); return
    df = prepare()
    if a.prepare_only: return
    all_reports = []
    catalog = []
    for code in ['SS','TorsoAngle','Knees']:
        base_rank = baseline(df,code) if not a.smoke else [-1.,-1.]
        candidates = [fit(df,code,recipe,42,a.smoke) for recipe in (['A','B'] if code != 'Knees' else ['pose_tcn'])]
        chosen = max(candidates,key=lambda r:r['development_rank'])
        repeats = [chosen]
        if not a.smoke:
            all_reports.extend(candidates)
            if chosen['development_rank'] > base_rank:
                for seed in [43,44]:
                    r = fit(df,code,chosen['recipe'],seed); all_reports.append(r); repeats.append(r)
        else:
            all_reports.extend(candidates)
        catalog.append(dict(code=code,recipe=chosen['recipe'],model=chosen['model'],seed=42,score_kind=SCORE_KIND,threshold_score=chosen['threshold_score'],qualified_seeds=sum(r['target_met'] for r in repeats),evaluated_seeds=len(repeats),advice_enabled=False,independently_validated=False))
        if not a.smoke:
            write_json(MODELS/'catalog.json',catalog)
            write_json(OUT/'summary.json',all_reports)
            if chosen['development_rank'] <= base_rank:
                cases = pd.read_csv(OUT/f"{code}_{chosen['recipe']}_42_development.csv")
                picked = pd.concat([cases[cases.outcome == kind].head(5) for kind in ['false_negative','false_positive']]).drop_duplicates('sample_id')
                if len(picked) < 10:
                    picked = pd.concat([picked,cases[~cases.sample_id.isin(picked.sample_id)].sample(min(10-len(picked),len(cases)-len(picked)),random_state=42)])
                picked = picked.sample(frac=1,random_state=42).reset_index(drop=True)
                picked.to_csv(OUT/f'{code}_review_key_private.csv',index=False)
                blind = picked[['sample_id','source_path']].copy(); blind['review_label'] = ''; blind['notes'] = ''
                blind.to_csv(OUT/f'{code}_blind_action_review.csv',index=False)
    write_json(OUT/('smoke_summary.json' if a.smoke else 'summary.json'),all_reports)
    lines = ['召回率改进实验：开发验证结果，非独立视频验收', '目标P≥85%、R≥70%；配置由开发集选择、阈值由校准集选择，测试媒体未读取。']
    for r in all_reports:
        v = r['validation']; lines.append(f"{r['code']} {r['recipe']} seed{r['seed']} smoke={r['smoke']} P={v['precision']:.3f} R={v['recall']:.3f} AP={v['ap']:.3f} 通过={r['target_met']}")
    text = '\n'.join(lines); (OUT/'report.html').write_text('<meta charset="utf-8"><pre>'+html.escape(text)+'</pre>',encoding='utf-8')


if __name__ == '__main__': main()
