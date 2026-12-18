import json, pathlib, numpy as np
from scipy import stats
R = pathlib.Path('results')

def load(name):
    p = R / f'{name}.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None

def seeds_of(names):
    out = []
    for n in names:
        d = load(n)
        if d:
            for r in d['per_seed']:
                out.append((n, r['seed'], r['test_auc'], r.get('nonfront', float('nan'))))
    return out

GROUPS = {
 'shallow_squat': {
   'base':  ['base6_shallow_squat', 'base_x_shallow_squat'],
   'aug':   ['aug_shallow_squat', 'aug_x_shallow_squat'],
   'cf':    ['cf_shallow_squat', 'cf_x_shallow_squat'],
   'angle': ['angle_shallow_squat'],
   'noface':['noface_shallow_squat'],
   'nftrain':['nftrain_shallow_squat'],
 },
 'forward_lean': {
   'base':  ['base6_forward_lean', 'base_x_forward_lean'],
   'aug':   ['aug_forward_lean', 'aug_x_forward_lean'],
   'cf':    [],
   'angle': ['angle_forward_lean', 'angle_x_forward_lean'],
   'noface':['noface_forward_lean'],
   'nftrain':['nftrain_forward_lean'],
 },
}

def boot_ci(a, n=10000, seed=0):
    rng = np.random.default_rng(seed); a = np.asarray(a, float)
    if len(a) < 2: return (float('nan'), float('nan'))
    bs = [rng.choice(a, len(a), replace=True).mean() for _ in range(n)]
    return tuple(np.percentile(bs, [2.5, 97.5]))

for task, groups in GROUPS.items():
    print('=' * 70)
    print(task)
    base = seeds_of(groups['base'])
    bvals = np.array([x[2] for x in base])
    for g, names in groups.items():
        if not names: continue
        rows = seeds_of(names)
        if not rows: continue
        v = np.array([x[2] for x in rows])
        nf = np.array([x[3] for x in rows])
        ci = boot_ci(v)
        line = f'  {g:8s} n={len(v):2d} mean={v.mean():.4f} sd={v.std(ddof=1) if len(v)>1 else 0:.4f} ci95=[{ci[0]:.3f},{ci[1]:.3f}] nf={np.nanmean(nf):.4f}'
        if g != 'base' and len(v) > 1 and len(bvals) > 1:
            t = stats.ttest_ind(v, bvals, equal_var=False)
            u = stats.mannwhitneyu(v, bvals, alternative='two-sided')
            line += f' | vs base: t={t.statistic:.2f} p={t.pvalue:.2g} U_p={u.pvalue:.2g}'
        print(line)
