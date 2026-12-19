"""Robustness re-check of counterfactual synthesis (cf) for shallow_squat.

The original cf result (0.9351 over 6 train seeds) used rng seed 7 with
alpha~U(.55,.8) over all 38 negative non-front train clips.  Here we rebuild
the synthetic positives from *different* synthesis randomness sources:

  S1: rng seed 20260101, alpha~U(.55,.8), all 38 clips
  S2: rng seed 777,      alpha~U(.60,.75), random 30/38 clips
  S3: deterministic,     alpha = 0.68 for all clips

Each variant is trained with train seeds (11,22,33) on the same TCN recipe.
The question: is the +0.038 lift stable to how the synthetic positives are drawn?
"""
import sys
sys.path.insert(0, '.')
from lib import *
from cf import synth_windows_for_clip

TASK = 'shallow_squat'
X, f, y, c = load(TASK, 'train')
Xv, fv, yv, cv = load(TASK, 'val')
Xt, ft, yt, ct = load(TASK, 'test')
neg = sorted({cc for cc in c if y[c == cc].max() == 0 and '_front' not in cc})
print('neg non-front train clips:', len(neg), flush=True)


def build_clip_alphas(seed, lo, hi, n_clips=None):
    rng = np.random.default_rng(seed)
    clips = list(neg)
    if n_clips is not None:
        idx = np.sort(rng.choice(len(clips), size=n_clips, replace=False))
        clips = [clips[i] for i in idx]
    return [(cc, float(rng.uniform(lo, hi))) for cc in clips]


def synth(clip_alphas):
    sx, sf = [], []
    for cc, a in clip_alphas:
        for w, ff, _, _ in synth_windows_for_clip(cc, a):
            sx.append(w)
            sf.append(ff)
    sx = np.stack(sx).astype(np.float32)
    sf = np.asarray(sf, np.float32)
    sf = np.where(np.isfinite(sf), sf, 0.5).astype(np.float32)
    return sx, sf


VARIANTS = [
    ('cfS1_shallow_squat', 'S1_seed20260101_a55_80_all38', lambda: build_clip_alphas(20260101, .55, .80)),
    ('cfS2_shallow_squat', 'S2_seed777_a60_75_30of38', lambda: build_clip_alphas(777, .60, .75, n_clips=30)),
    ('cfS3_shallow_squat', 'S3_det_alpha0.68_all38', lambda: [(cc, 0.68) for cc in neg]),
]

for name, tag, mk in VARIANTS:
    alphas = mk()
    sx, sf = synth(alphas)
    XX = np.concatenate([X, sx])
    ff = np.concatenate([f, sf])
    yy = np.concatenate([y, np.ones(len(sx), np.float32)])
    print(f'{tag}: clips={len(alphas)} synth_windows={len(sx)}', flush=True)
    out, _ = run(TASK, to_tensor(XX, ff), torch.from_numpy(yy),
                 to_tensor(Xv, fv), torch.from_numpy(yv),
                 to_tensor(Xt, ft), yt, ct, clip_v=cv,
                 seeds=(11, 22, 33), threads=6, tag=tag)
    out['n_synth'] = int(len(sx))
    out['n_clips'] = len(alphas)
    out['variant'] = tag
    save(name, out)

print('CF_ROBUST DONE')
