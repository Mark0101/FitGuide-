"""在业务口径上报精确率/召回率：阈值在 val 上选，test 上只报。

为什么重做：train.py 里为了看"最好能到多少"直接在 test 上找最优阈值，
那是乐观上界，不能当产品指标用。这里按正确流程走：

    val 选阈值  →  test 报 P/R/F1/误报率

三个操作点，对应三种产品取向：
    best-f1   均衡
    recall    宁可误报，不能漏（安全优先）
    precision 宁可漏报，不能烦人（体验优先）

误报率 FPR = FP/(FP+TN)：用户做对的时候被报警的概率。
这个数比精确率更贴近体感 —— 精确率 0.5 意味着"报十次有五次是错的"。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import MLP, auc, load, train_torch  # noqa: E402
from audit import meta_features  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "_data"


def clip_agg(clip, p):
    """段级：同段窗口取最大概率，回答"这段视频有没有做错"。"""
    out = {}
    for c, pp in zip(clip, p):
        out[c] = max(out.get(c, 0.), float(pp))
    return out


def pick(y, p, mode, target=.8):
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(ys.sum(), 1)
    if mode == "f1":
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        i = int(np.argmax(f1))
    elif mode == "recall":
        ok = np.where(rec >= target)[0]
        i = int(ok[0]) if len(ok) else len(ys) - 1
    else:                       # precision
        ok = np.where(prec >= target)[0]
        i = int(ok[-1]) if len(ok) else 0
    return float(p[order][i])


def score(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    tn = int(((~pred) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    fpr = fp / max(fp + tn, 1)
    return dict(P=prec, R=rec, F1=f1, FPR=fpr, tp=tp, fp=fp, fn=fn, tn=tn)


def load_pair(task):
    tr = np.load(DATA / f"valpred_{task}.npz", allow_pickle=True)
    te = np.load(DATA / f"pred_{task}.npz", allow_pickle=True)
    v = {k[2:]: tr[k] for k in tr.files if k.startswith("p_")}
    t = {k[2:]: te[k] for k in te.files if k.startswith("p_")}
    return (tr["clip"], tr["y"], v), (te["clip"], te["y"], t)


def add_metadata(task, vclip, vy, vpred, tclip, ty, tpred):
    Xtr, ftr, ytr, ctr = load(task, "train")
    Xva, fva, yva, cva = load(task, "val")
    Xte, fte, yte, cte = load(task, "test")
    Mtr, Mva, Mte = (meta_features(*a, strict=True)
                     for a in ((Xtr, ftr, ctr), (Xva, fva, cva), (Xte, fte, cte)))
    mu, sd = Mtr.mean(0), Mtr.std(0) + 1e-6
    model = MLP(Mtr.shape[1], hidden=32)
    train_torch(model, torch.optim.Adam(model.parameters(), 1e-3),
                torch.from_numpy((Mtr - mu) / sd), torch.from_numpy(ytr),
                torch.from_numpy((Mva - mu) / sd), torch.from_numpy(yva),
                30, name="仅 metadata", pos_weight=None)
    model.eval()
    with torch.no_grad():
        vpred["仅 metadata"] = torch.sigmoid(model(torch.from_numpy((Mva - mu) / sd))).numpy()
        tpred["仅 metadata"] = torch.sigmoid(model(torch.from_numpy((Mte - mu) / sd))).numpy()
    return vpred, tpred


def main():
    for task in ("knees_forward", "knees_inward"):
        (vclip, vy, vpred), (tclip, ty, tpred) = load_pair(task)
        vpred, tpred = add_metadata(task, vclip, vy, vpred, tclip, ty, tpred)

        print(f"\n{'='*78}\n{task}   test 正例 {ty.mean():.1%}（窗口）\n")
        for level in ("窗口", "段"):
            print(f"  —— {level}级 ——")
            print(f"  {'方案':<12}{'操作点':<10}{'阈值':>7}{'P':>7}{'R':>7}{'F1':>7}{'误报率':>8}")
            for name in ("规则阈值", "手工特征 MLP", "TCN", "仅 metadata"):
                if level == "段":
                    vp = np.array(list(clip_agg(vclip, vpred[name]).values()))
                    vkeys = sorted(clip_agg(vclip, vpred[name]))
                    vyv = np.array([max(vy[vclip == c]) for c in vkeys])
                    tp_ = clip_agg(tclip, tpred[name])
                    tk = sorted(tp_)
                    ytt = np.array([max(ty[tclip == c]) for c in tk])
                    te = np.array([tp_[c] for c in tk])
                else:
                    vp, vyv, te, ytt = vpred[name], vy, tpred[name], ty
                for mode, label, tgt in (("f1", "最优F1", 0), ("recall", "召回≥0.8", .8),
                                         ("precision", "精确率≥0.7", .7)):
                    thr = pick(vyv, vp, mode, tgt)
                    r = score(ytt, te, thr)
                    print(f"  {name:<12}{label:<10}{thr:>7.2f}{r['P']:>7.2f}{r['R']:>7.2f}"
                          f"{r['F1']:>7.2f}{r['FPR']:>7.2f}")
            print()


if __name__ == "__main__":
    torch.set_num_threads(min(24, torch.get_num_threads()))
    main()
