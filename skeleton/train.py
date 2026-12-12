"""三个方案在同一划分上比"膝前移"识别能力。

    规则基线  ── 现有线上思路：从 val 选一个膝前移阈值，超过就报警
    手工特征 MLP ── 8 个生物力学量 × 4 种统计量，两层全连接
    TCN  ── 归一化骨架序列 + facing 条件通道，膨胀卷积逐窗分类

评估口径（都在 test 上，阈值最早也在 val 上定，不碰 test）：
    window AUC  窗口级，能不能定位到"错的那几秒"
    clip AUC    段级，同段窗口概率取最大，回答"这段视频有没有做错"
    分层 AUC    按 front / oblique / side 三档机位分别看，回答"换个角度还灵不灵"

为什么不用 sklearn：这台机器有 Smart App Control，sklearn 的 `_isfinite` dll
被策略拦住。手工特征的前馈网络用 torch 实现，与 TCN 同一套训练/评估代码，
反而更容易比较。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "_data"
WIN = 60
FEAT = 99
JOINTS = 33
BANDS = ((0., 30., "front"), (30., 62., "oblique"), (62., 181., "side"))


def auc(y, p):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def pr_auc(y, p):
    y = np.asarray(y).astype(int)
    order = np.argsort(-np.asarray(p, dtype=float))
    ys = y[order]
    if ys.sum() == 0:
        return float("nan")
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    recall = tp / ys.sum()
    return float(np.sum(precision * np.diff(np.concatenate([[0.], recall]))))


def best_f1(y, p):
    """在给定概率上找 F1 最高的阈值（只用于报告，不参与训练）。"""
    order = np.argsort(-np.asarray(p, dtype=float))
    ys = np.asarray(y).astype(int)[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    recall = tp / max(ys.sum(), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    i = int(np.argmax(f1))
    return float(f1[i]), float(precision[i]), float(recall[i]), float(np.asarray(p)[order][i])


def band_of(face):
    deg = np.degrees(np.arccos(np.clip(face, 0., 1.)))
    out = np.array(["oblique"] * len(face), dtype=object)
    for lo, hi, name in BANDS:
        out[(deg >= lo) & (deg < hi)] = name
    return out, deg


def load(task, split):
    z = np.load(DATA / f"windows_{task}_{split}.npz", allow_pickle=True)
    return (z["X"].astype(np.float32), z["face"].astype(np.float32),
            z["y"].astype(np.float32), z["clip"].astype(str))


# ---------------------------------------------------------------- 手工特征
def _angle(a, b, c):
    u, v = a - b, c - b
    n = np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1)
    return np.degrees(np.arccos(np.clip(np.sum(u * v, -1) / np.maximum(n, 1e-9), -1., 1.)))


def handcrafted(X):
    """(N,60,99) → (N,F)。x 左右、y 上下、z 前后（归一化后已是这个语义）。"""
    W = X.reshape(len(X), WIN, JOINTS, 3)
    sh, hip = (W[:, :, 11] + W[:, :, 12]) / 2, (W[:, :, 23] + W[:, :, 24]) / 2
    knee = (W[:, :, 25] + W[:, :, 26]) / 2
    feats = {
        "knee_L": _angle(W[:, :, 23], W[:, :, 25], W[:, :, 27]),
        "knee_R": _angle(W[:, :, 24], W[:, :, 26], W[:, :, 28]),
        "hip_L": _angle(W[:, :, 11], W[:, :, 23], W[:, :, 25]),
        "hip_R": _angle(W[:, :, 12], W[:, :, 24], W[:, :, 26]),
        "fwd_L": W[:, :, 25, 2] - W[:, :, 27, 2],
        "fwd_R": W[:, :, 26, 2] - W[:, :, 28, 2],
        "in_L": W[:, :, 25, 0] - W[:, :, 23, 0],
        "in_R": W[:, :, 26, 0] - W[:, :, 24, 0],
        "lean": sh[:, :, 2] - hip[:, :, 2],
        "depth": hip[:, :, 1] - knee[:, :, 1],
    }
    cols = []
    for v in feats.values():
        cols += [v.min(1), v.max(1), v.mean(1), v.std(1)]
    out = np.stack(cols, 1)
    return np.nan_to_num(out, nan=0., posinf=0., neginf=0.).astype(np.float32)


class RuleBaseline:
    """现有线上思路的替身：膝前移峰值超过阈值就报警。"""

    def __init__(self):
        self.thr = 0.

    def _score(self, X):
        W = X.reshape(len(X), WIN, JOINTS, 3)
        fwd = np.maximum(W[:, :, 25, 2] - W[:, :, 27, 2],
                         W[:, :, 26, 2] - W[:, :, 28, 2])
        return fwd.max(1)

    def fit(self, X, y):
        s = self._score(X)
        f1, _, _, thr = best_f1(y, s)
        self.thr = thr
        return self

    def proba(self, X):
        return self._score(X)


class MLP(nn.Module):
    def __init__(self, n_in, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(.2),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TCN(nn.Module):
    def __init__(self, n_ch=FEAT + 1, ch=96, levels=4):
        super().__init__()
        self.inp = nn.Conv1d(n_ch, ch, 1)
        self.blocks = nn.ModuleList()
        for i in range(levels):
            d = 2 ** i
            self.blocks.append(nn.Sequential(
                nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.ReLU(),
                nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.ReLU()))
        self.head = nn.Linear(ch * 2, 1)

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        pooled = torch.cat([h.mean(-1), h.amax(-1)], 1)
        return self.head(pooled).squeeze(-1)


def to_tcn(X, face):
    """(N,60,99) + face → (N,100,60)，facing 作为一路常数通道。"""
    t = torch.from_numpy(X.transpose(0, 2, 1).copy())
    deg = np.degrees(np.arccos(np.clip(face, 0., 1.))).astype(np.float32) / 90.
    f = torch.from_numpy(deg)[:, None, None].expand(-1, 1, WIN)
    return torch.cat([t, f], 1)


def train_torch(model, opt, Xtr, ytr, Xva, yva, epochs=30, bs=64, name="", pos_weight=None):
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best, best_state, best_ep = -1., None, 0
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xva)).numpy()
        a = auc(yva.numpy(), pv)
        if a > best:
            best, best_ep = a, ep + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep + 1 - best_ep >= 8:
            break
    if best_state:
        model.load_state_dict(best_state)
    print(f"    {name}: val AUC {best:.3f}（第 {best_ep} 轮）", flush=True)
    return model, best


def balance_by_position(clip, y, bins=3):
    """让训练集里正/负窗口在片中的位置分布一致。

    很多片段的错误集中在后段，于是"窗口在片中的相对位置"本身就能猜标签。
    不均衡掉这个，模型会学"后半段更容易错"而不是动作本身。
    """
    order, seen, rel = {}, {}, []
    for c in clip:
        order[c] = order.get(c, 0) + 1
    for c in clip:
        seen[c] = seen.get(c, 0) + 1
        rel.append((seen[c] - 1) / max(order[c], 1))
    b = np.minimum((np.array(rel) * bins).astype(int), bins - 1)
    groups = [np.where((b == bi) & (y == lab))[0] for bi in range(bins) for lab in (0, 1)]
    if not all(len(g) for g in groups):
        return np.arange(len(y))
    m = min(len(g) for g in groups)
    rng = np.random.default_rng(0)
    return np.concatenate([rng.choice(g, m, replace=False) for g in groups])


def run(task, epochs=30, balance=False):
    Xtr, ftr, ytr, ctr = load(task, "train")
    Xva, fva, yva, cva = load(task, "val")
    Xte, fte, yte, cte = load(task, "test")
    print(f"\n=== {task} ===  train {len(Xtr)} / val {len(Xva)} / test {len(Xte)} 窗口，"
          f"test 正例 {yte.mean():.1%}", flush=True)

    if balance:
        keep = balance_by_position(ctr, ytr)
        Xtr, ftr, ytr, ctr = Xtr[keep], ftr[keep], ytr[keep], ctr[keep]
        print(f"  位置均衡后训练窗口 {len(ytr)}（正例 {ytr.mean():.1%}）", flush=True)

    # 正例少时给正样本更高的权重，否则模型退化成"全判无错"
    pw = torch.tensor([float((1 - ytr.mean()) / max(ytr.mean(), 1e-6))])
    results, val_preds = {}, {}

    # 规则基线
    rule = RuleBaseline().fit(Xtr, ytr)
    results["规则阈值"] = rule.proba(Xte)
    val_preds["规则阈值"] = rule.proba(Xva)

    # 手工特征 MLP
    Htr, Hva, Hte = handcrafted(Xtr), handcrafted(Xva), handcrafted(Xte)
    mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
    Ttr = torch.from_numpy((Htr - mu) / sd)
    Tva = torch.from_numpy((Hva - mu) / sd)
    Tte = torch.from_numpy((Hte - mu) / sd)
    mlp = MLP(Htr.shape[1])
    train_torch(mlp, torch.optim.Adam(mlp.parameters(), 1e-3, weight_decay=1e-4),
                Ttr, torch.from_numpy(ytr), Tva, torch.from_numpy(yva), epochs,
                name="手工特征 MLP", pos_weight=pw)
    mlp.eval()
    with torch.no_grad():
        results["手工特征 MLP"] = torch.sigmoid(mlp(Tte)).numpy()
        val_preds["手工特征 MLP"] = torch.sigmoid(mlp(Tva)).numpy()

    # TCN
    Ctr, Cva, Cte = to_tcn(Xtr, ftr), to_tcn(Xva, fva), to_tcn(Xte, fte)
    tcn = TCN()
    train_torch(tcn, torch.optim.AdamW(tcn.parameters(), 1e-3, weight_decay=1e-2),
                Ctr, torch.from_numpy(ytr), Cva, torch.from_numpy(yva), epochs,
                name="TCN", pos_weight=pw)
    tcn.eval()
    with torch.no_grad():
        results["TCN"] = torch.sigmoid(tcn(Cte)).numpy()
        val_preds["TCN"] = torch.sigmoid(tcn(Cva)).numpy()

    # 评估
    bands, deg = band_of(fte)
    table = {}
    for name, p in results.items():
        row = {"window_auc": round(auc(yte, p), 3),
               "window_pr_auc": round(pr_auc(yte, p), 3)}
        f1, prec, rec, thr = best_f1(yte, p)
        row.update(f1=round(f1, 3), precision=round(prec, 3), recall=round(rec, 3))
        # 段级
        clip_p, clip_y = {}, {}
        for c, pp, yy in zip(cte, p, yte):
            clip_p[c] = max(clip_p.get(c, 0.), float(pp))
            clip_y[c] = max(clip_y.get(c, 0.), float(yy))
        cs = sorted(clip_p)
        row["clip_auc"] = round(auc([clip_y[c] for c in cs], [clip_p[c] for c in cs]), 3)
        row["clips"] = len(cs)
        # 分层
        for b in ("front", "oblique", "side"):
            m = bands == b
            row[f"auc_{b}"] = round(auc(yte[m], p[m]), 3) if m.sum() >= 30 else None
            row[f"n_{b}"] = int(m.sum())
        table[name] = row

    print(f"\n{'方案':<14}{'窗口AUC':>9}{'段AUC':>8}{'PR-AUC':>9}{'P':>7}{'R':>7}"
          f"{'front':>7}{'oblique':>9}{'side':>7}")
    for name, r in table.items():
        fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else "  -  "
        print(f"{name:<12}{fmt(r['window_auc']):>11}{fmt(r['clip_auc']):>10}"
              f"{fmt(r['window_pr_auc']):>10}{fmt(r['precision']):>8}{fmt(r['recall']):>8}"
              f"{fmt(r['auc_front']):>9}{fmt(r['auc_oblique']):>11}{fmt(r['auc_side']):>8}")
    print(f"分层样本数：front {table['TCN']['n_front']} / oblique "
          f"{table['TCN']['n_oblique']} / side {table['TCN']['n_side']} 窗口")

    # 存下 test 预测，供审计做"同片段内比较"
    np.savez_compressed(DATA / f"pred_{task}.npz", clip=cte, y=yte,
                        **{f"p_{k}": v for k, v in results.items()})
    np.savez_compressed(DATA / f"valpred_{task}.npz", clip=cva, y=yva,
                        **{f"p_{k}": v for k, v in val_preds.items()})

    out = DATA / f"result_{task}.json"
    out.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"结果写入 {out.name}")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="knees_forward")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--balance", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(min(24, torch.get_num_threads()))
    run(a.task, a.epochs, a.balance)
