"""最严格的一关：只在同一段视频内部比较窗口。

动机：整段视频的"来源"（谁拍的、什么场地、什么机位）与标签高度相关，
模型只要认出"这类画面"就能猜中。把比较限制在同一条片段内部，
所有片段级信息（机位、场景、拍摄者）被自动消掉，剩下的差异只可能来自动作本身。

只有同一片段里同时存在正、负窗口时才算得出来；样本不够就说明这批标签
无法支持这种检验。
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


def within_clip_auc(clip, y, p):
    groups = {}
    for c, yy, pp in zip(clip, y, p):
        groups.setdefault(c, []).append((float(yy), float(pp)))
    num = den = 0.
    used = 0
    for rows in groups.values():
        ys = [r[0] for r in rows]
        npos = sum(ys)
        nneg = len(ys) - npos
        if npos == 0 or nneg == 0:
            continue
        a = auc(ys, [r[1] for r in rows])
        if a != a:            # nan
            continue
        num += a * npos * nneg
        den += npos * nneg
        used += 1
    return (round(num / den, 3) if den else None), used


def metadata_pred(task):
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
        return torch.sigmoid(model(torch.from_numpy((Mte - mu) / sd))).numpy()


def main():
    for task in ("knees_forward", "knees_inward"):
        z = np.load(DATA / f"pred_{task}.npz", allow_pickle=True)
        clip, y = z["clip"], z["y"]
        preds = {k[2:]: v for k, v in z.items() if k.startswith("p_")}
        preds["仅 metadata"] = metadata_pred(task)
        print(f"\n=== {task} 同片段内比较 ===")
        for name, p in preds.items():
            a, used = within_clip_auc(clip, y, p)
            overall = auc(y, p)
            print(f"  {name:<12} 同片段内 AUC {a if a is not None else '  -  ':<6}"
                  f"  可用片段 {used:>3}   整体 AUC {overall:.3f}")


if __name__ == "__main__":
    torch.set_num_threads(min(24, torch.get_num_threads()))
    main()
