"""验收审计：这些 AUC 到底是学到了动作，还是学到了捷径。

三个检查，任何一项不过，前面的数字都不能对外说：

① 划分有没有泄漏 —— train/val/test 的 clip 必须两两不相交。
② metadata 能不能单独猜出标签 —— 只用机位、窗口位置、检出率（不含骨架坐标）
   训一个模型。如果它也能到 0.7，说明标签和"哪类视频"相关，
   模型很可能在学视频来源，不是动作。
③ 打乱标签重训 —— 把 train 的标签随机置换后再训 TCN，AUC 应该回到 0.5。
   如果还明显高于 0.5，说明训练流程里有泄漏。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 同目录的 train.py
from train import MLP, auc, load, train_torch, WIN  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "_data"


def split_overlap():
    sets = {s: set(load("knees_forward", s)[3]) for s in ("train", "val", "test")}
    out = {"sizes": {k: len(v) for k, v in sets.items()}}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        out[f"{a}_{b}"] = len(sets[a] & sets[b])
    return out


def meta_features(X, face, clip, strict=True):
    """只用"这段视频是怎么拍的"，不看关节在哪。

    strict 版连骨架幅度都不给，只留机位角度、窗口在片中的位置、片长、有效帧比例——
    这几项与"做错了什么"没有因果关系，纯粹是拍摄条件。
    """
    rows = []
    order, seen = {}, {}
    for c in clip:
        order[c] = order.get(c, 0) + 1
    deg = np.degrees(np.arccos(np.clip(face, 0., 1.)))
    for i, (x, c) in enumerate(zip(X, clip)):
        seen[c] = seen.get(c, 0) + 1
        filled = (np.abs(x).sum(1) > 0).mean()
        cols = [deg[i] / 90., seen[c] / max(order[c], 1), order[c] / 10., filled]
        if not strict:
            cols += [float(np.abs(x).mean()), float(np.abs(x).std())]
        rows.append(cols)
    return np.array(rows, np.float32)


def metadata_only(task, epochs=30, strict=True):
    Xtr, ftr, ytr, ctr = load(task, "train")
    Xva, fva, yva, cva = load(task, "val")
    Xte, fte, yte, cte = load(task, "test")
    Mtr, Mva, Mte = (meta_features(*a, strict=strict)
                     for a in ((Xtr, ftr, ctr), (Xva, fva, cva), (Xte, fte, cte)))
    mu, sd = Mtr.mean(0), Mtr.std(0) + 1e-6
    model = MLP(Mtr.shape[1], hidden=32)
    train_torch(model, torch.optim.Adam(model.parameters(), 1e-3),
                torch.from_numpy((Mtr - mu) / sd), torch.from_numpy(ytr),
                torch.from_numpy((Mva - mu) / sd), torch.from_numpy(yva),
                epochs, name="仅 metadata", pos_weight=None)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy((Mte - mu) / sd))).numpy()
    deg = np.degrees(np.arccos(np.clip(fte, 0., 1.)))
    bands = np.where(deg < 30, "front", np.where(deg < 62, "oblique", "side"))
    row = {"window_auc": round(auc(yte, p), 3)}
    for b in ("front", "oblique", "side"):
        m = bands == b
        row[f"auc_{b}"] = round(auc(yte[m], p[m]), 3) if m.sum() >= 30 else None
    return row


def shuffled_labels(task, epochs=25):
    """把 train 标签随机置换后重训 TCN，正常应回到 0.5。"""
    from train import TCN, to_tcn
    Xtr, ftr, ytr, ctr = load(task, "train")
    Xva, fva, yva, cva = load(task, "val")
    Xte, fte, yte, cte = load(task, "test")
    rng = np.random.default_rng(0)
    ytr_s = ytr[rng.permutation(len(ytr))]
    model = TCN()
    train_torch(model, torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2),
                to_tcn(Xtr, ftr), torch.from_numpy(ytr_s),
                to_tcn(Xva, fva), torch.from_numpy(yva), epochs, name="打乱标签 TCN")
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(to_tcn(Xte, fte))).numpy()
    return round(auc(yte, p), 3)


def main():
    report = {"split": split_overlap()}
    print("① 划分重合：", json.dumps(report["split"], ensure_ascii=False))
    assert all(report["split"][k] == 0 for k in ("train_val", "train_test", "val_test")), \
        "划分有交集，后面所有数字作废"

    for task in ("knees_forward", "knees_inward"):
        strict = metadata_only(task, strict=True)
        report.setdefault("metadata_only_strict", {})[task] = strict
        print(f"② {task} 仅 metadata（严格）窗口AUC {strict['window_auc']:.3f}  "
              f"front {strict['auc_front']} / oblique {strict['auc_oblique']} / side {strict['auc_side']}")

    task = "knees_forward"
    shuf = shuffled_labels(task)
    report["shuffled_label_auc"] = {task: shuf}
    print(f"③ {task} 打乱标签后 TCN AUC = {shuf:.3f}（应接近 0.5）")

    (DATA / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print("写入 audit.json")


if __name__ == "__main__":
    torch.set_num_threads(min(24, torch.get_num_threads()))
    main()
