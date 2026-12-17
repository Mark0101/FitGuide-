"""诊断实验：浅蹲只在 side/oblique 可见，剔除 front band 后重跑验收。

公开数据的标注设计里，front 机位对 shallow_depth 一律标 n/a，
导致"机位=front"几乎等价于"无浅蹲"，对照组auc_front虚高到0.987。
按验收标准一致性检查，浅蹲的合法机位只有侧面/斜向。本脚本剔除
front 窗口后重算：对照组 + TCN(3种子) + ΔAUC + 分层方向。

用法: python calibration_45/audit_sideonly.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "skeleton"))
import train as T          # noqa: E402

TASK = "shallow_squat"
SEEDS = (11, 22, 33)


def side_only(split):
    X, f, y, c = T.load(TASK, split)
    deg = np.degrees(np.arccos(np.clip(f, 0., 1.)))
    keep = deg >= 30.          # 剔除 front(<30°)，保留 oblique/side
    return X[keep], f[keep], y[keep], c[keep]


def meta_auc(X, f, y, c, Xte, fte, yte, cte):
    """复用 audit.meta_features 的严格对照组，但用过滤后的窗口。"""
    import audit as A
    Mtr = A.meta_features(X, f, c, strict=True)
    Mte = A.meta_features(Xte, fte, cte, strict=True)
    mu, sd = Mtr.mean(0), Mtr.std(0) + 1e-6
    model = T.MLP(Mtr.shape[1], hidden=32)
    T.train_torch(model, torch.optim.Adam(model.parameters(), 1e-3),
                  torch.from_numpy((Mtr - mu) / sd), torch.from_numpy(y),
                  torch.from_numpy((Mte - mu) / sd), torch.from_numpy(yte),
                  30, name="对照组(仅metadata,side+oblique)", pos_weight=None)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy((Mte - mu) / sd))).numpy()
    return round(T.auc(yte, p), 3)


def run_tcn(seed, data):
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, ftr, ytr, ctr = data["train"]
    Xva, fva, yva, cva = data["val"]
    Xte, fte, yte, cte = data["test"]
    pw = torch.tensor([float((1 - ytr.mean()) / max(ytr.mean(), 1e-6))])
    model = T.TCN()
    T.train_torch(model, torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2),
                  T.to_tcn(Xtr, ftr), torch.from_numpy(ytr),
                  T.to_tcn(Xva, fva), torch.from_numpy(yva), 30,
                  name=f"TCN(侧视) seed={seed}", pos_weight=pw)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(T.to_tcn(Xte, fte))).numpy()
    deg = np.degrees(np.arccos(np.clip(fte, 0., 1.)))
    bands = np.where(deg < 62, "oblique", "side")
    row = {"window_auc": round(T.auc(yte, p), 3), "pr_auc": round(T.pr_auc(yte, p), 3)}
    for b in ("oblique", "side"):
        m = bands == b
        row[f"auc_{b}"] = round(T.auc(yte[m], p[m]), 3) if m.sum() >= 20 else None
        row[f"n_{b}"] = int(m.sum())
    return row


def main():
    torch.set_num_threads(min(24, torch.get_num_threads()))
    data = {s: side_only(s) for s in ("train", "val", "test")}
    for s in data:
        print(f"{s}: {len(data[s][1])} 窗口 正例 {data[s][2].mean():.1%}")

    ctrl = meta_auc(*data["train"], *data["test"])
    print("③ 对照组(仅metadata, side+oblique) 窗口AUC =", ctrl)

    rows = [run_tcn(s, data) for s in SEEDS]
    aucs = [r["window_auc"] for r in rows]
    mean, std = float(np.mean(aucs)), float(np.std(aucs))
    print(f"④ 模型 mean±std = {mean:.3f}±{std:.3f}  分层:",
          {k: rows[0][k] for k in ("auc_oblique", "auc_side", "n_oblique", "n_side")})

    report = {"control_auc": ctrl, "model_mean": round(mean, 3), "model_std": round(std, 3),
              "delta_auc": round(mean - ctrl, 3), "seeds": list(SEEDS),
              "runs": rows, "view_note": "剔除front(<30°); 浅蹲仅side/oblique可测"}
    out = BASE / "_data" / "public_audit_sideonly.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ΔAUC =", report["delta_auc"], "->", out)


if __name__ == "__main__":
    main()
