"""对公开多机位数据集跑验收标准四审计 + ΔAUC（不改现有 audit.py）。

直接复用 skeleton.train / skeleton.audit 的函数，task=shallow_squat。
四道审计：
  ① 按 clip 划分，train/val/test 交集 = 0
  ② 打乱标签重训 AUC 回 0.45-0.55
  ③ 对照组（仅 metadata 4 量）AUC —— 受控集应 ≈0.5
  ④ ≥3 随机种子，报 mean±std（std≤0.02）
主指标 ΔAUC = 模型窗口AUC − 对照组窗口AUC。

输出：_data/public_audit.json + docs 交付表格数据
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
import audit as A          # noqa: E402

DATA = BASE / "_data"
TASK = sys.argv[1] if len(sys.argv) > 1 else "shallow_squat"
SEEDS = (11, 22, 33)


def run_model(seed):
    """单种子跑 TCN，返回 test 概率与 val 概率。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, ftr, ytr, ctr = T.load(TASK, "train")
    Xva, fva, yva, cva = T.load(TASK, "val")
    Xte, fte, yte, cte = T.load(TASK, "test")
    pw = torch.tensor([float((1 - ytr.mean()) / max(ytr.mean(), 1e-6))])
    model = T.TCN()
    T.train_torch(model, torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-2),
                  T.to_tcn(Xtr, ftr), torch.from_numpy(ytr),
                  T.to_tcn(Xva, fva), torch.from_numpy(yva), 30,
                  name=f"TCN seed={seed}", pos_weight=pw)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(T.to_tcn(Xte, fte))).numpy()
    return dict(p=p, y=yte, clip=cte, face=fte)


def summarize(p, y, clip, face):
    bands, deg = T.band_of(face)
    row = {"window_auc": round(T.auc(y, p), 3), "pr_auc": round(T.pr_auc(y, p), 3)}
    f1, prec, rec, _ = T.best_f1(y, p)
    row.update(f1=round(f1, 3), precision=round(prec, 3), recall=round(rec, 3))
    cp, cy = {}, {}
    for c, pp, yy in zip(clip, p, y):
        cp[c] = max(cp.get(c, 0.), float(pp)); cy[c] = max(cy.get(c, 0.), float(yy))
    cs = sorted(cp)
    row["clip_auc"] = round(T.auc([cy[c] for c in cs], [cp[c] for c in cs]), 3)
    for b in ("front", "oblique", "side"):
        m = bands == b
        row[f"auc_{b}"] = round(T.auc(y[m], p[m]), 3) if m.sum() >= 20 else None
        row[f"n_{b}"] = int(m.sum())
    return row


def main():
    torch.set_num_threads(min(24, torch.get_num_threads()))
    report = {"task": TASK, "seeds": list(SEEDS)}

    # ① 划分交集（T.load 读的是本次生成的窗口文件）
    sets = {s: set(T.load(TASK, s)[3]) for s in ("train", "val", "test")}
    report["split_overlap"] = {
        "sizes": {k: len(v) for k, v in sets.items()},
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
    }
    print("① 划分交集：", report["split_overlap"])

    # ③ 对照组（仅 metadata 4 量）
    ctrl = A.metadata_only(TASK, strict=True)
    report["control_metadata"] = ctrl
    print("③ 对照组(仅metadata) 窗口AUC", ctrl)

    # ④ 模型 3 种子
    runs = [run_model(s) for s in SEEDS]
    rows = [summarize(r["p"], r["y"], r["clip"], r["face"]) for r in runs]
    keys = rows[0].keys()
    agg = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r[k], (int, float))]
        if vals and k not in ("n_front", "n_oblique", "n_side"):
            agg[k] = [round(float(np.mean(vals)), 3), round(float(np.std(vals)), 3)]
        else:
            agg[k] = rows[0][k]
    report["model_mean_std"] = agg
    print("④ 模型 mean±std:", json.dumps(agg, ensure_ascii=False))

    # ΔAUC
    m_auc = agg["window_auc"][0]
    c_auc = ctrl["window_auc"]
    report["delta_auc"] = round(m_auc - c_auc, 3)
    report["pass"] = {
        "split_zero": all(report["split_overlap"][k] == 0 for k in ("train_val", "train_test", "val_test")),
        "std_le_0.02": agg["window_auc"][1] <= 0.02,
        "delta_ge_0.10": report["delta_auc"] >= 0.10,
    }
    print("ΔAUC =", report["delta_auc"], "判定", report["pass"])

    # ② 打乱标签（用 audit 自带，固定 seed=0）
    report["shuffled_label_auc"] = A.shuffled_labels(TASK)
    print("② 打乱标签 AUC", report["shuffled_label_auc"])

    out = DATA / "public_audit.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("写入", out)


if __name__ == "__main__":
    main()
