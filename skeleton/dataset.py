"""骨架训练数据管线：npz → 归一化窗口 → 可训张量。

设计上的三条硬约束：

1. **按视频分组**。划分直接用数据集自带的 train/val/test，绝不重划，
   也绝不按帧随机切——同一段视频相邻帧几乎一样，按帧随机会让 AUC 虚高十几点。

2. **四步归一化**，缺一步模型学到的就不是动作：
   骨盆平移 → 除以躯干长度 → 绕竖直轴转到 facing=0 → 时间重采样到固定帧数。

3. **facing 当条件输入**，不拿来筛数据。目标侧向机位只有 17.2%，
   筛完不够训；把 facing 作为一路标量通道喂进去，全部数据都能用。

窗口定义：定长 WIN 帧、步长 STRIDE 帧；窗口内正例帧占比 >= POS_RATIO 记为正例。
同时保留段级聚合（段内窗口最大概率），因为用户关心的是"这段视频有没有做错"。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

WIN = 60
STRIDE = 15
POS_RATIO = .3
MIN_VALID = .7          # 窗口内有效帧（检到人）低于此比例就丢弃
JOINTS = 33
FEAT = JOINTS * 3

BASE = Path(__file__).resolve().parents[1]
SKELETON_DIR = BASE / "_data" / "skeleton"
DATASET_ROOT = BASE / "faqa" / "labels" / "Fitness-AQA_dataset_release" / "Squat" / "Labeled_Dataset"

TASKS = {
    "knees_forward": "error_knees_forward.json",
    "knees_inward": "error_knees_inward.json",
}


def load_labels(task):
    path = DATASET_ROOT / "Labels" / TASKS[task]
    with open(path, encoding="utf-8-sig") as f:
        raw = json.load(f)
    out = {}
    for key, spans in raw.items():
        out[key] = [(float(a), float(b)) for a, b in (spans or [])]
    return out


def load_splits():
    out = {}
    for name in ("train", "val", "test"):
        with open(DATASET_ROOT / "Splits" / f"{name}_keys.json", encoding="utf-8-sig") as f:
            for key in json.load(f):
                out[str(key)] = name
    return out


def frame_labels(t, spans):
    """时间段 → 逐帧 0/1。"""
    y = np.zeros(len(t), dtype=np.float32)
    for a, b in spans:
        y[(t >= a) & (t <= b)] = 1.
    return y


def normalize(world, vis):
    """四步归一化。返回 (T,33,3) 与是否可用的布尔数组。"""
    T = len(world)
    valid = ~np.isnan(world[:, 11, 0])
    if valid.sum() < 2:
        return np.zeros((T, JOINTS, 3), np.float32), valid

    # 缺失帧先用最近的有效帧补，避免插值时被 NaN 污染整窗
    idx = np.where(valid)[0]
    for j in range(JOINTS):
        for c in range(3):
            col = world[:, j, c]
            bad = np.isnan(col)
            if bad.any():
                col[bad] = np.interp(np.where(bad)[0], idx, col[idx])
                world[:, j, c] = col

    out = world.copy()
    # ① 骨盆平移到原点
    pelvis = (out[:, 23] + out[:, 24]) / 2.
    out -= pelvis[:, None, :]
    # ② 除以躯干长度（肩中点到髋中点）
    shoulder = (out[:, 11] + out[:, 12]) / 2.
    torso = np.linalg.norm(shoulder, axis=1)
    torso[torso < 1e-6] = 1.
    out /= torso[:, None, None]
    # ③ 绕竖直轴旋转，使水平肩轴对齐 +x（facing=0）
    axis = out[:, 12] - out[:, 11]
    theta = np.arctan2(axis[:, 2], axis[:, 0])
    c, s = np.cos(-theta), np.sin(-theta)
    x = out[..., 0] * c[:, None] + out[..., 2] * s[:, None]
    z = -out[..., 0] * s[:, None] + out[..., 2] * c[:, None]
    out[..., 0], out[..., 2] = x, z
    out[~valid] = 0.                       # 无效帧归零，靠 valid 掩码区分
    return out.astype(np.float32), valid


def resample(arr, n=WIN):
    """时间重采样到 n 帧（线性插值），用于段级整段输入。"""
    T = len(arr)
    if T == 0:
        return np.zeros((n, *arr.shape[1:]), np.float32)
    xi = np.linspace(0, T - 1, n)
    lo = np.floor(xi).astype(int).clip(0, T - 1)
    hi = np.minimum(lo + 1, T - 1)
    shape = (-1,) + (1,) * (arr.ndim - 1)          # 逐维广播，兼容 (T,)、(T,33,3) 等
    w = (xi - lo).reshape(shape)
    return (arr[lo] * (1 - w) + arr[hi] * w).astype(np.float32)


def load_clip(key, task="knees_forward"):
    p = SKELETON_DIR / f"{key}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    t = z["t"].astype(np.float32)
    world = z["world"].astype(np.float32)
    vis = z["vis"].astype(np.float32)
    frontal = z["frontal"].astype(np.float32)
    return t, world, vis, frontal


def make_windows(world, vis, frontal, y):
    """滑窗。返回 (X[W,WIN,FEAT], face[W], ywin[W], yspan[W])。"""
    T = len(world)
    if T < WIN:
        world = resample(world)
        vis = resample(vis)
        frontal = resample(frontal)
        y = resample(y[:, None])[:, 0]
        T = WIN
    out = []
    for s in range(0, T - WIN + 1, STRIDE):
        e = s + WIN
        v = vis[s:e, :].mean(0)
        if (v[11] > .1).mean() < MIN_VALID:
            continue
        w = world[s:e].reshape(WIN, FEAT)
        f = float(np.nanmedian(frontal[s:e])) if np.isfinite(frontal[s:e]).any() else np.nan
        out.append((w, f, float(y[s:e].mean()), int(y[s:e].max())))
    return out


def build(task="knees_forward", limit=0, verbose=True):
    labels = load_labels(task)
    splits = load_splits()
    data = {"train": [], "val": [], "test": []}
    clip_meta = []
    keys = [k for k in sorted(labels) if splits.get(k)]
    if limit:
        keys = keys[:limit]
    for i, key in enumerate(keys, 1):
        z = load_clip(key)
        if z is None:
            continue
        t, world, vis, frontal = z
        norm, valid = normalize(world.copy(), vis)
        y = frame_labels(t, labels[key])
        wins = make_windows(norm, vis, frontal, y)
        if not wins:
            continue
        split = splits[key]
        for w, f, yr, ymax in wins:
            data[split].append((w, f, yr, ymax, key))
        clip_meta.append({"key": key, "split": split, "windows": len(wins),
                          "pos": int(y.sum()), "frames": len(t)})
        if verbose and i % 200 == 0:
            print(f"  {i}/{len(keys)}  {key}  windows={len(wins)}", flush=True)
    return data, clip_meta


def stack(rows):
    X = np.stack([r[0] for r in rows])
    face = np.array([r[1] if np.isfinite(r[1]) else .5 for r in rows], np.float32)
    y = np.array([1. if r[2] >= POS_RATIO else 0. for r in rows], np.float32)
    return X, face, y


def main():
    import sys
    task = sys.argv[1] if len(sys.argv) > 1 else "knees_forward"
    data, meta = build(task)
    print()
    for split in ("train", "val", "test"):
        rows = data[split]
        if not rows:
            print(f"{split}: 空")
            continue
        X, face, y = stack(rows)
        deg = np.degrees(np.arccos(np.clip(np.median(face), 0, 1)))
        print(f"{split}: {len(rows)} 窗口  X{X.shape}  正例 {y.mean():.1%}  机位中位 {deg:.0f}°")
        np.savez_compressed(BASE / "_data" / f"windows_{task}_{split}.npz",
                            X=X.astype(np.float16), face=face, y=y,
                            clip=np.array([r[4] for r in rows]))
    print(f"\n片段 {len(meta)}，有错片段 {sum(1 for m in meta if m['pos']>0)}")


if __name__ == "__main__":
    main()
