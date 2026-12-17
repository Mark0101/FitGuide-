"""公开多机位深蹲数据集 -> 归一化窗口，供 train.py / audit.py 直接验收。

与 dataset.py 完全相同的四步归一化、滑窗、正例定义，只是数据来源换成：
    _data_calib/public_labels/error_<task>.json   (标签, Fitness-AQA 时间段格式)
    _data_calib/public_labels/splits/*.json       (按 clip 的 train/val/test)
    _data_calib/skeleton_public/<clip_id>.npz     (extract.py 抽出的骨架)
输出仍写到 _data/windows_<task>_{split}.npz，train.py / audit.py 无需改动即可读。

用法：
    python skeleton/dataset_public.py shallow_squat
    python skeleton/dataset_public.py forward_lean
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import normalize, make_windows, resample, WIN  # noqa: E402

LABELS_DIR = BASE / "_data_calib" / "public_labels"
SKEL_DIR = BASE / "_data_calib" / "skeleton_public"
OUT_DIR = BASE / "_data"


def load_labels(task):
    p = LABELS_DIR / f"error_{task}.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {k: [(float(a), float(b)) for a, b in (v or [])] for k, v in raw.items()}


def load_splits():
    out = {}
    for name in ("train", "val", "test"):
        for k in json.loads((LABELS_DIR / "splits" / f"{name}_keys.json").read_text(encoding="utf-8")):
            out[str(k)] = name
    return out


def frame_labels(t, spans):
    y = np.zeros(len(t), dtype=np.float32)
    for a, b in spans:
        y[(t >= a) & (t <= b)] = 1.
    return y


def build(task="shallow_squat", verbose=True):
    labels = load_labels(task)
    splits = load_splits()
    data = {"train": [], "val": [], "test": []}
    meta = []
    keys = [k for k in sorted(labels) if splits.get(k)]
    for i, key in enumerate(keys, 1):
        p = SKEL_DIR / f"{key}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        t = z["t"].astype(np.float32)
        world = z["world"].astype(np.float32)
        vis = z["vis"].astype(np.float32)
        frontal = z["frontal"].astype(np.float32)
        norm, valid = normalize(world.copy(), vis)
        y = frame_labels(t, labels[key])
        wins = make_windows(norm, vis, frontal, y)
        if not wins:
            continue
        split = splits[key]
        for w, f, yr, ymax in wins:
            data[split].append((w, f, yr, ymax, key))
        meta.append({"key": key, "split": split, "windows": len(wins), "pos": int(y.sum())})
        if verbose and i % 20 == 0:
            print(f"  {i}/{len(keys)} {key} windows={len(wins)}", flush=True)
    return data, meta


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "shallow_squat"
    data, meta = build(task)
    print()
    for split in ("train", "val", "test"):
        rows = data[split]
        if not rows:
            print(f"{split}: 空")
            continue
        X = np.stack([r[0] for r in rows])
        face = np.array([r[1] if np.isfinite(r[1]) else .5 for r in rows], np.float32)
        y = np.array([1. if r[2] >= .3 else 0. for r in rows], np.float32)
        deg = np.degrees(np.arccos(np.clip(np.median(face), 0, 1)))
        print(f"{split}: {len(rows)} 窗口 X{X.shape} 正例 {y.mean():.1%} 机位中位 {deg:.0f}°")
        np.savez_compressed(OUT_DIR / f"windows_{task}_{split}.npz",
                            X=X.astype(np.float16), face=face, y=y,
                            clip=np.array([r[4] for r in rows]))
    print(f"\n片段 {len(meta)}，有错片段 {sum(1 for m in meta if m['pos']>0)}")


if __name__ == "__main__":
    main()
