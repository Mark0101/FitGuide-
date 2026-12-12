"""批量抽骨架 —— 与线上 `_v061/backend/pose_engine.py` 完全同参数、同算法。

为什么必须同参数：训练用的骨架和线上推理的骨架一旦不是同一条路径，
模型学到的东西和线上看到的东西就不是一回事，效果会打折且查不出原因。

线上参数（`pose_engine.py:242`）：
    Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=.55,
         enable_segmentation=False)
    长边 > 768 时 INTER_AREA 缩放到 768
    边缘关节（x/y 落在 [.015,.985] 之外）可见度强制为 0

机位估算与 `_v061/backend/view_guide.py` 保持一致：
    肩轴(11,12) 与髋轴(23,24) 各自的水平分量单位向量取平均，
    ratio = |x| / |(x,z)|，1 正对镜头，0 完全侧身；facing = acos(ratio)
    轴几乎竖直（水平占比 < .35）或任一端点可见度 < .55 时判为不可信

用法：
    python skeleton/extract.py --videos _data/videos_squat --out _data/skeleton
    python skeleton/extract.py --limit 20 --workers 1      # 先小批量验证
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import cv2
import numpy as np

cv2.setNumThreads(1)

LONG_SIDE = 768
MIN_DET = .55
MIN_VIS = .55
MIN_AXIS_RATIO = .35
EDGE = .015

# 站立判定：膝屈曲角小于该值（伸直为 0°）。只用来挑"该看机位的帧"。
STAND_BEND = 18.0
MIN_STAND_FRAMES = 5

# 机位分带，与 backend/view_profiles.json 的 bands 同义
BANDS = (("front", 0., 30.), ("oblique", 30., 62.),
         ("side", 62., 85.), ("over", 85., 181.))

_pose = None


def _init_worker():
    global _pose
    import mediapipe as mp
    _pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                  min_detection_confidence=MIN_DET,
                                  enable_segmentation=False)


def _transverse(world, vis):
    """单位水平肩髋轴；不可信时返回 None。"""
    parts = []
    for right, left in ((12, 11), (24, 23)):
        if min(float(vis[right]), float(vis[left])) < MIN_VIS:
            continue
        dx = float(world[right][0]) - float(world[left][0])
        dz = float(world[right][2]) - float(world[left][2])
        dy = float(world[right][1]) - float(world[left][1])
        horizontal = math.hypot(dx, dz)
        if horizontal < 1e-6 or horizontal < MIN_AXIS_RATIO * math.hypot(horizontal, dy):
            continue
        parts.append((dx / horizontal, dz / horizontal))
    if not parts:
        return None
    sx = sum(p[0] for p in parts) / len(parts)
    sz = sum(p[1] for p in parts) / len(parts)
    norm = math.hypot(sx, sz)
    return (sx / norm, sz / norm) if norm > 1e-6 else None


def _axis_ratio(world, vis):
    axis = _transverse(world, vis)
    return None if axis is None else min(1., abs(axis[0]))


def _knee_bend(world):
    """每帧膝屈曲角，0 表示完全伸直。两腿取较大的屈曲量（保守）。"""
    best = np.zeros(len(world), dtype=np.float32)
    for side in (0, 1):
        h, k, a = world[:, 23 + side], world[:, 25 + side], world[:, 27 + side]
        u, v = k - h, a - k
        nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        cos = np.sum(u * v, axis=1) / np.maximum(nu * nv, 1e-9)
        bend = 180. - np.degrees(np.arccos(np.clip(cos, -1., 1.)))
        bend[(nu < 1e-6) | (nv < 1e-6)] = np.nan
        best = np.fmax(best, np.nan_to_num(bend, nan=0.).astype(np.float32))
    return best


def _band(facing):
    for name, lo, hi in BANDS:
        if lo <= facing < hi:
            return name
    return "over"


def extract_one(job):
    """抽一段视频。返回 (key, status, record)。"""
    path, out_dir, key = job
    dst = os.path.join(out_dir, key + ".npz")
    if os.path.exists(dst) and os.path.getsize(dst) > 1024:
        try:
            old = np.load(dst, allow_pickle=True)
            return key, "skip", json.loads(str(old["meta"]))
        except Exception:
            pass  # 文件损坏，重抽

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return key, "failed", {"error": "cannot open"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    ts, xys, viss, worlds = [], [], [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if max(h, w) > LONG_SIDE:
            r = LONG_SIDE / max(h, w)
            frame = cv2.resize(frame, (max(1, int(w * r)), max(1, int(h * r))),
                               interpolation=cv2.INTER_AREA)
        res = _pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks and res.pose_landmarks:
            img = res.pose_landmarks.landmark
            world = np.array([(p.x, p.y, p.z) for p in res.pose_world_landmarks.landmark],
                             dtype=np.float32)
            vis = np.array([p.visibility if EDGE < p.x < 1 - EDGE and EDGE < p.y < 1 - EDGE
                            else 0.0 for p in img], dtype=np.float32)
            xy = np.array([[p.x * w, p.y * h] for p in img], dtype=np.float32)
        else:
            world = np.full((33, 3), np.nan, dtype=np.float32)
            vis = np.zeros(33, dtype=np.float32)
            xy = np.full((33, 2), np.nan, dtype=np.float32)
        ts.append(idx / fps)
        xys.append(xy)
        viss.append(vis)
        worlds.append(world)
        idx += 1
    cap.release()
    if idx == 0:
        return key, "failed", {"error": "no frames"}

    world = np.array(worlds)
    vis = np.array(viss)
    detected = ~np.isnan(world[:, 11, 0])

    frontal = np.full(idx, np.nan, dtype=np.float32)
    for i in range(idx):
        if detected[i]:
            r = _axis_ratio(world[i], vis[i])
            if r is not None:
                frontal[i] = r
    bend = _knee_bend(world)
    stand = (bend < STAND_BEND) & np.isfinite(frontal)
    basis = frontal[stand] if int(stand.sum()) >= MIN_STAND_FRAMES else frontal[np.isfinite(frontal)]

    record = {
        "frames": idx,
        "fps": round(float(fps), 2),
        "duration": round(idx / float(fps), 2),
        "detected": int(detected.sum()),
        "detect_ratio": round(float(detected.mean()), 4),
        "viewed": int(np.isfinite(frontal).sum()),
        "stand_ratio": round(float(stand.mean()), 4),
    }
    if basis.size:
        facing = np.degrees(np.arccos(np.clip(basis, 0., 1.)))
        record["facing"] = round(float(np.median(facing)), 1)
        record["band"] = _band(record["facing"])
        record["facing_p10"] = round(float(np.percentile(facing, 10)), 1)
        record["facing_p90"] = round(float(np.percentile(facing, 90)), 1)
    else:
        record["facing"] = None
        record["band"] = "unknown"

    np.savez_compressed(dst, t=np.array(ts, np.float32), xy=np.array(xys, np.float32),
                        vis=vis.astype(np.float32), world=world,
                        frontal=frontal, bend=bend.astype(np.float32),
                        fps=np.float32(fps), meta=np.array(json.dumps(record)))
    return key, "ok", record


def summarize(records, split_of):
    """把每段记录汇总成 1 号线的交付报告。"""
    total = len(records)
    ok = [r for r in records if r["status"] in ("ok", "skip") and r.get("frames")]
    frames = sum(r["frames"] for r in ok)
    detect = [r["detect_ratio"] for r in ok]

    def stat(vals, q):
        return round(float(np.percentile(vals, q)), 3) if vals else None

    bands = Counter(r.get("band", "unknown") for r in ok)
    report = {
        "clips_total": total,
        "clips_ok": len(ok),
        "clips_failed": [r for r in records if r["status"] == "failed"],
        "frames_total": frames,
        "detect_ratio": {
            "overall": round(sum(r["detected"] for r in ok) / max(frames, 1), 4),
            "p10": stat(detect, 10), "p50": stat(detect, 50), "p90": stat(detect, 90),
            "below_50pct": sum(1 for d in detect if d < .5),
        },
        "duration": {"p50": stat([r["duration"] for r in ok], 50),
                     "p90": stat([r["duration"] for r in ok], 90)},
        "view_band": {k: {"n": v, "pct": round(100. * v / max(len(ok), 1), 1)}
                      for k, v in bands.most_common()},
        "unviewable": sum(1 for r in ok if r.get("facing") is None),
    }
    by_split = {}
    for name in ("train", "val", "test"):
        keys = [k for k, s in split_of.items() if s == name]
        rows = [r for r in records if r.get("key") in keys and r["status"] in ("ok", "skip")]
        if not rows:
            continue
        sub = Counter(r.get("band", "unknown") for r in rows)
        by_split[name] = {
            "clips": len(rows),
            "detect_p50": stat([r["detect_ratio"] for r in rows], 50),
            "view_band": {k: round(100. * v / len(rows), 1) for k, v in sub.most_common()},
        }
    report["by_split"] = by_split
    return report


def load_splits(path):
    split_of = {}
    if not path or not os.path.isdir(path):
        return split_of
    for name in ("train", "val", "test"):
        f = os.path.join(path, name + "_keys.json")
        if os.path.exists(f):
            with open(f, encoding="utf-8-sig") as fh:
                for key in json.load(fh):
                    split_of[str(key)] = name
    return split_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="_data/videos_squat")
    ap.add_argument("--out", default="_data/skeleton")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", default="faqa/labels/Fitness-AQA_dataset_release/"
                                      "Squat/Labeled_Dataset/Splits")
    args = ap.parse_args()

    files = []
    for root, _, names in os.walk(args.videos):
        for n in names:
            if n.lower().endswith((".mp4", ".avi", ".mov", ".webm")):
                files.append(os.path.join(root, n))
    files.sort()
    if args.limit:
        files = files[:args.limit]
    if not files:
        sys.exit(f"没找到视频：{args.videos}")
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(files)} 段视频，{args.workers} 进程 → {args.out}", flush=True)

    jobs = [(p, args.out, os.path.splitext(os.path.basename(p))[0]) for p in files]
    t0 = time.time()
    records = []
    with Pool(args.workers, initializer=_init_worker) as pool:
        for i, (key, status, rec) in enumerate(pool.imap_unordered(extract_one, jobs), 1):
            rec = dict(rec or {})
            rec.update(key=key, status=status)
            records.append(rec)
            if i % 20 == 0 or i == len(jobs):
                rate = i / max(time.time() - t0, 1e-6)
                print(f"  {i}/{len(jobs)}  {time.time()-t0:.0f}s  {rate:.1f} 段/s", flush=True)

    split_of = load_splits(args.splits)
    report = summarize(records, split_of)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({r["key"]: r for r in records}, f, ensure_ascii=False, indent=0)

    d = report["detect_ratio"]
    print(f"\n完成 {report['clips_ok']}/{report['clips_total']} 段，{report['frames_total']} 帧，"
          f"用时 {time.time()-t0:.0f}s")
    print(f"检出率 整体 {d['overall']:.1%}（p10 {d['p10']:.1%} / p50 {d['p50']:.1%} / p90 {d['p90']:.1%}）"
          f"，低于 50% 的片段 {d['below_50pct']} 段")
    print("机位分布 " + "，".join(f"{k} {v['n']} 段({v['pct']}%)" for k, v in report["view_band"].items()))
    if report["unviewable"]:
        print(f"无法判断机位 {report['unviewable']} 段")
    for name, row in report["by_split"].items():
        print(f"  {name}: {row['clips']} 段，检出 p50 {row['detect_p50']:.1%}")


if __name__ == "__main__":
    main()
