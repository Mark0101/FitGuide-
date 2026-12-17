"""把公开多机位深蹲数据集(Mendeley 10.17632/kgbb3yn47p.3)的逐次 fault 标注
转成 skeleton 工具链可读的 Fitness-AQA 风格时间段标签 + 按人划分。

为什么用这个数据集：验收标准要求"机位受控、错误位置随机、按片段划分"。
该数据集提供 front/side/diagonal 三机位、按 subject 划分、逐次 shallow_depth/
forward_lean 标注——比自建 45 段更大(25 人 136 段 1876 次)、且划分天然无泄漏。

可严格验收的任务：
    shallow_depth  380 正例(side/diagonal)，15 人分布 —— 主任务(对齐 3 号线 SS)
    forward_lean    72 正例 —— 辅任务(样本少，仅报告)
    knee_valgus      0 正例 —— 无法验收，明确跳过

输入： _data_calib/labels_raw.csv (从 MotionIQ GitHub API 取得)
输出： _data_calib/public_labels/
         error_shallow_squat.json   {"<clip_id>": [[起,止],...], ...}
         error_forward_lean.json
         splits/{train,val,test}_keys.json
         meta.csv  (每个 clip 的 subject/view/quality/split/reps/正例数)
划分： heldout 5 人 -> test；train 20 人按 subject 8:2 -> train:val(固定种子)。
      key 粒度 = clip_id(整段视频)，保证 train/val/test 片段交集 = 0。
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "_data_calib" / "labels_raw.csv"
OUT = BASE / "_data_calib" / "public_labels"
SEED = 20261217

TASK_COL = {"shallow_squat": "shallow_depth", "forward_lean": "forward_lean"}


def main() -> None:
    rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "splits").mkdir(exist_ok=True)

    # ---- 按 subject 划分：heldout->test，train 20 人 8:2 -> train/val ----
    heldout = sorted({r["subject_id"] for r in rows if r["split"] == "heldout"})
    train_subs = sorted({r["subject_id"] for r in rows if r["split"] == "train"})
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(train_subs))
    n_val = max(1, round(len(train_subs) * 0.2))
    val_subs = set(train_subs[i] for i in perm[:n_val])
    train_subs_set = set(train_subs) - val_subs
    subj_split = {}
    for s in train_subs_set:
        subj_split[s] = "train"
    for s in val_subs:
        subj_split[s] = "val"
    for s in heldout:
        subj_split[s] = "test"

    clip_info = {}
    for r in rows:
        cid = r["clip_id"]
        info = clip_info.setdefault(cid, {
            "subject": r["subject_id"], "view": r["view"],
            "quality": r["quality"], "duration": r["duration_s"],
            "n_frames": r["n_frames"], "reps": 0, "split": subj_split[r["subject_id"]],
        })
        info["reps"] += 1

    # ---- 逐任务：把 fault=1 的 rep 时间段写入标注 ----
    for task, col in TASK_COL.items():
        labels = defaultdict(list)
        for r in rows:
            if r[col] == "1":
                a = float(r["descent_start_s"])
                b = float(r["ascent_end_s"])
                labels[r["clip_id"]].append([round(a, 2), round(b, 2)])
        # 所有 clip 都要有键(空列表=该段无此错误)，对齐 Fitness-AQA 格式
        data = {cid: sorted(labels.get(cid, [])) for cid in sorted(clip_info)}
        (OUT / f"error_{task}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        n_pos = sum(len(v) for v in data.values())
        n_clips = sum(1 for v in data.values() if v)
        print(f"{task}: {n_pos} 正例 rep / {n_clips} 段有正例 / {len(data)} 段")

    # ---- 划分文件(按 clip_id) ----
    for split in ("train", "val", "test"):
        keys = sorted(cid for cid, info in clip_info.items() if info["split"] == split)
        (OUT / "splits" / f"{split}_keys.json").write_text(
            json.dumps(keys, ensure_ascii=False, indent=1), encoding="utf-8")
        npos = sum(1 for k in keys if clip_info[k]["quality"] == "bad")
        print(f"split {split}: {len(keys)} 段 (bad {npos}) / subjects "
              f"{len({clip_info[k]['subject'] for k in keys})}")

    # ---- meta.csv：抽取视频时需要 ----
    with open(OUT / "meta.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "subject", "view", "quality",
                                          "duration", "n_frames", "reps", "split", "filename"])
        w.writeheader()
        for cid, info in sorted(clip_info.items()):
            w.writerow({**info, "filename": cid + ".mp4"})

    # ---- 自检：划分交集 = 0 ----
    sets = {s: set(json.loads((OUT / "splits" / f"{s}_keys.json").read_text(encoding="utf-8")))
            for s in ("train", "val", "test")}
    inter = (sets["train"] & sets["val"]) | (sets["train"] & sets["test"]) | (sets["val"] & sets["test"])
    print(f"划分交集 = {len(inter)} -> {'PASS' if not inter else 'FAIL'}")
    print(f"输出目录: {OUT}")


if __name__ == "__main__":
    main()
