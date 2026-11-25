"""Manifest validation and leakage-safe splits for the three target exercises."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

EXERCISE_ERRORS = {
    "squat": ("KIE", "KFE", "SS"),
    "barbell_row": ("Lumbar", "TorsoAngle"),
    "overhead_press": ("Elbow", "Knees"),
}
EXERCISE_NAMES = {
    "squat": "杠铃深蹲",
    "barbell_row": "杠铃划船",
    "overhead_press": "肩上推举",
}
ALIASES = {
    "backsquat": "squat",
    "back_squat": "squat",
    "squat": "squat",
    "barbellrow": "barbell_row",
    "barbell_row": "barbell_row",
    "overheadpress": "overhead_press",
    "overhead_press": "overhead_press",
}
REQUIRED_COLUMNS = (
    "sample_id", "exercise", "error_code", "label", "group_id",
    "source_path", "source_type", "split",
)
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = {"train", "valid", "test"}


def canonical_exercise(value):
    key = re.sub(r"[\s-]+", "_", str(value).strip().lower())
    compact = key.replace("_", "")
    return ALIASES.get(key, ALIASES.get(compact))


def _numeric_key(path):
    parts = re.split(r"(\d+)", path.stem)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def image_files(directory):
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(files, key=_numeric_key)


def validate_manifest(frame, data_root=None, check_paths=True):
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"清单缺少字段: {', '.join(sorted(missing))}")
    df = frame.loc[:, REQUIRED_COLUMNS].copy()
    for column in ("sample_id", "exercise", "error_code", "group_id", "source_path", "source_type", "split"):
        df[column] = df[column].fillna("").astype(str).str.strip()
    if (df[["sample_id", "group_id", "source_path", "source_type"]] == "").any().any():
        raise ValueError("sample_id、group_id、source_path 和 source_type 不能为空")
    canonical = df["exercise"].map(canonical_exercise)
    if canonical.isna().any():
        bad = sorted(df.loc[canonical.isna(), "exercise"].unique())
        raise ValueError(f"只支持杠铃深蹲、杠铃划船、肩上推举，收到: {bad}")
    df["exercise"] = canonical
    df["error_code"] = df["error_code"].str.strip().str.lower().map({
        "kie": "KIE", "kfe": "KFE", "ss": "SS", "lumbar": "Lumbar",
        "torsoangle": "TorsoAngle", "elbow": "Elbow", "knees": "Knees",
    })
    allowed = {(exercise, error) for exercise, errors in EXERCISE_ERRORS.items() for error in errors}
    invalid = [(r.exercise, r.error_code) for r in df.itertuples() if (r.exercise, r.error_code) not in allowed]
    if invalid:
        raise ValueError(f"动作与错误标签不匹配: {sorted(set(invalid))}")
    if df.duplicated(["sample_id", "error_code"]).any():
        raise ValueError("同一样本的同一错误标签出现重复行")
    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("label 只能是 0（无此错误）或 1（有此错误）")
    df["label"] = labels.astype(int)
    if not df["source_type"].isin(["frames", "video", "image"]).all():
        raise ValueError("source_type 只能是 frames、video 或 image")
    consistency = df.groupby("sample_id")[["exercise", "group_id", "source_path", "source_type"]].nunique()
    if (consistency > 1).any().any():
        raise ValueError("同一 sample_id 的动作、来源或分组信息不一致")
    split_values = set(df["split"])
    if split_values - (SPLITS | {""}):
        raise ValueError("split 只能为 train、valid、test 或留空")
    if split_values != {""}:
        if "" in split_values:
            raise ValueError("split 必须全部填写或全部留空")
        leakage = df.groupby(["exercise", "error_code", "group_id"])["split"].nunique()
        if (leakage > 1).any():
            raise ValueError("同一任务的 group_id 出现在多个数据集合，存在数据泄漏")
    if check_paths:
        if data_root is None:
            raise ValueError("检查路径时必须提供 data_root")
        root = Path(data_root)
        for source in df["source_path"].drop_duplicates():
            path = Path(source)
            path = path if path.is_absolute() else root/path
            if not path.exists():
                raise ValueError(f"找不到数据源: {path}")
    return df


def assign_splits(df, seed=42, valid_ratio=.15, test_ratio=.15):
    """Use supplied splits or split unique source/person groups exactly once."""
    if set(df["split"]) != {""}:
        return df.copy()
    groups = np.array(sorted(df["group_id"].unique()))
    if len(groups) < 3:
        raise ValueError("自动划分至少需要 3 个独立 group_id")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_test = max(1, int(round(len(groups)*test_ratio)))
    n_valid = max(1, int(round(len(groups)*valid_ratio)))
    if n_test+n_valid >= len(groups):
        n_test = n_valid = 1
    test_groups = set(groups[:n_test])
    valid_groups = set(groups[n_test:n_test+n_valid])
    result = df.copy()
    result["split"] = ["test" if g in test_groups else "valid" if g in valid_groups else "train"
                       for g in result["group_id"]]
    return result


def load_manifest(path, data_root=None, check_paths=True, seed=42):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    clean = validate_manifest(frame, data_root=data_root, check_paths=check_paths)
    return assign_splits(clean, seed=seed)
