"""Convert the official Fitness-AQA labels and splits into the FitGuide manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .fitness_aqa import validate_manifest


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def binary_label(value, source_id):
    if isinstance(value, int) and value in (0, 1):
        return value
    if isinstance(value, list):
        return int(bool(value))
    raise ValueError(f"不支持的标签值: {source_id}={value!r}")


def build_manifest(data_root):
    root = Path(data_root)
    rows = []
    audit = {"dataset": "Fitness-AQA", "label_conversion": {}, "tasks": [], "unassigned": {}}
    audit["label_conversion"] = {
        "image": "官方 0/1 标签保持不变",
        "video": "错误时间段列表为空时为 0，非空时为 1；第一版不预测具体起止时间",
    }

    def add_task(exercise, error_code, label_path, split_paths, source_path, group_parts):
        labels = load_json(label_path)
        split_maps = {split: set(load_json(path)) for split, path in split_paths.items()}
        assigned = {}
        for split, source_ids in split_maps.items():
            for source_id in source_ids:
                if source_id in assigned:
                    raise ValueError(f"{exercise}/{error_code}: {source_id} 同时出现在多个集合")
                assigned[source_id] = split
        missing_labels = sorted(set(assigned) - set(labels))
        if missing_labels:
            raise ValueError(f"{exercise}/{error_code}: 划分中的样本缺少标签，例如 {missing_labels[:3]}")
        unassigned = sorted(set(labels) - set(assigned))
        audit["unassigned"][f"{exercise}/{error_code}"] = len(unassigned)
        task_summary = {"exercise": exercise, "error_code": error_code,
                        "official_labels": len(labels), "used_samples": len(assigned), "splits": {}}
        for source_id, split in assigned.items():
            label = binary_label(labels[source_id], source_id)
            group_id = "_".join(source_id.split("_")[:group_parts])
            rows.append({
                "sample_id": f"{exercise}:{source_id}", "exercise": exercise,
                "error_code": error_code, "label": label,
                "group_id": f"{exercise}:{group_id}",
                "source_path": source_path(source_id),
                "source_type": "video" if source_path(source_id).lower().endswith(".mp4") else "image",
                "split": split,
            })
        for split in ("train", "valid", "test"):
            selected = [row for row in rows if row["exercise"] == exercise and
                        row["error_code"] == error_code and row["split"] == split]
            task_summary["splits"][split] = {
                "samples": len(selected), "positive": sum(row["label"] for row in selected),
                "groups": len({row["group_id"] for row in selected}),
            }
        audit["tasks"].append(task_summary)

    row = root/"BarbellRow/Labeled_Dataset"
    for error_code, stem, split_dir in (
        ("Lumbar", "labels_lumbar_error.json", "Splits_Lumbar_Error"),
        ("TorsoAngle", "labels_torso_angle_error.json", "Splits_TorsoAngle_Error"),
    ):
        add_task("barbell_row", error_code, row/"Labels"/stem,
                 {split: row/"Splits"/split_dir/f"{name}_ids.json"
                  for split, name in (("train", "train"), ("valid", "val"), ("test", "test"))},
                 lambda source_id: f"BarbellRow/Labeled_Dataset/media/barbellrow_images_raw/{source_id}.jpg", 2)

    ohp = root/"OHP/Labeled_Dataset"
    for error_code, filename in (("Elbow", "error_elbows.json"), ("Knees", "error_knees.json")):
        add_task("overhead_press", error_code, ohp/"Labels"/filename,
                 {split: ohp/"Splits"/f"{name}_keys.json"
                  for split, name in (("train", "train"), ("valid", "val"), ("test", "test"))},
                 lambda source_id: f"OHP/Labeled_Dataset/media/videos/{source_id}.mp4", 1)

    squat = root/"Squat/Labeled_Dataset"
    for error_code, filename in (("KIE", "error_knees_inward.json"), ("KFE", "error_knees_forward.json")):
        add_task("squat", error_code, squat/"Labels"/filename,
                 {split: squat/"Splits"/f"{name}_keys.json"
                  for split, name in (("train", "train"), ("valid", "val"), ("test", "test"))},
                 lambda source_id: f"Squat/Labeled_Dataset/media/videos/{source_id}.mp4", 1)

    shallow = squat/"Shallow_Squat_Error_Dataset"
    add_task("squat", "SS", shallow/"labels_shallow_depth.json",
             {split: shallow/"splits"/f"{name}_ids.json"
              for split, name in (("train", "train"), ("valid", "val"), ("test", "test"))},
             lambda source_id: f"Squat/Labeled_Dataset/Shallow_Squat_Error_Dataset/media/crops_unaligned/{source_id}.jpg", 2)

    frame = pd.DataFrame(rows)
    clean = validate_manifest(frame, data_root=root, check_paths=True)
    return clean, audit


def main():
    parser = argparse.ArgumentParser(description="解析 Fitness-AQA 官方标签、媒体路径和官方数据划分")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame, audit = build_manifest(args.data_root)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    audit_path = output.with_name("data_audit.json")
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"清单: {output}")
    print(f"标签行: {len(frame)}；唯一样本: {frame['sample_id'].nunique()}")
    for task in audit["tasks"]:
        counts = {split: values["samples"] for split, values in task["splits"].items()}
        positives = sum(values["positive"] for values in task["splits"].values())
        print(task["exercise"], task["error_code"], "samples", counts, "positive", positives)
    print(f"审计: {audit_path}")


if __name__ == "__main__":
    main()
