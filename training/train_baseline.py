"""Train one leakage-safe random-forest baseline per Fitness-AQA error label."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline

from .fitness_aqa import EXERCISE_ERRORS, EXERCISE_NAMES, load_manifest
from .pose_features import cache_name, QUALITY_MIN


def positive_probability(model, values):
    probabilities = model.predict_proba(values)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(values))
    return probabilities[:, classes.index(1)]


def metrics(labels, probabilities, threshold=.5):
    labels = np.asarray(labels, dtype=int)
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    result = {
        "samples": int(len(labels)),
        "positive": int(labels.sum()),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "roc_auc": None,
    }
    if len(np.unique(labels)) == 2:
        result["roc_auc"] = float(roc_auc_score(labels, probabilities))
    return result


def choose_threshold(labels, probabilities):
    """Lock a cautious operating point on validation only; abstain if none qualifies."""
    candidates = []
    for threshold in np.linspace(.05, 1, 96):
        prediction = np.asarray(probabilities) >= threshold
        predicted = int(prediction.sum())
        true_positive = int(np.sum(prediction & (np.asarray(labels) == 1)))
        p = true_positive / predicted if predicted else 0
        r = true_positive / np.sum(labels) if np.sum(labels) else 0
        if p >= .8 and predicted >= 5:
            score = 1.25*p*r/(.25*p+r) if r else 0
            candidates.append((score, threshold))
    return float(max(candidates)[1]) if candidates else 1.01


def _load_features(rows, cache_dir):
    features, coverages, summary_names = [], [], None
    for sample_id in rows["sample_id"]:
        path = Path(cache_dir)/cache_name(sample_id)
        if not path.exists():
            raise FileNotFoundError(f"缺少特征缓存: {path}，请先运行 training.extract_features")
        with np.load(path, allow_pickle=False) as cached:
            features.append(cached["summary"])
            if 'quality_codes' in cached:
                qualities = dict(zip(cached['quality_codes'].tolist(), cached['quality_values'].tolist()))
                coverages.append(float(qualities[rows['error_code'].iloc[0]]))
            else:
                coverages.append(float(cached["coverage"]))
            current_names = cached["summary_names"].tolist()
            if summary_names is None:
                summary_names = current_names
            elif current_names != summary_names:
                raise ValueError("特征缓存版本不一致，请重新提取")
    return np.asarray(features), np.asarray(coverages), summary_names


def train_models(df, cache_dir, output_dir, seed=42, trees=300):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir/"split_manifest.csv", index=False, encoding="utf-8-sig")
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "seed": seed,
              "tasks": [], "skipped": []}
    for exercise, error_code in [(e, err) for e, errors in EXERCISE_ERRORS.items() for err in errors]:
        task = df[(df["exercise"] == exercise) & (df["error_code"] == error_code)].copy()
        if task.empty:
            report["skipped"].append({"exercise": exercise, "error_code": error_code, "reason": "清单中没有样本"})
            continue
        requested = {split: int((task['split'] == split).sum()) for split in ('train','valid','test')}
        available = task["sample_id"].map(lambda sample_id: (Path(cache_dir)/cache_name(sample_id)).exists())
        excluded = task.loc[~available]
        excluded_summary = {
            split: {"samples": int((excluded["split"] == split).sum()),
                    "positive": int(excluded.loc[excluded["split"] == split, "label"].sum())}
            for split in ("train", "valid", "test")
        }
        task = task.loc[available].copy()
        if task.empty:
            report["skipped"].append({"exercise": exercise, "error_code": error_code,
                                      "reason": "没有成功提取姿态的样本", "excluded": excluded_summary})
            continue
        features, coverages, names = _load_features(task, cache_dir)
        task["coverage"] = coverages
        rejected = task[task['coverage'] < QUALITY_MIN]
        rejection_rows = pd.concat([excluded.assign(reason='missing_pose_features'),
                                    rejected.assign(reason='required_joints_not_visible')])
        rejection_rows.to_csv(output_dir/f'{exercise}_{error_code.lower()}_rejected.csv',
                              index=False, encoding='utf-8-sig')
        quality_excluded = {split: {'samples': int((rejected['split'] == split).sum()),
            'positive': int(rejected.loc[rejected['split'] == split, 'label'].sum())}
            for split in ('train', 'valid', 'test')}
        accepted = coverages >= QUALITY_MIN
        features, coverages = features[accepted], coverages[accepted]
        task = task.loc[accepted].copy()
        labels = task["label"].to_numpy(dtype=int)
        train = task["split"] == "train"
        valid = task["split"] == "valid"
        test = task["split"] == "test"
        if len(np.unique(labels[train])) < 2:
            report["skipped"].append({"exercise": exercise, "error_code": error_code,
                                      "reason": "训练集只有一个类别"})
            continue
        model = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=trees, min_samples_leaf=2, class_weight="balanced", n_jobs=-1,
            random_state=seed))
        model.fit(features[train], labels[train])
        threshold = choose_threshold(labels[valid], positive_probability(model, features[valid])) if valid.any() else 1.01
        majority = DummyClassifier(strategy="most_frequent").fit(features[train], labels[train])
        result = {"exercise": exercise, "exercise_name": EXERCISE_NAMES[exercise],
                  "error_code": error_code, "feature_count": len(names),
                  "evaluation_scope": "仅含提取成功且任务必需关节可见帧比例至少45%的样本",
                  "source_type": sorted(task['source_type'].unique().tolist()),
                  "samples_requested": requested,
                  "quality_min": QUALITY_MIN, "threshold": threshold,
                  "validation_precision_target": .8,
                  "cautious_feedback_enabled": threshold <= 1,
                  "excluded_low_quality": quality_excluded,
                  "excluded_missing_features": excluded_summary,
                  "groups": {split: int(task.loc[task["split"] == split, "group_id"].nunique())
                             for split in ("train", "valid", "test")},
                  "metrics": {}}
        prediction_frames = []
        for split, mask in (("train", train), ("valid", valid), ("test", test)):
            if not mask.any():
                result["metrics"][split] = {"error": "没有样本"}
                continue
            probability = positive_probability(model, features[mask])
            majority_probability = positive_probability(majority, features[mask])
            result["metrics"][split] = {
                "random_forest": metrics(labels[mask], probability),
                "cautious_feedback": metrics(labels[mask], probability, threshold),
                "majority_baseline": metrics(labels[mask], majority_probability),
            }
            prediction_frames.append(pd.DataFrame({
                "sample_id": task.loc[mask, "sample_id"].to_numpy(),
                "group_id": task.loc[mask, "group_id"].to_numpy(),
                "split": split, "label": labels[mask], "probability": probability,
                "prediction": (probability >= .5).astype(int),
                "cautious_prediction": (probability >= threshold).astype(int), "coverage": coverages[mask],
            }))
        artifact = {"model": model, "exercise": exercise, "error_code": error_code,
                    "summary_names": names, "threshold": threshold, "quality_min": QUALITY_MIN,
                    "quality_error_code": error_code, "format_version": 2,
                    "dataset": "Fitness-AQA", "usage": "non-commercial research; verify dataset license"}
        model_name = f"{exercise}_{error_code.lower()}_rf.joblib"
        joblib.dump(artifact, output_dir/model_name)
        result["model_file"] = model_name
        pd.concat(prediction_frames).to_csv(output_dir/f"{exercise}_{error_code.lower()}_predictions.csv",
                                           index=False, encoding="utf-8-sig")
        report["tasks"].append(result)
        (output_dir/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        test_metrics = result["metrics"].get("test", {}).get("random_forest")
        if test_metrics:
            print(f"{exercise}/{error_code}: test F1={test_metrics['f1']:.3f}, "
                  f"recall={test_metrics['recall']:.3f}, n={test_metrics['samples']}")
    report["tasks_trained"] = len(report["tasks"])
    (output_dir/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Fitness-AQA 随机森林基线训练")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=300)
    args = parser.parse_args()
    df = load_manifest(args.manifest, check_paths=False, seed=args.seed)
    report = train_models(df, args.cache_dir, args.output_dir, seed=args.seed, trees=args.trees)
    print(f"完成 {report['tasks_trained']} 个模型；报告: {Path(args.output_dir)/'report.json'}")


if __name__ == "__main__":
    main()
