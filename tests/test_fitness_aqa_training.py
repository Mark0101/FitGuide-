from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from training.feedback import build_feedback
from training.fitness_aqa import assign_splits, validate_manifest
from training.pose_features import SEQUENCE_NAMES, build_sequence, cache_name, summarize, task_coverage
from training.train_baseline import train_models, choose_threshold


def manifest_row(sample="sample_1", group="group_1", error="KIE", split="", label=1):
    return {"sample_id": sample, "exercise": "BackSquat", "error_code": error,
            "label": label, "group_id": group, "source_path": "unused",
            "source_type": "frames", "split": split}


class ManifestTest(unittest.TestCase):
    def test_canonical_labels_and_splits(self):
        df = pd.DataFrame([manifest_row(f"s{i}", f"g{i}", label=i % 2) for i in range(20)])
        clean = validate_manifest(df, check_paths=False)
        self.assertEqual(set(clean["exercise"]), {"squat"})
        split = assign_splits(clean, seed=7)
        self.assertEqual(set(split["split"]), {"train", "valid", "test"})
        self.assertTrue((split.groupby("group_id")["split"].nunique() == 1).all())

    def test_rejects_leakage_and_wrong_task(self):
        rows = [manifest_row("a", "same", split="train"), manifest_row("b", "same", split="test")]
        with self.assertRaisesRegex(ValueError, "泄漏"):
            validate_manifest(pd.DataFrame(rows), check_paths=False)
        with self.assertRaisesRegex(ValueError, "不匹配"):
            validate_manifest(pd.DataFrame([manifest_row(error="Lumbar")]), check_paths=False)

    def test_official_splits_may_differ_between_independent_error_tasks(self):
        rows = [manifest_row("a", "same", error="KIE", split="train"),
                manifest_row("a", "same", error="KFE", split="test")]
        clean = validate_manifest(pd.DataFrame(rows), check_paths=False)
        self.assertEqual(len(clean), 2)

    def test_cache_name_is_safe_and_unique(self):
        self.assertNotEqual(cache_name("../a/1"), cache_name("../a/2"))
        self.assertNotIn("..", cache_name("../a/1"))


class FeatureTest(unittest.TestCase):
    def test_missing_legs_cannot_pass_squat_quality_gate(self):
        visible = np.ones((10, 33))
        visible[:, 23:] = 0
        self.assertEqual(task_coverage(visible, 'KIE'), 0)
        self.assertEqual(task_coverage(visible, 'KFE'), 0)
        self.assertEqual(task_coverage(visible, 'Elbow'), 1)

    def test_cautious_threshold_abstains_without_validation_evidence(self):
        self.assertGreater(choose_threshold([0]*10, [.9]*10), 1)
        labels = [0]*10 + [1]*10
        probabilities = [.2]*10 + [.8]*10
        threshold = choose_threshold(labels, probabilities)
        self.assertGreater(threshold, .2)
        self.assertLessEqual(threshold, .8)

    def test_synthetic_pose_features_are_finite(self):
        positions = np.zeros((10, 33, 3), dtype=np.float32)
        positions[:, [23, 24], 0] = [-.2, .2]
        positions[:, [11, 12], 0] = [-.2, .2]
        positions[:, [11, 12], 1] = 1
        positions[:, [13, 14, 25, 26], 1] = .5
        positions[:, [15, 16, 27, 28], 1] = 0
        raw = {"positions": positions, "visibility": np.ones((10, 33), dtype=np.float32)}
        sequence, coverage = build_sequence(raw, target_length=16)
        self.assertEqual(sequence.shape, (16, len(SEQUENCE_NAMES)))
        self.assertEqual(coverage, 1)
        summary, names = summarize(sequence)
        self.assertEqual(len(summary), len(names))
        self.assertTrue(np.isfinite(summary).all())

    def test_synthetic_training_executes_without_claiming_dataset_results(self):
        rng = np.random.default_rng(5)
        rows = [manifest_row(f"s{i}", f"g{i}", label=i % 2) for i in range(30)]
        df = assign_splits(validate_manifest(pd.DataFrame(rows), check_paths=False), seed=3)
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)/"cache"
            output = Path(directory)/"models"
            cache.mkdir()
            for i in range(30):
                summary = rng.normal(size=(4,)).astype(np.float32)
                summary[0] += (i % 2)*3
                np.savez_compressed(cache/cache_name(f"s{i}"), summary=summary, coverage=0 if i == 0 else .9,
                                    summary_names=["a", "b", "c", "d"])
            report = train_models(df, cache, output, seed=3, trees=10)
            self.assertEqual(report["tasks_trained"], 1)
            self.assertTrue((output/"squat_kie_rf.joblib").exists())
            self.assertTrue((output/"report.json").exists())
            self.assertEqual(sum(v['samples'] for v in report['tasks'][0]['excluded_low_quality'].values()), 1)


class FeedbackTest(unittest.TestCase):
    def test_feedback_and_low_coverage(self):
        low = build_feedback("barbell_row", {"Lumbar": .9}, coverage=.2)
        self.assertEqual(low["status"], "insufficient_pose")
        result = build_feedback("squat", {"KIE": .8}, coverage=.9)
        self.assertEqual(result["messages"][0]["error_code"], "KIE")


if __name__ == "__main__":
    unittest.main()
