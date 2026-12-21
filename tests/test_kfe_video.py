import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from training.prepare_kfe_modelscope import prepare_samples
from training.train_kfe_video import (build_model, main, metrics, predict_video, read_clip,
                                      read_dataset, select_threshold, training_window, windows)


def write_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
    if not writer.isOpened():
        raise RuntimeError('Synthetic video encoder unavailable')
    for i in range(20):
        writer.write(np.full((48, 64, 3), i*10, dtype=np.uint8))
    writer.release()


class KFEVideoTests(unittest.TestCase):
    def test_positive_source_never_supplies_unverified_negatives(self):
        row = {'label': 1, 'duration': 8., 'intervals': [[4., 4.4]]}
        for seed in range(20):
            a, b = training_window(row, 2., random.Random(seed))
            self.assertGreater(min(b, 4.4)-max(a, 4.), 0)
        negative = {'label': 0, 'duration': 1., 'intervals': []}
        self.assertEqual(training_window(negative, 2., random.Random(0)), (0., 1.))

    def test_unlabelled_inference_windows_cover_entire_clip(self):
        self.assertEqual(windows(3.5, 2., 1.), [(0., 2.), (1., 3.), (1.5, 3.5)])
        self.assertEqual(windows(.4, 2., 1.), [(0., .4)])
        with self.assertRaises(ValueError):
            windows(3., 1., 2.)

    def test_no_calibrated_threshold_does_not_mean_normal(self):
        predictions = [{'label': label, 'score': score} for label, score in [(0, .9), (1, .8), (0, .7), (1, .6)]]
        self.assertIsNone(select_threshold(predictions, minimum_predictions=2))
        result = metrics(predictions, None)
        self.assertIsNone(result['precision'])
        self.assertIsNone(result['recall'])
        self.assertIn('do not claim', result['message'])

    def test_threshold_uses_positive_class_precision_and_recall(self):
        rows = [{'label': 1, 'score': .9} for _ in range(12)]
        rows += [{'label': 0, 'score': .1} for _ in range(8)]
        cutoff = select_threshold(rows)
        self.assertEqual(cutoff, .9)
        self.assertEqual(metrics(rows, cutoff)['confusion_matrix'], {'tn': 8, 'fp': 0, 'fn': 0, 'tp': 12})

    def test_video_decode_preserves_order_and_full_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'clip.mp4'
            write_video(path)
            x = read_clip(path, 0., 2., 8, 32)
            self.assertEqual(tuple(x.shape), (3, 8, 32, 32))
            self.assertTrue(torch.isfinite(x).all())
            self.assertTrue(torch.all(x[:, 1:, 8:24, :] > x[:, :-1, 8:24, :]))
            # Top padding is identical in every frame; the body of the frame is not cut off.
            self.assertTrue(torch.equal(x[:, 0, :3, :], x[:, -1, :3, :]))

    def test_inference_does_not_need_error_intervals(self):
        class Constant(torch.nn.Module):
            def forward(self, x):
                return torch.zeros((len(x), 1), device=x.device)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'clip.mp4'
            write_video(path)
            score, segments = predict_video(Constant(), path, 2., {'seconds': 1., 'stride': .5, 'frames': 4, 'size': 32}, torch.device('cpu'))
            self.assertEqual(score, .5)
            self.assertEqual(len(segments), 3)
            self.assertEqual(segments[-1]['end'], 2.)

    def test_package_offsets_intervals_and_preserves_source_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fields = ['sample_id', 'error_code', 'group_id', 'split', 'label', 'export_label', 'start', 'end', 'duration', 'intervals', 'output_path', 'output_sha256', 'fps']
            rows = []
            for i in range(80):
                label = i % 2
                relative = 'video/'+str(i)+'.mp4'
                path = root/relative
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(str(i).encode())
                rows.append(dict(sample_id=f'squat:{i}_1', error_code='KFE', group_id=f'squat:{i}', split='train' if i < 70 else 'valid', label=label, export_label=label, start=10., end=12., duration=2., intervals='[[10.5, 11.0]]' if label else '[]', output_path=relative, output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), fps=10))
            with (root/'clip_manifest.csv').open('w', newline='', encoding='utf-8-sig') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            samples = prepare_samples(root)
            self.assertEqual(next(s['intervals'] for s in samples if s['label']), [[.5, 1.]])
            self.assertTrue(all(s['partition'] == 'external_validation' for s in samples if int(s['group'].split(':')[1]) >= 70))
            self.assertEqual(len({s['group'] for s in samples}), len(samples))

    def test_dataset_rejects_group_and_content_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for partition in ('fit', 'development', 'calibration', 'external_validation'):
                for label in (0, 1):
                    name = f'{partition}-{label}'
                    (root/name).write_bytes(name.encode())
                    rows.append(dict(id=name, group=name, partition=partition, label=label, path=name, duration=2., intervals=[[0., 1.]] if label else [], sha256=hashlib.sha256(name.encode()).hexdigest()))
            def save(data):
                (root/'dataset.json').write_text(json.dumps({'samples': data}))
            save(rows)
            self.assertEqual(len(read_dataset(root)['samples']), 8)
            bad = copy.deepcopy(rows)
            bad[2]['group'] = bad[0]['group']
            save(bad)
            with self.assertRaisesRegex(ValueError, 'group crosses'):
                read_dataset(root)
            bad = copy.deepcopy(rows)
            bad[2]['sha256'] = bad[0]['sha256']
            save(bad)
            with self.assertRaisesRegex(ValueError, 'content crosses'):
                read_dataset(root)

    def test_only_late_video_blocks_and_classifier_train(self):
        model = build_model(False)
        self.assertFalse(model.stem[0].weight.requires_grad)
        self.assertTrue(model.layer3[0].conv1[0][0].weight.requires_grad)
        self.assertTrue(model.fc.weight.requires_grad)
        self.assertEqual(model.fc.out_features, 1)

    def test_smoke_cannot_report_a_real_checkpoint_on_only_two_videos(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'dataset.json').write_bytes(b'{}')
            (root/'report.json').write_text('{}')
            checkpoint = {'config': {'smoke': False}, 'dataset_sha256': hashlib.sha256(b'{}').hexdigest()}
            with patch('training.train_kfe_video.read_dataset', return_value={'samples': []}), \
                 patch('torch.cuda.is_available', return_value=False), \
                 patch('torch.load', return_value=checkpoint):
                with self.assertRaisesRegex(ValueError, 'Evaluation mode must match'):
                    main(['evaluate', '--data', str(root), '--output', str(root), '--smoke'])


if __name__ == '__main__':
    unittest.main()
