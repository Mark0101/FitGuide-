import copy
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from training.prepare_kfe_pai_v2 import make_notebook, select_augmentations
from training.train_kfe_video_v2 import (VideoBags, aggregate_logits, duration_bin,
    fixed_windows, interval_loss, known_target, load_initial, main,
    partition_fingerprints, predict_video, read_v2_dataset, sha256)


def fixture(root, real_videos=False):
    rows = []
    for part in ('fit', 'development', 'calibration', 'external_validation'):
        for label in (0, 1):
            name = f'{part}_{label}'
            path = root/(name+'.mp4')
            if real_videos:
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
                if not writer.isOpened():
                    raise RuntimeError('Synthetic video encoder unavailable')
                for frame in range(20):
                    writer.write(np.full((48, 64, 3), frame*7+len(rows)*3, dtype=np.uint8))
                writer.release()
            else:
                path.write_bytes(name.encode())
            rows.append({'id': name, 'parent_id': name, 'augmentation': False,
                         'partition': part, 'group': name, 'label': label,
                         'label_name': 'KFE_error' if label else 'KFE_noerror',
                         'path': path.name, 'duration': 2., 'fps': 10.,
                         'intervals': [[.5, 1.]] if label else [], 'sha256': sha256(path),
                         'original_intervals': [[.5, 1.]] if label else [],
                         'export_start_in_original': 0., 'export_end_in_original': 2.})
    initial = root/'baseline_best.pt'
    initial.write_bytes(b'not used in a random-weight smoke test')
    data = {'protocol': 'kfe_video_v2', 'formal_test_included': False, 'samples': rows,
            'baseline_manifest_sha256': 'a'*64, 'initial_checkpoint_sha256': sha256(initial),
            'baseline_partition_fingerprints': partition_fingerprints(rows),
            'counts': {p: {'KFE_error': 1, 'KFE_noerror': 1} for p in (
                'fit', 'development', 'calibration', 'external_validation')}}
    (root/'dataset.json').write_text(json.dumps(data), encoding='utf-8')
    return data


def config():
    return {'seconds': 1., 'clip_count': 2, 'frames': 4, 'size': 32, 'seed': 42, 'top_k': 2}


class KFEVideoV2Tests(unittest.TestCase):
    def test_fixed_count_covers_short_and_long_without_labels(self):
        for duration in (.4, 1.9, 2., 2.5, 6., 10.):
            spans = fixed_windows(duration)
            self.assertEqual(len(spans), 6)
            self.assertEqual(spans[0][0], 0.)
            self.assertAlmostEqual(spans[-1][1], duration)
            self.assertTrue(all(b >= c for (_, b), (c, _) in zip(spans, spans[1:])))
        with self.assertRaisesRegex(ValueError, 'cover'):
            fixed_windows(15.)

    def test_positive_unannotated_time_is_unknown_and_sampled_frames_must_hit(self):
        positive = {'label': 1, 'duration': 6., 'fps': 30., 'intervals': [[3., 3.2]]}
        self.assertEqual(known_target(positive, 0., 2., 16), -1.)
        self.assertEqual(known_target(positive, 2., 4., 16), 1.)
        sparse = dict(positive, intervals=[[3.01, 3.02]])
        self.assertEqual(known_target(sparse, 2., 4., 4), -1.)
        self.assertEqual(known_target(dict(positive, label=0, intervals=[]), 0., 2., 16), 0.)

    def test_interval_loss_has_no_gradient_on_unknown_segments(self):
        logits = torch.tensor([[.2, .3, -.4]], requires_grad=True)
        loss = interval_loss(logits, torch.tensor([[-1., 1., 0.]])).sum()
        loss.backward()
        self.assertEqual(float(logits.grad[0, 0]), 0.)
        self.assertLess(float(logits.grad[0, 1]), 0.)
        self.assertGreater(float(logits.grad[0, 2]), 0.)

    def test_variants_rotate_without_increasing_parent_weight(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = fixture(root)
            fit = [r for r in data['samples'] if r['partition'] == 'fit']
            variant = dict(fit[0], id='variant', augmentation=True, path='variant.mp4')
            dataset = VideoBags(root, fit+[variant], config())
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset.weights, [1., 1.])
            seen = []
            def decode(path, *args, **kwargs):
                seen.append(Path(path).name)
                return torch.zeros(3, 4, 32, 32)
            with patch('training.train_kfe_video_v2.read_clip', side_effect=decode):
                for epoch in (1, 2):
                    dataset.epoch = epoch
                    clips, _, _, _ = dataset[0]
                    self.assertEqual(clips.shape[0], 3)
            self.assertEqual(set(seen), {fit[0]['path'], 'variant.mp4'})

    def test_label_duration_strata_have_equal_total_loss_weight(self):
        originals = []
        for label in (0, 1):
            for duration in (2., 3.5, 5.):
                for i in range(1+label):
                    name = f'{label}_{duration}_{i}'
                    originals.append({'id': name, 'parent_id': name, 'label': label,
                                      'duration': duration, 'augmentation': False})
        dataset = VideoBags('.', originals, config())
        totals = Counter()
        for row, weight in zip(dataset.originals, dataset.weights):
            totals[(row['label'], duration_bin(row['duration']))] += weight
        self.assertAlmostEqual(sum(dataset.weights)/len(dataset), 1.)
        self.assertEqual(len({round(v, 8) for v in totals.values()}), 1)

    def test_prediction_uses_the_same_pooling_and_no_annotations(self):
        class Position(torch.nn.Module):
            def forward(self, x):
                return x[:, 0, 0, 0, 0].unsqueeze(1)
        cfg = dict(config(), seconds=2., clip_count=6)
        def decode(path, a, b, frames, size):
            return torch.full((3, frames, size, size), a-2.)
        with patch('training.train_kfe_video_v2.read_clip', side_effect=decode):
            score, segments = predict_video(Position(), 'unused', 6., cfg, torch.device('cpu'))
        self.assertEqual(len(segments), 6)
        expected = aggregate_logits(torch.tensor([a-2. for a, _ in fixed_windows(6.)])).sigmoid()
        self.assertAlmostEqual(score, float(expected))

    def test_augmented_holdout_and_modified_original_split_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = fixture(root)
            self.assertEqual(len(read_v2_dataset(root)['samples']), 8)
            bad = copy.deepcopy(data)
            variant = dict(bad['samples'][2], id='variant', augmentation=True,
                           path='variant.mp4', sha256=hashlib.sha256(b'variant').hexdigest())
            (root/'variant.mp4').write_bytes(b'variant')
            bad['samples'].append(variant)
            (root/'dataset.json').write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'fit only'):
                read_v2_dataset(root)
            bad = copy.deepcopy(data)
            bad['samples'][0]['intervals'] = []
            bad['samples'][0]['duration'] = 2.1
            (root/'dataset.json').write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'frozen v1'):
                read_v2_dataset(root)

    def test_manifest_filter_keeps_only_fit_variants_and_checks_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = fixture(root)
            variants = []
            for parent in (data['samples'][0], data['samples'][2]):
                path = root/(parent['id']+'_aug.mp4')
                path.write_bytes((parent['id']+'variant').encode())
                variants.append({'recipe': 'bright', 'parent_id': parent['id'],
                    'export_label': str(parent['label']), 'group_id': parent['group'],
                    'parent_sha256': parent['sha256'], 'output_path': path.name,
                    'output_sha256': sha256(path), 'duration': '2.0', 'fps': '10.0',
                    'original_intervals': json.dumps(parent['original_intervals']),
                    'export_window_start': '0.0', 'export_window_end': '2.0', 'sample_id': path.stem})
            selected = select_augmentations(data['samples'], variants, root)
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected[0]['parent_id'], 'fit_0')
            variants[0]['parent_sha256'] = 'b'*64
            with self.assertRaisesRegex(ValueError, 'provenance'):
                select_augmentations(data['samples'], variants, root)

    def test_initial_checkpoint_must_match_the_completed_real_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = torch.nn.Linear(2, 1)
            checkpoint = {'state_dict': model.state_dict(), 'config': {'smoke': False},
                          'dataset_sha256': 'a'*64, 'epoch': 8}
            torch.save(checkpoint, root/'baseline_best.pt')
            data = {'initial_checkpoint_sha256': sha256(root/'baseline_best.pt'),
                    'baseline_manifest_sha256': 'a'*64}
            self.assertEqual(load_initial(torch.nn.Linear(2, 1), root, data), 8)
            data['baseline_manifest_sha256'] = 'b'*64
            with self.assertRaisesRegex(ValueError, 'frozen full v1'):
                load_initial(model, root, data)

    def test_notebook_cells_compile_and_include_download_step(self):
        nb = make_notebook('a'*64)
        self.assertEqual(len({c['id'] for c in nb['cells']}), len(nb['cells']))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), 'notebook', 'exec')
        self.assertIn('Download', ''.join(nb['cells'][-2]['source']))

    def test_end_to_end_random_weight_smoke_saves_and_evaluates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root, real_videos=True)
            output = root/'run'
            main(['train', '--data', str(root), '--output', str(output), '--smoke',
                  '--epochs', '1', '--frames', '4', '--size', '32', '--seconds', '1',
                  '--clip-count', '2', '--batch-size', '1', '--accumulation', '3', '--workers', '0'])
            report = json.loads((output/'report.json').read_text())
            self.assertTrue(report['smoke'])
            self.assertIsNone(report['threshold'])
            self.assertEqual(report['selected_epoch'], 1)
            main(['evaluate', '--data', str(root), '--output', str(output), '--smoke'])
            result = json.loads((output/'external_validation.json').read_text())
            self.assertTrue(result['smoke'])
            self.assertFalse(result['formal_test_evaluated'])
            self.assertFalse(result['comparison_is_blind'])
            predictions = json.loads((output/'external_validation_predictions.json').read_text())
            self.assertEqual(len(predictions), 2)
            self.assertTrue(all(len(p['segments']) == 2 for p in predictions))
            self.assertTrue(json.loads((output/'report.json').read_text())['comparison_evaluated'])


if __name__ == '__main__':
    unittest.main()
