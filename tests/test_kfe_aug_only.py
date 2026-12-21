import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
import torch

from tests.test_kfe_video_v2 import fixture
from training.prepare_kfe_aug_only import build, make_notebook
from training.train_kfe_aug_only import (ComparisonVideos, PROTOCOL, check_pair_settings,
                                         evaluate_one, load_data, main)
from training.train_kfe_video_v2 import sha256


def experiment_fixture(root, real_videos=False):
    data = fixture(root, real_videos=real_videos)
    parent = data['samples'][1]
    path = root/'positive_aug.mp4'
    if real_videos:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
        if not writer.isOpened():
            raise RuntimeError('Synthetic video encoder unavailable')
        for frame in range(20):
            writer.write(np.full((48, 64, 3), frame*7+10, dtype=np.uint8))
        writer.release()
    else:
        path.write_bytes(b'positive variant')
    variant = dict(parent, id='positive_variant', augmentation=True,
                   path=path.name, sha256=sha256(path))
    data['samples'].append(variant)
    data['counts']['fit']['KFE_error'] = 2
    (root/'dataset.json').write_text(json.dumps(data), encoding='utf-8')
    reference = {'protocol': PROTOCOL, 'source_dataset_sha256': sha256(root/'dataset.json'),
                 'initial_checkpoint_sha256': data['initial_checkpoint_sha256']}
    (root/'experiment.json').write_text(json.dumps(reference), encoding='utf-8')
    return data


class KFEAugOnlyTests(unittest.TestCase):
    def test_arms_keep_identical_sources_labels_times_and_online_transforms(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = experiment_fixture(root)
            fit = [r for r in data['samples'] if r['partition'] == 'fit']
            cfg = {'seed': 42, 'seconds': 1., 'frames': 4, 'size': 32}
            a, b = [ComparisonVideos(root, fit, cfg, arm) for arm in ('original', 'augmented')]
            self.assertEqual(len(a), len(b))
            self.assertEqual(len(a), 2)
            saw_variant = False
            for epoch in range(1, 5):
                a.epoch = b.epoch = epoch
                for index in range(len(a)):
                    calls = []
                    def decode(path, *args, **kwargs):
                        calls.append((Path(path).name, args, kwargs))
                        return torch.zeros(3, 4, 32, 32)
                    with patch('training.train_kfe_video.read_clip', side_effect=decode):
                        _, ya = a[index]
                        _, yb = b[index]
                    self.assertEqual(float(ya), float(yb))
                    self.assertEqual(calls[0][1:], calls[1][1:])
                    self.assertEqual(calls[0][0], a.rows[index]['path'])
                    saw_variant |= calls[0][0] != calls[1][0]
            self.assertTrue(saw_variant)

    def test_comparison_refuses_changed_settings_or_wrong_arms(self):
        configs = {'original': {'arm': 'original', 'seed': 42, 'initial': 'same'},
                   'augmented': {'arm': 'augmented', 'seed': 42, 'initial': 'same'}}
        check_pair_settings(configs)
        wrong = copy.deepcopy(configs)
        wrong['augmented']['seed'] = 43
        with self.assertRaisesRegex(ValueError, 'settings'):
            check_pair_settings(wrong)
        wrong = copy.deepcopy(configs)
        wrong['augmented']['arm'] = 'original'
        with self.assertRaisesRegex(ValueError, 'arms'):
            check_pair_settings(wrong)

    def test_reused_source_is_locked_to_its_manifest_and_initial_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = experiment_fixture(root)
            self.assertEqual(len(load_data(root, root/'experiment.json')['samples']), 9)
            data['samples'][0]['duration'] = 2.1
            (root/'dataset.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'frozen experiment'):
                load_data(root, root/'experiment.json')

    def test_notebook_finds_upload_beside_notebook_and_preserves_existing_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/'fitguide_kfe_v2'
            source.mkdir()
            (source/'dataset.json').write_bytes(b'fixture')
            upload = root/'fitguide_kfe_v1/runs'
            upload.mkdir(parents=True)
            archive = upload/'KFE_AugOnly_Code.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('experiment.json', json.dumps({'source_dataset_sha256': sha256(source/'dataset.json')}))
            nb = make_notebook(sha256(archive))
            for cell in nb['cells']:
                if cell['cell_type'] == 'code': compile(''.join(cell['source']), 'notebook', 'exec')
            first = ''.join(nb['cells'][2]['source']).replace("BASE = Path('/mnt/workspace')", f'BASE = Path({str(root)!r})')
            namespace = {}
            with patch('pathlib.Path.cwd', return_value=upload):
                exec(first, namespace)
                sentinel = namespace['PROJECT']/'existing_run.txt'
                sentinel.write_text('keep')
                exec(first, namespace)
            self.assertEqual(sentinel.read_text(), 'keep')
            self.assertEqual(namespace['SOURCE'], source)
            self.assertEqual(namespace['UPLOAD'], archive)

    def test_small_kit_is_complete_and_contains_no_videos_or_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = experiment_fixture(root)
            source_bundle = root/'source.zip'
            with zipfile.ZipFile(source_bundle, 'w') as z:
                z.write(root/'dataset.json', 'dataset.json')
                z.write(root/'baseline_best.pt', 'baseline_best.pt')
                z.writestr('baseline_reference.json', json.dumps({'selected_v1_epoch': 8, 'external_validation': {}}))
            output = root/'kit'
            result = build(source_bundle, output)
            self.assertFalse(result['real_training_started'])
            self.assertTrue(result['reuses_existing_v2_data'])
            with zipfile.ZipFile(output/'KFE_AugOnly_Code.zip') as z:
                self.assertEqual(len(z.namelist()), 6)
                self.assertFalse(any(n.endswith(('.pt', '.mp4')) for n in z.namelist()))
                ref = json.loads(z.read('experiment.json'))
                self.assertEqual(ref['source_dataset_sha256'], sha256(root/'dataset.json'))
            nb = json.loads((output/'KFE_AugOnly.ipynb').read_text(encoding='utf-8'))
            self.assertIn(result['sha256'], ''.join(nb['cells'][2]['source']))
            with self.assertRaisesRegex(ValueError, 'already exists'):
                build(source_bundle, output)

    def test_smoke_mode_cannot_evaluate_a_full_checkpoint_as_two_videos(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = experiment_fixture(root)
            run = root/'run'
            run.mkdir()
            cfg = {'protocol': PROTOCOL, 'arm': 'original', 'smoke': False}
            (run/'config.json').write_text(json.dumps(cfg))
            torch.save({'config': cfg, 'dataset_sha256': sha256(root/'dataset.json')}, run/'best.pt')
            with self.assertRaisesRegex(ValueError, 'smoke'):
                evaluate_one(SimpleNamespace(data=root, smoke=True), data, run, 'original', torch.device('cpu'))

    def test_end_to_end_two_arm_smoke_keeps_ratio_and_configuration_equal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            experiment_fixture(root, real_videos=True)
            pair = root/'pair'
            for arm in ('original', 'augmented'):
                main(['train', '--data', str(root), '--experiment', str(root/'experiment.json'),
                      '--output', str(pair/arm), '--arm', arm, '--smoke', '--epochs', '1',
                      '--frames', '4', '--size', '32', '--batch-size', '2', '--workers', '0'])
                cfg = json.loads((pair/arm/'config.json').read_text())
                self.assertEqual(cfg['positive_loss_weight'], 1.)
                training = json.loads((pair/arm/'training_data.json').read_text())
                self.assertEqual(training['effective_fit_parents_per_epoch'], 2)
                self.assertEqual(training['available_fit_files'], 3)
            args = ['evaluate-pair', '--data', str(root), '--experiment', str(root/'experiment.json'),
                    '--output', str(pair), '--smoke']
            summary = main(args)
            self.assertTrue(summary['smoke'])
            self.assertTrue(summary['same_initial_weights_and_training_settings'])
            self.assertFalse(summary['comparison_is_blind'])
            self.assertFalse(summary['formal_test_evaluated'])
            self.assertEqual(summary['original']['videos'], 2)
            self.assertEqual(summary['augmented']['videos'], 2)
            paths = [pair/arm/'external_validation_predictions.json' for arm in ('original', 'augmented')]
            contents = [p.read_bytes() for p in paths]
            main(args)
            self.assertEqual(contents, [p.read_bytes() for p in paths])


if __name__ == '__main__':
    unittest.main()
