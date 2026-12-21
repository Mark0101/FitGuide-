import copy
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
import torch

from training.md_data import analyze_cycle, sha256, write_json
from training.prepare_md_m1 import make_notebook
from training.train_md import (Triplets, augment_clip, distance_ratio_loss, export_run,
                                load_data, main, make_triplet, pass_data)


def fixture(root):
    rows = []
    y = np.r_[np.linspace(10, 40, 40), np.linspace(40, 10, 40)].tolist()
    for number in range(6):
        video = root/f'{number}.mp4'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 20, (64, 64))
        if not writer.isOpened(): raise RuntimeError('Synthetic video writer unavailable')
        for index, pos in enumerate(y):
            frame = np.full((64, 64, 3), number*25, np.uint8)
            cv2.rectangle(frame, (10+number, round(pos)), (35+number, round(pos)+8), (60+number*20, 220, index*3), -1)
            writer.write(frame)
        writer.release()
        trajectory = root/f'{number}.json'
        write_json(trajectory, y)
        rows.append(dict(id=str(number), group=str(number), video=video.name, trajectory=trajectory.name,
                         sha256=sha256(video), trajectory_sha256=sha256(trajectory), frames=80,
                         partition='ssl_train' if number < 4 else 'ssl_validation', **analyze_cycle(y, 80, 64)))
    data = dict(protocol='fitness_aqa_md_m0', visual_review_passed=True,
                protected_source_components=['heldout'], samples=rows)
    write_json(root/'dataset.json', data)
    return data


class MDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_loss_matches_paper_ratio_and_gradient_direction(self):
        a = torch.tensor([[0., 0.], [1., 1.]])
        p = torch.tensor([[.1, .2], [1.1, .9]], requires_grad=True)
        n = torch.tensor([[2., 1.], [-1., 3.]], requires_grad=True)
        loss, dap, dan = distance_ratio_loss(a, p, n)
        exact = -torch.log(torch.exp(-dap)/(torch.exp(-dap)+torch.exp(-dan))).mean()
        self.assertTrue(torch.allclose(loss, exact, atol=1e-6))
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all() and torch.isfinite(n.grad).all())
        worse, _, _ = distance_ratio_loss(a, a+5, a+.01)
        self.assertLess(float(loss), float(worse))

    def test_temporal_direction_is_shared_and_no_opposite_direction_shortcut(self):
        first = torch.arange(16).reshape(16, 1, 1, 1).expand(16, 3, 8, 8).float()/15
        second = first.flip(0)
        branches = set()
        for seed in range(10):
            result, meta = make_triplet(first, second, random.Random(seed), augment=False)
            self.assertTrue(torch.equal(result[0], result[1]))
            self.assertTrue(torch.equal(result[0], result[2]))
            branches.add(meta['reversed'])
        self.assertEqual(branches, {'anchor_and_positive', 'negative'})

    def test_clip_consistency_and_independent_stream_augmentations(self):
        static = torch.rand(1, 3, 32, 32).expand(16, -1, -1, -1)
        x, _ = augment_clip(static, random.Random(2))
        self.assertTrue(torch.allclose(x[0], x[-1]))
        result, meta = make_triplet(static, static, random.Random(2))
        self.assertNotEqual(meta['transforms'][0], meta['transforms'][1])
        self.assertEqual(result.shape, (3, 3, 16, 32, 32))
        self.assertFalse(torch.equal(result[0], result[1]))

    def test_frozen_monitoring_and_epoch_specific_training_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = fixture(root)
            load_data(root)
            config = dict(seed=42, frames=4, size=32)
            train, valid = [Triplets(root, data['samples'][:1], config, validation=b) for b in (False, True)]
            before = valid[0]
            valid.epoch = 10
            self.assertTrue(torch.equal(before, valid[0]))
            before = train[0]
            train.epoch = 2
            self.assertFalse(torch.equal(before, train[0]))
            bad = copy.deepcopy(data)
            bad['samples'][0]['group'] = 'heldout'
            write_json(root/'dataset.json', bad)
            with self.assertRaisesRegex(ValueError, 'Protected'):
                load_data(root)

    def test_notebook_cells_compile_and_bootstrap_safely(self):
        book = make_notebook('codehash', 'datahash')
        self.assertEqual(len({cell['id'] for cell in book['cells']}), len(book['cells']))
        code_cells = [''.join(cell['source']) for cell in book['cells'] if cell['cell_type'] == 'code']
        for source in code_cells: compile(source, 'test_notebook', 'exec')
        bootstrap = code_cells[0].split("unpack('KFE_MD_M1_Code.zip'")[0]
        namespace = {}
        exec(bootstrap, namespace)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'safe.zip'
            with zipfile.ZipFile(archive, 'w') as z: z.writestr('a/file.txt', 'expected')
            namespace['uploaded'] = lambda name: archive
            namespace['unpack']('safe.zip', root/'safe', sha256(archive))
            namespace['unpack']('safe.zip', root/'safe', sha256(archive))
            self.assertEqual((root/'safe/a/file.txt').read_text(), 'expected')
            with zipfile.ZipFile(archive, 'w') as z: z.writestr('../escape.txt', 'bad')
            with self.assertRaises(AssertionError):
                namespace['unpack']('bad.zip', root/'bad', sha256(archive))

    def test_real_encoder_training_checkpoint_resume_and_exports(self):
        # The Windows app-container temp filesystem cannot rename large checkpoint files.
        temp_root = Path(__file__).resolve().parents[1]/'work/md_m1_tests'
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as tmp:
            root = Path(tmp)
            data_root = root/'data'; data_root.mkdir()
            fixture(data_root)
            output = root/'run'
            arguments = ['train','--data',str(data_root),'--output',str(output),'--smoke',
                         '--epochs','2','--frames','4','--size','32','--batch-size','2','--workers','0','--device','cpu']
            calls = 0
            def interrupt_second_epoch(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 4: raise KeyboardInterrupt()
                return pass_data(*args, **kwargs)
            with patch('training.train_md.pass_data', side_effect=interrupt_second_epoch):
                result = main(arguments)
            self.assertEqual(result['completed_epochs'], 1)
            self.assertEqual(result['status'], 'interrupted_resume_from_last_complete_epoch')
            self.assertFalse(result['downstream_KFE_evaluated'])
            initial = torch.load(output/'initial_encoder.pt', map_location='cpu', weights_only=True)
            best = torch.load(output/'best_encoder.pt', map_location='cpu', weights_only=True)
            self.assertFalse(torch.equal(initial['encoder']['stem.0.weight'], best['encoder']['stem.0.weight']))
            self.assertFalse(torch.equal(initial['encoder']['layer4.1.conv2.0.0.weight'], best['encoder']['layer4.1.conv2.0.0.weight']))
            first_state = torch.load(output/'last_state.pt', map_location='cpu', weights_only=True)
            self.assertEqual(main(arguments+['--resume'])['completed_epochs'], 2)
            second_state = torch.load(output/'last_state.pt', map_location='cpu', weights_only=True)
            self.assertEqual([r['epoch'] for r in second_state['history']], [1, 2])
            self.assertFalse(torch.equal(first_state['encoder']['stem.0.weight'], second_state['encoder']['stem.0.weight']))
            saved_hash = sha256(output/'best_encoder.pt')
            self.assertEqual(main(arguments+['--resume'])['completed_epochs'], 2)
            self.assertEqual(sha256(output/'best_encoder.pt'), saved_hash)
            changed = arguments[:]; changed[changed.index('--batch-size')+1] = '3'
            with self.assertRaisesRegex(ValueError, 'Resume settings'):
                main(changed+['--resume'])
            exports = export_run(output)
            self.assertEqual(len(exports), 2)
            with zipfile.ZipFile(exports[1]['path']) as z:
                self.assertIn('run/best_encoder.pt', z.namelist())
                self.assertNotIn('run/last_state.pt', z.namelist())
            self.assertEqual(export_run(output), exports)


if __name__ == '__main__':
    unittest.main()
