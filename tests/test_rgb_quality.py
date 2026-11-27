import unittest

import numpy as np
import pandas as pd
import torch

from training.train_rgb_quality import frame_targets, partitions, temporal_score, threshold, RGBQuality


class RGBQualityTests(unittest.TestCase):
    def test_source_isolation_and_test_exclusion(self):
        rows = [dict(sample_id=f'squat:{i}_{j}', error_code='SS', label=j%2, split='train' if i<30 else 'valid') for i in range(35) for j in range(4)]
        rows.append(dict(sample_id='squat:999_0', error_code='SS', label=0, split='test'))
        result = partitions(pd.DataFrame(rows))
        self.assertNotIn('test', set(result.split))
        self.assertEqual(result.groupby('source_group').partition.nunique().max(), 1)

    def test_positive_interval_outside_is_unknown(self):
        y, mask = frame_targets([0., .5, 1., 1.5], [[.4, 1.]], True)
        np.testing.assert_array_equal(y, [0, 1, 1, 0])
        np.testing.assert_array_equal(mask, [False, True, True, False])
        _, negative_mask = frame_targets([0, 1], [], False)
        self.assertTrue(negative_mask.all())
        with self.assertRaises(ValueError):
            frame_targets([0], [[1, .5]], True)

    def test_single_frame_cannot_trigger_video(self):
        self.assertEqual(temporal_score([0, 1, 0, 0, 0]), 0)
        self.assertAlmostEqual(temporal_score([0, .9, .8, .7, .9, 0]), .7)

    def test_threshold_does_not_pass_low_support(self):
        self.assertGreater(threshold([1, 0], [.9, .1]), 1)
        self.assertLessEqual(threshold([1]*10+[0]*10, [.9]*10+[.1]*10), 1)

    def test_gradients_only_update_unfrozen_layers(self):
        torch.set_num_threads(2)
        model = RGBQuality(pretrained=False).train()
        before = model.encoder.conv1.weight.detach().clone()
        model(torch.rand(2, 3, 64, 64)).sum().backward()
        self.assertIsNone(model.encoder.conv1.weight.grad)
        self.assertIsNotNone(model.encoder.layer4[0].conv1.weight.grad)
        self.assertTrue(torch.equal(before, model.encoder.conv1.weight))
        temporal = RGBQuality(temporal=True, pretrained=False).eval()
        with torch.inference_mode():
            self.assertEqual(tuple(temporal(torch.rand(1, 16, 3, 64, 64)).shape), (1, 16))


if __name__ == '__main__':
    unittest.main()
