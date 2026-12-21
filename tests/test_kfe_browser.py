import unittest

from training.browse_kfe_dataset import error_segments


class KfeBrowserTests(unittest.TestCase):
    def test_original_times_are_clipped_merged_and_shifted(self):
        self.assertEqual(error_segments([[1, 4], [3, 7], [9, 12]], 2, 10), [[0, 5], [7, 8]])

    def test_intervals_outside_crop_do_not_become_evidence(self):
        self.assertEqual(error_segments([[0, 1], [8, 9]], 2, 8), [])
        self.assertEqual(error_segments([], 0, 4), [])

    def test_invalid_intervals_are_rejected(self):
        with self.assertRaises(ValueError):
            error_segments([[3, 2]], 0, 4)
        with self.assertRaises(ValueError):
            error_segments([[0, float('nan')]], 0, 4)


if __name__ == '__main__':
    unittest.main()
