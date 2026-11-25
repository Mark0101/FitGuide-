import unittest
import numpy as np
from training.diagnose_failures import error_mask,longest_gap

class DiagnosticHelpersTest(unittest.TestCase):
    def test_overlapping_intervals_are_counted_once(self):
        np.testing.assert_array_equal(error_mask(np.array([0.,1.,2.,3.,4.]),[[1,2],[2,3]]),[False,True,True,True,False])
    def test_empty_annotation_has_no_error_frames(self):
        self.assertFalse(error_mask(np.arange(5),[]).any())
    def test_longest_missing_run(self):
        self.assertEqual(longest_gap([True,False,False,True]),.5)
        self.assertEqual(longest_gap([True]*4),0)
        self.assertEqual(longest_gap([False]*4),1)

if __name__=='__main__':unittest.main()
