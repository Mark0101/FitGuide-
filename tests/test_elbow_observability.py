import unittest
import numpy as np
from training.diagnose_elbow_coverage import coverage_record,side_masks


class ElbowObservabilityTests(unittest.TestCase):
    def raw(self):
        xy=np.full((8,33,2),np.nan);vis=np.zeros((8,33))
        for joints in [(11,13,15,23),(12,14,16,24)]:
            for j,point in zip(joints,[(10,10),(12,14),(15,12),(10,30)]):
                xy[:,j]=point;vis[:,j]=1
        return dict(pixels=xy,visibility=vis,times=np.arange(8)/10,width=100,height=100,duration=.8,fps=10)

    def test_errors_can_be_hidden_despite_whole_clip_acceptance(self):
        raw=self.raw();raw['visibility'][6:,[13,14]]=0
        record=coverage_record(raw,[[.6,.7]])
        self.assertTrue(record['accepted'])
        self.assertEqual(record['error_sampled_frames'],2)
        self.assertTrue(record['zero_observable_error'])
        self.assertEqual(record['error_selected_side_frames'],0)

    def test_alternating_sides_do_not_become_one_fixed_arm(self):
        raw=self.raw();raw['visibility'][:4,13]=0;raw['visibility'][4:,14]=0
        record=coverage_record(raw,[[0,.7]])
        self.assertEqual(record['arm_mode'],'two_fixed_sides_without_joint_coverage')
        self.assertEqual(record['error_either_side_frames'],8)
        self.assertEqual(record['error_best_fixed_side_frames'],4)
        self.assertEqual(record['error_both_frames'],0)

    def test_outside_image_is_not_observable_and_short_error_can_be_unsampled(self):
        raw=self.raw();raw['pixels'][:,15,0]=100
        self.assertFalse(side_masks(raw)[0].any())
        record=coverage_record(raw,[[.025,.075]])
        self.assertTrue(record['error_not_sampled'])
        self.assertFalse(record['zero_observable_error'])
        self.assertIsNone(record['error_best_fixed_side_quality'])


if __name__=='__main__':unittest.main()
