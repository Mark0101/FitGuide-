import copy
import unittest
import numpy as np
from tests.test_rtmw_subjects import case as subject_case
from training.rtmw_subjects import process_case
from training.check_rtmw_quality import screen
from training.check_rtmw_flip import unflip,consistency_mask
from training.apply_rtmw_quality_review import review_mask


def case():
    result=subject_case();result['frame_indices']=list(range(32));return result


class QualityTests(unittest.TestCase):
    def test_border_risk_is_not_called_keypoint_accuracy(self):
        c=process_case(case());r=screen(c)
        self.assertFalse(r['keypoint_accuracy_evaluated'])
        t=c['selection']['selected_track_id'];f=c['frames'][0];k=f['track_ids'].index(t)
        f['keypoints'][k][15][1]=259
        r=screen(c);self.assertIn(0,r['near_edge_foot_slots']);self.assertIn('ankle_or_foot_near_image_edge',r['flags'])

    def test_missing_subject_does_not_count_zero_points_as_valid(self):
        c=process_case(case());c['frames'][3]['track_ids']=[];r=screen(c)
        self.assertEqual(r['subject_slots'],31);self.assertLess(r['ankle_point_presence'],1)

    def test_repeated_frame_is_not_a_motion_step(self):
        c=process_case(case());f=c['frames'][5];k=f['track_ids'].index(c['selection']['selected_track_id'])
        for j in range(11,23):f['keypoints'][k][j][0]+=40
        c['frame_indices']=[0]*32;r=screen(c);self.assertEqual(r['max_joint_step_body_fraction'],0)

    def test_error_label_does_not_change_screening(self):
        c=process_case(case());d=copy.deepcopy(c);c['label']=0;d['label']=1
        self.assertEqual(screen(c),screen(d))

    def test_flip_swaps_body_sides_and_feet_and_is_involutive(self):
        p=np.arange(46,dtype=np.float32).reshape(23,2);s=np.arange(23,dtype=np.float32)
        q,t=unflip(p,s,640);r,u=unflip(q,t,640)
        np.testing.assert_array_equal(r,p);np.testing.assert_array_equal(u,s)
        self.assertEqual(t[17],s[20]);self.assertEqual(q[13,0],639-p[14,0])

    def test_disagreement_and_border_points_are_not_validated(self):
        p=np.full((32,23,2),100.);s=np.full((32,23),5.);q=p.copy();q[0,13,0]+=20;p[1,15]=[100,299];q[1,15]=p[1,15]
        mask,d=consistency_mask(p,s,q,s,300,300,200)
        self.assertFalse(mask[0,13]);self.assertFalse(mask[1,15]);self.assertTrue(mask[2].all())

    def test_review_only_removes_points_and_blocks_mixed_person_frame(self):
        mask=np.ones((32,23),bool);mask[2,13]=False
        result=review_mask(mask,dict(reviewed=True,blocked_slots=[20],blocked_joints_by_slot={'13':[15,17,18,19]}))
        self.assertFalse(result[20].any());self.assertFalse(result[2,13]);self.assertFalse(result[13,15]);self.assertTrue(result[3].all())
        self.assertTrue(np.all(result<=mask));self.assertTrue(mask[20].all())

    def test_pending_or_disabled_review_cannot_enable_pose(self):
        mask=np.ones((32,23),bool)
        self.assertFalse(review_mask(mask,{}).any());self.assertFalse(review_mask(mask,dict(reviewed=True,disable_pose=True)).any())
        with self.assertRaises(ValueError):review_mask(mask,dict(reviewed=True,blocked_slots=[32]))


if __name__=='__main__':unittest.main()
