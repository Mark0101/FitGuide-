import unittest
from training.research_review import task_statuses

class ResearchStatusTest(unittest.TestCase):
 def test_rear_squat_is_research_not_correct_and_missing_labels_are_not_zero_scores(self):
  r=task_statuses('squat','barbell_squat','rear_oblique',True)
  self.assertEqual(r['KIE']['status'],'research_only');self.assertIsNone(r['KIE']['finding']);self.assertEqual(r['SS']['status'],'unsupported_view')
 def test_variant_and_image_models_do_not_silently_generate_video_findings(self):
  p=task_statuses('overhead_press','seated_dumbbell_press','front_oblique',True)
  self.assertTrue(all(x['status']=='variant_unvalidated' for x in p.values()))
  r=task_statuses('barbell_row','barbell_row','rear',True);self.assertEqual(r['Lumbar']['status'],'not_validated')
 def test_failed_pose_is_reported_per_task(self):
  r=task_statuses('squat','barbell_squat','rear',False)
  self.assertTrue(all(x['status']=='insufficient_pose' and x['finding'] is None for x in r.values()))

if __name__=='__main__':unittest.main()
