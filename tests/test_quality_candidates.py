import unittest
import numpy as np,pandas as pd
from training.train_quality_candidates import partitions,elbow_features
from training.quality_advice import feedback

class QualityCandidateTests(unittest.TestCase):
 def test_group_holdout_is_disjoint_from_fit_and_validation(self):
  rows=[dict(group_id=str(g),split='train' if g<40 else 'valid',label=g%2) for g in range(50) for _ in range(2)]
  df=pd.DataFrame(rows);a,b,c=partitions(df)
  self.assertFalse(set(df.iloc[a].group_id)&set(df.iloc[b].group_id));self.assertFalse(set(df.iloc[c].group_id)&set(df.iloc[a].group_id))
  self.assertTrue((df.iloc[b].split=='train').all())
 def test_suggestions_cannot_treat_missing_support_as_correct_or_video_as_image(self):
  a=dict(error_code='SS',input_types=['image'],advice_enabled=True,cautious_threshold=.7)
  self.assertEqual(feedback(a,.99,'video',True)['status'],'unsupported_input_type')
  self.assertEqual(feedback(a,.99,'image',False)['status'],'insufficient_input')
  self.assertEqual(feedback(a,.8,'image',True)['status'],'research_suspected_error')
  self.assertIsNone(feedback(a,.1,'image',True)['overall_action_correct'])
  a['advice_enabled']=False;self.assertIsNone(feedback(a,.99,'image',True)['suggestion'])
 def test_body_axis_features_allow_one_fixed_arm_without_making_side_labels(self):
  xy=np.full((8,33,2),np.nan);v=np.zeros((8,33))
  for j,p in [(11,[20,20]),(13,[25,15]),(15,[30,5]),(23,[20,60])]:xy[:,j]=p;v[:,j]=1
  x,g=elbow_features(dict(pixels=xy,visibility=v,times=np.arange(8)*.1,width=100,height=100))
  self.assertTrue(g[0].all());self.assertFalse(g[1].any());self.assertEqual(len(x),303)

if __name__=='__main__':unittest.main()
