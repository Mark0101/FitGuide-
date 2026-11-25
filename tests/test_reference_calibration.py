import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from training.reference_pose import validate_annotations
from training.calibrate_reference import page
from training.single_arm_baseline import features
from training.compare_pose_review import paired_gain
import pandas as pd

class CalibrationTests(unittest.TestCase):
 def test_paired_bootstrap_and_denominator_guard(self):
  base=pd.DataFrame(dict(sum=[1,1],size=[10,10]),index=['a','b']);new=pd.DataFrame(dict(sum=[8,8],size=[10,10]),index=['a','b'])
  gain,ci=paired_gain(base,new);self.assertAlmostEqual(gain,.7);np.testing.assert_allclose(ci,[.7,.7])
  new.loc['b','size']=9
  with self.assertRaisesRegex(ValueError,'denominators'):paired_gain(base,new)
 def test_explicit_subset_does_not_silently_accept_incomplete_full_reference(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);items=[dict(id=k,width=100,height=100,joints=[11]) for k in ['done','missing']]
   (root/'manifest.json').write_text(json.dumps(dict(items=items)))
   path=root/'a.json';path.write_text(json.dumps(dict(version=1,annotations={'done':dict(reviewed=True,bbox=[0,0,99,99],points={'11':dict(status='visible',x=1,y=2)})})))
   subset=root/'subset.json';subset.write_text('["done"]')
   with patch('training.reference_pose.REF',root):
    self.assertEqual(len(validate_annotations(path,subset)[0]),1)
    with self.assertRaisesRegex(ValueError,'need review'):validate_annotations(path)
    subset.write_text('["unknown"]')
    with self.assertRaisesRegex(ValueError,'Invalid frame list'):validate_annotations(path,subset)

 def test_blind_page_has_no_initial_points_and_separate_storage(self):
  item=dict(id='a',image='a.jpg',draft={'11':{'x':12345,'y':98765}})
  text=page([item],'blind')
  self.assertNotIn('12345',text);self.assertNotIn('加载旧模型初标',text)
  self.assertIn('fitguide_calibration_blind_v1',text);self.assertIn("reference_type:'blind'",text)

 def test_single_arm_does_not_require_other_hip_and_is_scale_translation_invariant(self):
  xy=np.full((8,33,2),np.nan);vis=np.zeros((8,33))
  for j,p in [(11,[0.,0.]),(13,[3.,3.]),(15,[5.,0.]),(23,[0.,10.])]:xy[:,j]=p;vis[:,j]=1
  raw=dict(pixels=xy,visibility=vis,times=np.arange(8)*.1)
  x,good=features(raw)
  self.assertTrue(good[0].all());self.assertFalse(good[1].any())
  y,_=features(dict(raw,pixels=xy*2+30));np.testing.assert_allclose(x,y,equal_nan=True,atol=1e-5)
  raw['visibility'][:,15]=0
  _,bad=features(raw);self.assertFalse(bad.any())

if __name__=='__main__':unittest.main()
