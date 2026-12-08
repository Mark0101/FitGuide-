import unittest
import numpy as np,pandas as pd
from training.diagnose_quality_gate import gate,reference_state,compare_release

class QualityGateTest(unittest.TestCase):
 def raw(self):
  xy=np.full((2,33,2),30.);p=np.ones((2,33,3));p[:,[11,12],1]=0
  return dict(pixels=xy,positions=p,visibility=np.ones((2,33)),crop_inside=np.ones((2,33),dtype=bool),width=100,height=100)
 def test_shadow_relaxes_only_knee_ankle_not_hip_or_bounds(self):
  r=self.raw();r['visibility'][:,26]=.4
  self.assertFalse(gate(r,.5)[0].any());self.assertTrue(gate(r,.3)[0].all())
  r['visibility'][:,23]=.4;self.assertFalse(gate(r,.3)[0].any())
  r['visibility'][:,23]=1;r['crop_inside'][:,26]=False;self.assertFalse(gate(r,.3)[0].any())
 def test_unobservable_or_wrong_subject_never_becomes_verified_good(self):
  points={str(j):dict(status='visible',x=30,y=30) for j in [23,24,25,26,27,28]};xy=self.raw()['pixels'][0]
  self.assertEqual(reference_state(points,[0,0,99,99],xy,'same'),'verified_good')
  self.assertEqual(reference_state(points,[0,0,99,99],xy,'different'),'identity_different')
  points['26']['status']='occluded';self.assertEqual(reference_state(points,[0,0,99,99],xy,'same'),'unobservable')
 def test_extra_releases_are_split_by_reference_not_just_counted_as_success(self):
  base=pd.DataFrame(dict(frame=['a','b','c'],passed=[False]*3,state=['verified_good','unobservable','unknown_reference']))
  shadow=base.copy();shadow['passed']=True
  self.assertEqual(compare_release(base,shadow),dict(extra_frames=3,extra_verified_good=1,extra_unknown=1,extra_unsafe=1))

if __name__=='__main__':unittest.main()
