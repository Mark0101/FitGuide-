import unittest
import numpy as np
from training.improve_pose import bounded_fill,sequence,windows

class ImprovementTests(unittest.TestCase):
 def test_short_gap_only(self):
  t=np.array([0,.05,.1,.5,.6]);x=np.array([0,np.nan,2,np.nan,4.])
  y=bounded_fill(x,t);self.assertEqual(y[1],1);self.assertTrue(np.isnan(y[3]))
 def test_no_edge_or_unobserved_fill(self):
  x=np.array([[np.nan,np.nan],[1,np.nan],[np.nan,np.nan]])
  y=bounded_fill(x,np.array([0,.05,.1]));self.assertTrue(np.isnan(y[0,0]));self.assertTrue(np.isnan(y[:,1]).all())
 def test_missing_anchor_stays_missing(self):
  raw=dict(times=np.array([0,.1,.2]),positions=np.ones((3,33,3)),visibility=np.ones((3,33)),pixels=np.ones((3,33,2)))
  raw['visibility'][:,[23,24]]=0
  x,good=sequence(raw,'Elbow');self.assertFalse(good.any());self.assertTrue(np.isnan(x[:,:39]).all())
 def test_window_covers_tail_and_short_clip(self):
  w=windows(2.1);self.assertAlmostEqual(w[-1][1],2.1);self.assertEqual(windows(.75),[(0.,.75)])
 def test_no_labels_in_feature_processing(self):
  raw=dict(times=np.array([0,.1,.2]),positions=np.ones((3,33,3)),visibility=np.ones((3,33)),pixels=np.ones((3,33,2)))
  raw['positions'][:,[11,12],1]=2
  a,g=sequence(raw,'KIE');raw['label']=1;b,h=sequence(raw,'KIE')
  np.testing.assert_allclose(a,b,equal_nan=True);np.testing.assert_array_equal(g,h)

if __name__=='__main__':unittest.main()
