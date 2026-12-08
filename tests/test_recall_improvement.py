import unittest
import numpy as np
import pandas as pd
import torch
from training.improve_recall import isolate, complement, score_complement, pool_complement, choose_cut, Model


class RecallTests(unittest.TestCase):
    def test_duplicate_component_excludes_entire_lower_priority_source(self):
        df = pd.DataFrame(dict(source_group=['a','a','b','c','d'],partition=['fit','fit','calibration','validation','fit']))
        clean = isolate(df,[('a','same'),('b','same'),('c','other'),('d','other')])
        self.assertEqual(clean.included.tolist(),[False,False,True,True,False])
        kept = clean[clean.included]
        self.assertEqual(kept.groupby('content_group').partition.nunique().max(),1)

    def test_high_logits_do_not_collapse_and_overlap_matches_original(self):
        z = torch.tensor([20.,30.])
        self.assertEqual(z.sigmoid()[0],z.sigmoid()[1])
        score = score_complement(complement(z))
        self.assertGreater(score[1],score[0])
        moderate = torch.tensor([[-2.,1.,3.,0.],[-1.,2.,2.,1.]])
        q = complement(moderate).mean(0)
        p = moderate.double().sigmoid().numpy().mean(0)
        np.testing.assert_allclose(1-np.exp(-score_complement(q)),p,atol=1e-12)
        self.assertAlmostEqual(pool_complement(q),score_complement(q).min())
        self.assertEqual(pool_complement([.5,.2,.3]),0.)

    def test_no_probability_sentinel_on_unbounded_scores(self):
        self.assertIsNone(choose_cut([0,1],[30.,20.]))
        cut = choose_cut([1]*10+[0]*10,np.r_[np.full(10,30.),np.full(10,20.)])
        self.assertEqual(cut,30.)

    def test_pose_tcn_shape_and_gradients(self):
        torch.set_num_threads(2)
        model = Model('Knees','pose_tcn',24)
        y = model(torch.randn(2,16,24),torch.zeros(2,1))
        self.assertEqual(tuple(y.shape),(2,16))
        y.sum().backward()
        self.assertIsNotNone(model.head[0].weight.grad)


if __name__ == '__main__': unittest.main()
