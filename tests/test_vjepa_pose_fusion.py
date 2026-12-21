import unittest
import torch
from training.vjepa_pose_fusion import PoseGuidedFusion,temporal_features


class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def inputs(self):
        torch.manual_seed(42)
        return (torch.randn(2,16,768),torch.rand(2,32,23,2),
            torch.full((2,32,23),.9),torch.ones(2,32,23,dtype=torch.bool),torch.tensor([-.7,.8]))

    def test_temporal_order_is_preserved_before_pooling(self):
        tokens=torch.arange(16.).reshape(1,16,1,1).expand(1,16,24*24,768).reshape(1,-1,768)
        result=temporal_features(tokens)
        torch.testing.assert_close(result[0,:,0],torch.arange(16.))
        with self.assertRaises(ValueError):temporal_features(tokens[:,:16])

    def test_initial_residual_and_missing_pose_fallback(self):
        args=self.inputs();model=PoseGuidedFusion()
        self.assertTrue(torch.equal(model(*args),args[-1]))
        with torch.no_grad():model.residual[-1].weight.fill_(.1);model.residual[-1].bias.fill_(.2)
        visual,p,s,mask,base=args;p[:]=float('nan');s[:]=float('nan')
        expected=torch.tensor([.333984375,.66796875])
        self.assertTrue(torch.equal(model(visual,p,s,mask,base),base))
        self.assertTrue(torch.equal(model.predict_scores(visual,p,s,mask,base,expected),expected))

    def test_partial_missing_is_finite_and_rejected_sample_stays_rgb(self):
        visual,p,s,mask,base=self.inputs();mask[0]=False;mask[1,::2]=False
        model=PoseGuidedFusion()
        with torch.no_grad():model.residual[-1].bias.fill_(.2)
        logits=model(visual,p,s,mask,base)
        self.assertTrue(torch.isfinite(logits).all());self.assertEqual(logits[0],base[0]);self.assertGreater(logits[1],base[1])

    def test_raw_simcc_responses_above_one_do_not_all_become_full_confidence(self):
        visual,p,s,mask,base=self.inputs();s[0]=2.;s[1]=8.
        _,quality=PoseGuidedFusion().skeleton(p,s,mask)
        self.assertTrue((quality[0]<quality[1]).all());self.assertTrue((quality<1).all())
        torch.testing.assert_close(quality[0],torch.full((16,),2/3))

    def test_real_optimizer_updates_reach_skeleton_after_zero_head(self):
        args=self.inputs();model=PoseGuidedFusion();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        before=model.skeleton.input.weight.detach().clone()
        for _ in range(3):
            optimizer.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(model(*args),torch.tensor([1.,0.]))
            self.assertTrue(torch.isfinite(loss));loss.backward();optimizer.step()
        self.assertFalse(torch.equal(before,model.skeleton.input.weight))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__=='__main__':unittest.main()
