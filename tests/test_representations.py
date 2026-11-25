import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from training.reference_pose import validate_annotations
from training.compare_representations import normalize,letterbox,PoseLSTM

class RepresentationTests(unittest.TestCase):
 def test_scaler_only_uses_training_values_and_preserves_missing_mask(self):
  train=np.array([[[1.,np.nan],[3.,np.nan]]],dtype='float32');allx=np.concatenate([train,np.array([[[100.,5.],[200.,6.]]],dtype='float32')])
  x,mean,std=normalize(train,allx);self.assertEqual(mean[0],2);self.assertEqual(mean[1],0)
  self.assertEqual(x.shape,(2,2,4));self.assertTrue((x[0,:,3]==0).all());self.assertTrue(np.isfinite(x).all())
 def test_letterbox_keeps_portrait_top_and_bottom(self):
  frame=np.zeros((400,100,3),dtype='uint8');frame[:50]=255;frame[-50:]=128
  x=letterbox(frame);self.assertEqual(tuple(x.shape),(3,224,224));self.assertTrue(torch.isfinite(x).all());self.assertGreater(float(x[:,0,112].mean()),float(x[:,100,112].mean()))
 def test_checkpoint_prediction_is_reproducible(self):
  torch.manual_seed(42);model=PoseLSTM(8).eval();x=torch.randn(3,32,8)
  reload=PoseLSTM(8).eval();reload.load_state_dict(model.state_dict())
  with torch.inference_mode():torch.testing.assert_close(model(x),reload(x))
 def test_unreviewed_annotations_rejected(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);(root/'manifest.json').write_text(json.dumps({'items':[{'id':'frame','width':100,'height':100,'joints':[11]}]}))
   f=root/'a.json';f.write_text(json.dumps({'version':1,'annotations':{'frame':{'reviewed':False}}}))
   with patch('training.reference_pose.REF',root):
    with self.assertRaisesRegex(ValueError,'need review'):validate_annotations(f)
 def test_visible_point_outside_image_rejected(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);(root/'manifest.json').write_text(json.dumps({'items':[{'id':'frame','width':100,'height':100,'joints':[11]}]}))
   f=root/'a.json';f.write_text(json.dumps({'version':1,'annotations':{'frame':{'reviewed':True,'bbox':[0,0,99,99],'points':{'11':{'status':'visible','x':1000,'y':1}}}}}))
   with patch('training.reference_pose.REF',root):
    with self.assertRaisesRegex(ValueError,'Invalid point'):validate_annotations(f)

if __name__=='__main__':unittest.main()
