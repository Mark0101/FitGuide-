import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd
from training.reference_pose import evaluate
from training.pose_features import cache_name

class ReferenceScoringTest(unittest.TestCase):
 def test_missing_prediction_counts_as_miss_even_when_other_point_is_exact(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);ref=root/'ref';cache=root/'cache';out=root/'out';ref.mkdir();out.mkdir();(cache/'1_full').mkdir(parents=True)
   manifest={'items':[{'id':'frame','sample_id':'s','code':'KIE','frame_index':0,'width':100,'height':100,'joints':[11,12]}]}
   (ref/'manifest.json').write_text(json.dumps(manifest))
   annotation={'version':1,'annotations':{'frame':{'reviewed':True,'bbox':[0,0,99,99],'points':{'11':{'status':'visible','x':10,'y':10},'12':{'status':'visible','x':20,'y':20}}}}}
   path=ref/'a.json';path.write_text(json.dumps(annotation))
   identity=ref/'identity.json';identity.write_text(json.dumps({'version':1,'identity':{'frame':{'1_full':'same'}}}))
   xy=np.full((1,33,2),np.nan);xy[0,11]=[10,10];inside=np.zeros((1,33),dtype=bool);inside[0,11]=True
   np.savez(cache/'1_full'/cache_name('s'),frame_indices=[0],pixels=xy,crop_inside=inside,visibility=np.ones((1,33)),seconds=1)
   with patch('training.reference_pose.REF',ref),patch('training.reference_pose.CACHE',cache),patch('training.reference_pose.OUT',out):evaluate(path,identity)
   result=pd.read_csv(out/'pose_accuracy.csv').iloc[0];self.assertEqual(result.pck_005,.5);self.assertEqual(result.detected,.5)
   identity.write_text(json.dumps({'version':1,'identity':{'frame':{'1_full':'different'}}}))
   with patch('training.reference_pose.REF',ref),patch('training.reference_pose.CACHE',cache),patch('training.reference_pose.OUT',out):evaluate(path,identity)
   self.assertEqual(pd.read_csv(out/'pose_accuracy.csv').iloc[0].pck_005,0)
   (cache/'2_roi').mkdir()
   with patch('training.reference_pose.REF',ref),patch('training.reference_pose.CACHE',cache),patch('training.reference_pose.OUT',out):
    evaluate(path,identity,models=['1_full'])
    with self.assertRaises(FileNotFoundError):evaluate(path,identity)
    with self.assertRaisesRegex(ValueError,'Invalid model selection'):evaluate(path,identity,models=['unknown'])

if __name__=='__main__':unittest.main()
