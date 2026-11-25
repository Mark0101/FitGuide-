import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from training.roi_review import complete

class CompletionValidationTest(unittest.TestCase):
 def test_missing_frame_rejected_before_scoring_or_archiving(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);(root/'manifest.json').write_text(json.dumps({'items':[{'id':'a'}]}))
   path=root/'identity.json';path.write_text(json.dumps({'version':1,'identity':{}}))
   with patch('training.roi_review.pose.REF',root):
    with self.assertRaisesRegex(ValueError,'frame IDs'):complete(path)

 def test_missing_crop_decision_rejected_without_inferring_correct_subject(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);(root/'manifest.json').write_text(json.dumps({'items':[{'id':'a'}]}))
   path=root/'identity.json';path.write_text(json.dumps({'version':1,'identity':{'a':{'1_full':'same','2_full':'same','1_roi':'same'}}}))
   with patch('training.roi_review.pose.REF',root):
    with self.assertRaisesRegex(ValueError,'2_roi'):complete(path)

if __name__=='__main__':unittest.main()
