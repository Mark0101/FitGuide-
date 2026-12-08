import tempfile,unittest
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from training.validate_phone_videos import contact
from training.pose_features import read_frames

class PhoneVideoTest(unittest.TestCase):
 def test_video_decoding_and_contact_sheet_keep_original_frame_indices(self):
  with tempfile.TemporaryDirectory() as temp:
   source=Path(temp)/'sample.avi';writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),10,(80,100))
   self.assertTrue(writer.isOpened())
   for n in range(12):writer.write(np.full((100,80,3),n*15,dtype=np.uint8))
   writer.release();frames=list(read_frames(source,'video',6));self.assertEqual(len(frames),6)
   self.assertLess(float(frames[0].mean()),float(frames[-1].mean()))
   target=Path(temp)/'contact.jpg';contact(frames,[0,2,4,7,9,11],target)
   with Image.open(target) as im:self.assertEqual(im.size,(960,940))

if __name__=='__main__':unittest.main()
