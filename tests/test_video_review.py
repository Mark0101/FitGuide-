"""Merged local-video route must use the separate realtime coach."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from backend.pose_engine import PoseEngine
from backend.video_review import review_video
from tests.test_form_engine import standard, VIS


class VideoReviewTests(unittest.TestCase):
    def test_video_uses_realtime_coach_and_finishes_a_visible_cycle(self):
        phases=[0.]*5+list(np.linspace(0.,.6,16))+[.6]*3+list(np.linspace(.6,0.,16))+[0.]*5
        current=[0.]
        class Capture:
            index=0
            def isOpened(self):return True
            def get(self,key):return {cv2.CAP_PROP_FPS:10.,cv2.CAP_PROP_FRAME_COUNT:len(phases),cv2.CAP_PROP_FRAME_WIDTH:64,cv2.CAP_PROP_FRAME_HEIGHT:64}[key]
            def read(self):
                if self.index>=len(phases):return False,None
                current[0]=phases[self.index];self.index+=1
                return True,np.zeros((64,64,3),dtype=np.uint8)
            def release(self):pass
        engine=PoseEngine.__new__(PoseEngine)
        def infer(frame):
            world,frontal=standard(current[0]);return np.asarray(world),VIS,frontal
        engine.infer=infer;engine.pose=object()
        with patch('backend.video_review.cv2.VideoCapture',return_value=Capture()):
            result=review_video('synthetic.mp4','squat',engine)
        self.assertTrue(result['detected'])
        self.assertEqual(result['repetitions'],1)
        self.assertEqual(result['quality']['complete_attempts'],1)
        self.assertIn('range',[f['code'] for f in result['quality']['findings']])
        self.assertFalse(result['quality']['calibrated'])

    def test_route_keeps_auth_and_does_not_replace_easydl_quality(self):
        from fastapi.testclient import TestClient
        from backend import main
        summary={'detected':True,'exercise':'squat','repetitions':1,'quality':{'provider':'local-pose-rules','findings':[]}}
        with tempfile.TemporaryDirectory() as folder,patch.object(main,'DATA',Path(folder)), \
             patch.object(main.auth,'owner',return_value='video-review-test'), \
             patch.object(main,'review_video',return_value=summary),TestClient(main.app) as client:
            r=client.post('/api/analyze/video-review',data={'exercise':'squat'},files={'video':('test.mp4',b'synthetic','video/mp4')})
            self.assertEqual(r.status_code,200)
            sid=r.json()['session_id']
            try:
                saved=client.post(f'/api/session/{sid}/finish').json()
                self.assertEqual(saved['quality'],summary['quality'])
                self.assertEqual(client.post(f'/api/session/{sid}/finish').json(),saved)
                self.assertEqual(client.get('/api/sessions').json(),[saved])
                self.assertEqual(client.post('/api/analyze/video-review',data={'exercise':'squat','rotation':45},files={'video':('test.mp4',b'x','video/mp4')}).status_code,400)
            finally:main.quality_sessions.pop(sid,None)


if __name__=='__main__':unittest.main()
