import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import main


def pose(angle):
    world=np.zeros((33,3));visibility=[.95]*33
    for offset,x in ((0,.3),(-1,-.3)):
        world[12+offset]=[x,-2,0]
        world[24+offset]=[x,-1,0]
        world[26+offset]=[x,0,0]
        world[28+offset]=[x+math.sin(math.radians(angle)),-math.cos(math.radians(angle)),0]
    return world,visibility,.7


class LocalVideoRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client=TestClient(main.app)

    def test_upload_shared_coach_replay_times_save_and_cleanup(self):
        values=[170]*6+np.linspace(170,128,12).tolist()+[128]*4+np.linspace(128,170,12).tolist()+[170]*6
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            video=root/'clip.mp4'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(96,96))
            self.assertTrue(writer.isOpened())
            for angle in values:writer.write(np.full((96,96,3),round(angle),np.uint8))
            writer.release()
            data=root/'data';data.mkdir()
            with patch.object(main,'DATA',data),patch.object(main.engine,'infer',side_effect=lambda frame:pose(float(frame[48,48,0]))), \
                 patch.object(main.quality_classifier,'video',side_effect=AssertionError('unexpected cloud call')):
                response=self.client.post('/api/analyze/video-review',files={'video':('clip.mp4',video.read_bytes(),'video/mp4')},data={'exercise':'squat'})
                self.assertEqual(response.status_code,200,response.text)
                result=response.json()
                self.assertEqual(result['coaching']['complete_attempts'],1)
                self.assertEqual(result['coaching']['review_attempts'],1)
                self.assertEqual(result['quality']['provider'],'local-pose-rules')
                self.assertEqual(result['repetitions'],0) # A shallow attempt is still evaluated.
                segment=result['coaching']['attempts'][0]
                self.assertTrue(0<=segment['start_seconds']<segment['end_seconds']<=4)
                self.assertEqual(list(data.iterdir()),[]) # Temporary media removed before return.
                sid=result['session_id']
                saved=self.client.post('/api/session/'+sid+'/finish')
                self.assertEqual(saved.status_code,200)
                self.assertEqual(saved.json()['coaching'],result['coaching'])
                self.assertEqual(self.client.post('/api/session/'+sid+'/finish').json(),saved.json())
                self.assertEqual(self.client.get('/api/sessions').json()[0]['analysis_mode'],'local')

    def test_invalid_empty_and_unsupported_do_not_produce_fake_reports(self):
        for exercise,rotation,content,expected in [('squat',0,b'',400),('squat',0,b'invalid',400),
                                                  ('squat',45,b'invalid',400),('overhead_press',0,b'invalid',400)]:
            response=self.client.post('/api/analyze/video-review',files={'video':('clip.mp4',content)},
                                      data={'exercise':exercise,'rotation':rotation})
            self.assertEqual(response.status_code,expected,response.text)
        self.assertTrue(main.video_gate.acquire(blocking=False));main.video_gate.release()

    def test_camera_http_response_contains_form_and_saved_report(self):
        with tempfile.TemporaryDirectory() as directory,patch.object(main,'DATA',Path(directory)), \
             patch.object(main.engine,'infer',return_value=pose(170)):
            sid=self.client.post('/api/session/start',json={'exercise':'squat'}).json()['session_id']
            frame=np.zeros((64,64,4),np.uint8).tobytes()
            for ms in (0,150,300):
                r=self.client.post(f'/api/session/{sid}/frame?width=64&height=64&ms={ms}',content=frame)
                self.assertEqual(r.status_code,200)
            self.assertEqual(r.json()['form']['status'],'ready')
            self.assertIsNone(r.json()['cue'])
            with patch.object(main.engine,'infer',return_value=(None,None,None)):
                missing=self.client.post(f'/api/session/{sid}/frame?width=64&height=64&ms=450',content=frame)
            self.assertEqual(missing.json()['form']['status'],'unobservable')
            saved=self.client.post('/api/session/'+sid+'/finish').json()
            self.assertEqual(saved['coaching']['provider'],'local-pose-rules')
            main.engine.sessions.pop(sid,None)


if __name__=='__main__':unittest.main()
