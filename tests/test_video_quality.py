import base64
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from backend.equipment import EquipmentError
from backend.quality import QualityClassifier
from backend.video_quality import VideoQualityModel, prepare_video


def settings(*codes):
    result = {'EASYDL_VIDEO_API_KEY': 'test-key', 'EASYDL_VIDEO_SECRET_KEY': 'test-secret'}
    for code in codes:
        result['EASYDL_'+code.upper()+'_API_URL'] = 'https://example.com/video/'+code
        result['EASYDL_'+code.upper()+'_MODEL_VERSION'] = 'published-'+code
    return result


def predictions(code, error=True):
    return {'results': [{'name':code+'_error', 'score':.95 if error else .05},
                        {'name':code+'_noerror', 'score':.05 if error else .95}]}


class Response:
    status_code = 200

    def __init__(self, payload):
        self.content = json.dumps(payload).encode()

    def json(self):
        return json.loads(self.content)


def video_fixture(path, seconds=3):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64,64))
    if not writer.isOpened():
        raise AssertionError('Cannot create video fixture')
    for i in range(seconds*10):
        writer.write(np.full((64,64,3), i*7 % 255, dtype=np.uint8))
    writer.release()


class VideoQualityTests(unittest.TestCase):
    def test_video_body_token_refresh_and_credentials_are_server_only(self):
        with patch.dict(os.environ, settings('Elbow'), clear=True), \
             patch('backend.equipment.requests.get', return_value=Response({'access_token':'token'})) as auth, \
             patch('backend.equipment.requests.post', side_effect=[Response({'error_code':110}), Response(predictions('Elbow'))]) as post:
            model = VideoQualityModel('Elbow')
            result = model.classify_video(b'video-content', 3)
        self.assertEqual(result['status'], 'error_detected')
        self.assertEqual(auth.call_count, 2)
        body = post.call_args.kwargs['json']
        self.assertEqual(body, {'video':base64.b64encode(b'video-content').decode(), 'top_num':2})
        self.assertNotIn('test-key', json.dumps(result))
        self.assertNotIn('test-secret', json.dumps(model.status()))
        self.assertEqual(result['timestamps'], [])  # Clip classification cannot locate the error frame.
        self.assertEqual(result['segments'], [{'start_seconds':0., 'end_seconds':3}])

    def test_bad_labels_duplicate_labels_and_nonfinite_scores_are_rejected(self):
        with patch.dict(os.environ, settings('Elbow'), clear=True):
            model = VideoQualityModel('Elbow')
        bad = [predictions('Knees'), {}, {'results':[]}, {'results':[{}]},
               {'results':[{'name':['Elbow_error'],'score':.95}]},
               {'results':[{'name':'Elbow_error','score':float('nan')}]},
               {'results':[{'name':'Elbow_error','score':1.1}]},
               {'results':[{'name':'Elbow_error','score':.9}]*2}]
        for payload in bad:
            with self.subTest(payload=payload), patch.object(model, '_predict', return_value=payload):
                with self.assertRaises(EquipmentError):
                    model.classify_video(b'video', 3)
        with patch.object(model, '_predict', return_value={'results':[{'name':'Elbow_error','score':.6}]}):
            self.assertEqual(model.classify_video(b'video',3)['status'], 'uncertain')

    def test_per_model_credentials_and_selected_exercise_configuration(self):
        env = dict(settings('Elbow'), EASYDL_ELBOW_API_KEY='own-key', EASYDL_ELBOW_SECRET_KEY='own-secret')
        with patch.dict(os.environ, env, clear=True):
            classifier = QualityClassifier()
        self.assertEqual(classifier.video_models['Elbow'].key, 'own-key')
        classifier.require_configured('overhead_press', video=True)
        with self.assertRaises(EquipmentError):
            classifier.require_configured('barbell_row', video=True)
        with self.assertRaises(EquipmentError):
            classifier.require_configured('squat', video=True)
        state = classifier.status()
        self.assertTrue(state['video_models']['Elbow']['configured'])
        self.assertFalse(state['video_models']['Knees']['configured'])
        self.assertNotIn('own-secret', json.dumps(state))

    def test_unknown_version_does_not_block_or_turn_model_id_into_version(self):
        env=settings('KIE')
        env.pop('EASYDL_KIE_MODEL_VERSION')
        env['EASYDL_KIE_MODEL_ID']='737377'
        with patch.dict(os.environ,env,clear=True):
            model=VideoQualityModel('KIE')
        self.assertTrue(model.status()['configured'])
        self.assertEqual(model.status()['model_id'],'737377')
        self.assertEqual(model.status()['model_version'],'unversioned')
        with patch.object(model,'_predict',return_value=predictions('KIE')):
            result=model.classify_video(b'clip',3)
        self.assertEqual(result['model_id'],'737377')
        self.assertEqual(result['model_version'],'unversioned')

    def test_local_configuration_accepts_blank_versions_without_showing_secrets(self):
        import run_fitguide
        output=io.StringIO()
        with patch.dict(os.environ,{},clear=True), \
             patch('sys.argv',['run_fitguide.py','--configure-video-quality']), \
             patch('builtins.input',side_effect=['','']*4), \
             patch('run_fitguide.getpass.getpass',side_effect=['private-key','private-secret']) as credentials, \
             patch('uvicorn.run') as run, redirect_stdout(output):
            run_fitguide.main()
            for task in ('KIE','KFE','ELBOW','KNEES'):
                self.assertEqual(os.environ['EASYDL_'+task+'_MODEL_VERSION'],'unversioned')
            for task in ('KIE','KFE','Elbow','Knees'):
                model=VideoQualityModel(task)
                self.assertEqual(model.key,'private-key')
                self.assertEqual(model.secret,'private-secret')
                self.assertTrue(model.status()['configured'])
            self.assertEqual(credentials.call_count,2)
            run.assert_called_once()
        self.assertNotIn('private-key',output.getvalue())
        self.assertNotIn('private-secret',output.getvalue())

    def test_full_clip_encoding_preserves_beginning_end_and_payload_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp)/'input.avi', Path(tmp)/'output.mp4'
            video_fixture(source)
            clip = prepare_video(source, destination, 3)
            self.assertLess(len(base64.b64encode(clip)),4_000_000)
            cap = cv2.VideoCapture(str(destination))
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            cap.release()
            self.assertEqual(len(frames),30)
            self.assertLess(frames[0].mean(),10)
            self.assertGreater(frames[-1].mean(),180)
            with self.assertRaises(EquipmentError):
                prepare_video(source,destination,11)

    def test_overhead_press_runs_two_video_models_and_never_image_classifier(self):
        with patch.dict(os.environ, settings('Elbow','Knees'), clear=True):
            classifier = QualityClassifier()
        def respond(url, **kwargs):
            self.assertIn('video',kwargs['json'])
            self.assertNotIn('image',kwargs['json'])
            return Response(predictions(url.rsplit('/',1)[-1]))
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'input.avi'; video_fixture(source)
            with patch('backend.equipment.requests.get', return_value=Response({'access_token':'token'})), \
                 patch('backend.equipment.requests.post', side_effect=respond) as post, \
                 patch.object(classifier, 'classify') as image:
                result = classifier.video(source,'overhead_press')
        self.assertEqual(post.call_count,2)
        image.assert_not_called()
        self.assertEqual({f['code']:f['status'] for f in result['quality']['findings']},
                         {'Elbow':'error_detected','Knees':'error_detected'})
        self.assertEqual(result['quality']['frames_analyzed'],0)
        self.assertEqual(result['quality']['clips_analyzed'],1)
        self.assertFalse(result['quality']['calibrated'])
        self.assertEqual(len(result['feedback_summary']),2)

    def test_failure_and_missing_model_do_not_clear_other_error(self):
        for configured in [('Elbow','Knees'),('Elbow',)]:
            with self.subTest(configured=configured), patch.dict(os.environ, settings(*configured), clear=True):
                classifier = QualityClassifier()
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp)/'clip.avi'; video_fixture(source)
                with patch('backend.quality.prepare_video', return_value=b'clip'), \
                     patch.object(classifier.video_models['Elbow'], '_predict', return_value=predictions('Elbow')), \
                     patch.object(classifier.video_models['Knees'], '_predict', side_effect=EquipmentError(429,'quota')):
                    result = classifier.video(source,'overhead_press')
            statuses = {f['code']:f['status'] for f in result['quality']['findings']}
            self.assertEqual(statuses, {'Elbow':'error_detected','Knees':'uncertain'})
            self.assertEqual(result['quality']['status'],'uncertain')

    def test_wrong_elbow_model_is_explicitly_pending_and_preserves_knees_result(self):
        with patch.dict(os.environ,settings('Elbow','Knees'),clear=True):
            classifier=QualityClassifier()
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'clip.avi'; video_fixture(source)
            with patch('backend.quality.prepare_video',return_value=b'clip'), \
                 patch.object(classifier.video_models['Elbow'],'_predict',return_value=predictions('Knees')), \
                 patch.object(classifier.video_models['Knees'],'_predict',return_value=predictions('Knees')):
                result=classifier.video(source,'overhead_press')
        findings={f['code']:f for f in result['quality']['findings']}
        self.assertEqual(findings['Elbow']['status'],'uncertain')
        self.assertEqual(findings['Elbow']['model_state'],'pending_replacement')
        self.assertIn('模型待更新',findings['Elbow']['title'])
        self.assertEqual(findings['Elbow']['advice'],'')
        self.assertEqual(findings['Knees']['status'],'error_detected')
        self.assertEqual([f['code'] for f in result['feedback_summary']],['Knees'])

    def test_squat_combines_ss_and_two_video_tasks_without_cross_action_calls(self):
        with patch.dict(os.environ, settings('KIE','KFE'), clear=True):
            classifier = QualityClassifier()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'clip.avi'; video_fixture(source)
            with patch('backend.quality.prepare_video', return_value=b'clip'), \
                 patch('backend.quality.time.sleep'), \
                 patch.object(classifier,'classify',return_value={'label':'SS_error','confidence':.95,'timestamp':0}), \
                 patch.object(classifier.video_models['KIE'],'_predict',return_value=predictions('KIE')) as kie, \
                 patch.object(classifier.video_models['KFE'],'_predict',return_value=predictions('KFE',False)), \
                 patch.object(classifier.video_models['Elbow'],'_predict') as elbow:
                result=classifier.video(source,'squat')
        # 膝内扣降级为研究项：仍然调用、仍然留痕，但不进用户可见的 findings。
        kie.assert_called_once()
        self.assertEqual({f['code']:f['status'] for f in result['quality']['findings']},
                         {'SS':'error_detected','KFE':'no_error_detected'})
        research={f['code']:f for f in result['quality']['research_findings']}
        self.assertEqual(research['KIE']['status'],'research_only')
        self.assertEqual(research['KIE']['title'],'膝部内移：本版不给出结论')
        self.assertEqual(research['KIE']['advice'],'')
        self.assertEqual([f['code'] for f in result['feedback_summary']],['SS'])
        self.assertIn('本版暂不判断：膝部内移', result['quality']['notice'])
        elbow.assert_not_called()

    def test_long_video_and_oversized_payload_never_reach_provider(self):
        with patch.dict(os.environ, settings('Knees'), clear=True):
            classifier = QualityClassifier()
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'long.avi'; video_fixture(source,11)
            with patch.object(classifier.video_models['Knees'],'_predict') as predict:
                with self.assertRaises(EquipmentError) as error:
                    classifier.video(source,'overhead_press')
                self.assertEqual(error.exception.status,400)
                with self.assertRaises(EquipmentError):
                    classifier.video_models['Knees'].classify_video(b'0'*3_000_001,3)
                with self.assertRaises(EquipmentError):
                    classifier.video_models['Knees'].classify_video(b'',3)
            predict.assert_not_called()

    def test_all_video_models_failed_returns_service_error(self):
        with patch.dict(os.environ, settings('Elbow','Knees'), clear=True):
            classifier=QualityClassifier()
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'clip.avi'; video_fixture(source)
            with patch('backend.quality.prepare_video',return_value=b'clip'), \
                 patch.object(classifier.video_models['Elbow'],'_predict',side_effect=EquipmentError(504,'timeout')), \
                 patch.object(classifier.video_models['Knees'],'_predict',side_effect=EquipmentError(429,'quota')):
                with self.assertRaises(EquipmentError) as error:
                    classifier.video(source,'overhead_press')
                self.assertEqual(error.exception.status,503)

    def test_overhead_press_http_save_history_and_image_rejection(self):
        from backend import main
        from fastapi.testclient import TestClient
        client=TestClient(main.app)
        with patch.dict(os.environ, settings('Elbow','Knees'), clear=True):
            classifier=QualityClassifier()
        with tempfile.TemporaryDirectory() as tmp, patch.object(main,'DATA',Path(tmp)), \
             patch.object(main,'quality_classifier',classifier):
            source=Path(tmp)/'clip.avi'; video_fixture(source)
            with patch('backend.quality.prepare_video',return_value=b'clip'), \
                 patch.object(classifier.video_models['Elbow'],'_predict',return_value=predictions('Knees')), \
                 patch.object(classifier.video_models['Knees'],'_predict',return_value=predictions('Knees')):
                response=client.post('/api/analyze/video',files={'video':('clip.mp4',source.read_bytes(),'video/mp4')},data={'exercise':'overhead_press'})
            self.assertEqual(response.status_code,200,response.text)
            result=response.json()
            findings={f['code']:f for f in result['quality']['findings']}
            self.assertEqual(findings['Elbow']['model_state'],'pending_replacement')
            self.assertEqual(findings['Elbow']['status'],'uncertain')
            self.assertEqual(findings['Knees']['status'],'error_detected')
            saved=client.post('/api/session/'+result['session_id']+'/finish')
            self.assertEqual(saved.status_code,200)
            self.assertEqual(saved.json()['quality'],result['quality'])
            self.assertEqual(client.get('/api/sessions').json()[0]['quality'],result['quality'])
            self.assertFalse(list(Path(tmp).glob('tmp*')))
            photo=io.BytesIO(); Image.new('RGB',(80,80)).save(photo,format='JPEG')
            rejected=client.post('/api/analyze/image',files={'image':('a.jpg',photo.getvalue(),'image/jpeg')},data={'exercise':'overhead_press'})
            self.assertEqual(rejected.status_code,400)


if __name__=='__main__':
    unittest.main()
