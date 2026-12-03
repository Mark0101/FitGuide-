import json
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from backend.quality import QualityClassifier, summarize
from backend.equipment import EquipmentError
class Response:
    def __init__(self, payload):
        self.status_code = 200
        self.content = json.dumps(payload).encode()

    def json(self):
        return json.loads(self.content)


def observation(label, timestamp=0, confidence=.95):
    return dict(label=label, timestamp=timestamp, confidence=confidence)


class QualityTests(unittest.TestCase):
    def test_noerror_only_clears_its_own_task(self):
        result = summarize('barbell_row', [observation('Lumbar_noerror', i) for i in (1, 2)], 'v1', .8, True)
        statuses = {f['code']: f['status'] for f in result['findings']}
        self.assertEqual(statuses, dict(Lumbar='no_error_detected', TorsoAngle='uncertain'))

    def test_uncertain_wrong_action_low_confidence_and_single_positive(self):
        for samples in ([observation('Lumbar_error')], [observation('SS_error', confidence=.3)],
                        [observation('SS_error')], [observation('SS_error'), observation('SS_noerror', 1)]):
            self.assertEqual(summarize('squat', samples, 'v1', .8, True)['status'], 'uncertain')

    def test_positive_evidence_has_advice_and_timestamps(self):
        result = summarize('squat', [observation('SS_error', i) for i in (1, 2)], 'v1', .8, True)
        self.assertEqual(result['findings'][0]['timestamps'], [1, 2])
        self.assertTrue(result['findings'][0]['advice'])
        self.assertEqual(result['frame_predictions'], [observation('SS_error', i) for i in (1, 2)])
        self.assertFalse(result['calibrated'])

    def test_diagnostic_evidence_preserves_low_confidence_and_competing_task(self):
        observations = [observation('Lumbar_error', 1, .6), observation('TorsoAngle_noerror', 2, .95)]
        result = summarize('barbell_row', observations, 'pending-version', .8, True)
        self.assertEqual(result['frame_predictions'], observations)
        self.assertEqual(result['status'], 'uncertain')
        self.assertEqual(result['findings'][1]['status'], 'uncertain')

    def test_classification_body_token_refresh_and_bad_response(self):
        env = dict(EASYDL_QUALITY_API_URL='https://example.com/classification/model',
                   EASYDL_QUALITY_API_KEY='test', EASYDL_QUALITY_SECRET_KEY='test')
        with patch.dict(os.environ, env, clear=True), \
             patch('backend.equipment.requests.get', return_value=Response({'access_token': 'test'})) as get, \
             patch('backend.equipment.requests.post', side_effect=[Response({'error_code': 110}),
                   Response({'results': [{'name': 'SS_error', 'score': .95}]}),
                   Response({'results': [{'name': 'unexpected', 'score': .95}]})]) as post:
            classifier = QualityClassifier()
            self.assertEqual(classifier.classify(b'image', 1, 'squat')['label'], 'SS_error')
            self.assertEqual(get.call_count, 2)
            self.assertEqual(post.call_args.kwargs['json']['top_num'], 6)
            self.assertNotIn('threshold', post.call_args.kwargs['json'])
            with self.assertRaises(EquipmentError):
                classifier.classify(b'image', 2, 'squat')

    def test_exercise_selection_filters_without_inflating_confidence(self):
        classifier = QualityClassifier()
        payload = {'results': [{'name': 'TorsoAngle_noerror', 'score': .65},
                               {'name': 'SS_error', 'score': .30},
                               {'name': 'SS_noerror', 'score': .05}]}
        with patch.object(classifier, 'require_configured'), patch.object(classifier, '_predict', return_value=payload):
            result = classifier.classify(b'image', 1, 'squat')
        self.assertEqual(result['label'], 'SS_error')
        self.assertEqual(result['confidence'], .30)
        self.assertEqual(result['global_label'], 'TorsoAngle_noerror')
        self.assertEqual(classifier.result('squat', [result])['quality']['status'], 'uncertain')
        with patch.object(classifier, 'require_configured'), patch.object(classifier, '_predict', return_value={
                'results': [{'name': 'SS_noerror', 'score': .9}, {'name': 'Lumbar_error', 'score': .1}]}):
            result = classifier.classify(b'image', 1, 'barbell_row')
        self.assertEqual(result['label'], 'Lumbar_error')
        self.assertEqual(result['confidence'], .1)

    def test_no_matching_label_remains_unknown(self):
        classifier = QualityClassifier()
        with patch.object(classifier, 'require_configured'), patch.object(classifier, '_predict', return_value={
                'results': [{'name': 'TorsoAngle_noerror', 'score': .99}]}):
            result = classifier.classify(b'image', 0, 'squat')
        self.assertIsNone(result['label'])
        self.assertEqual(classifier.result('squat', [result])['quality']['status'], 'uncertain')

    def test_unsupported_exercise_never_calls_provider(self):
        classifier = QualityClassifier()
        with patch.object(classifier, '_predict') as predict:
            with self.assertRaises(EquipmentError) as error:
                classifier.classify(b'image', 0, 'overhead_press')
        self.assertEqual(error.exception.status, 400)
        predict.assert_not_called()

    def test_video_samples_at_most_twelve_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'clip.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            for _ in range(30):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()
            classifier = QualityClassifier()
            with patch.object(classifier, 'require_configured'), \
                 patch.object(classifier, 'classify', side_effect=lambda image, t, exercise: observation('SS_error', t)) as classify, \
                 patch('backend.quality.time.sleep'):
                result = classifier.video(path, 'squat')
            self.assertEqual(classify.call_count, 12)
            self.assertTrue(all(call.args[2] == 'squat' for call in classify.call_args_list))
            self.assertIsNone(result['repetitions'])
            self.assertEqual(result['quality']['findings'][0]['status'], 'error_detected')


class QualityRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend import main
        from fastapi.testclient import TestClient
        cls.main = main
        cls.client = TestClient(main.app)

    def test_image_passes_selected_exercise_to_classifier(self):
        photo = io.BytesIO()
        Image.new('RGB', (80, 80)).save(photo, format='JPEG')
        with patch.object(self.main.quality_classifier, 'classify', return_value=observation('Lumbar_error')) as classify:
            response = self.client.post('/api/analyze/image', files={'image': ('a.jpg', photo.getvalue(), 'image/jpeg')},
                                        data={'exercise': 'barbell_row'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(classify.call_args.args[2], 'barbell_row')

    def test_save_snapshot_is_idempotent_and_owned(self):
        main = self.main
        with tempfile.TemporaryDirectory() as folder, patch.object(main, 'DATA', Path(folder)):
            snapshot = main.quality_classifier.result('barbell_row', [observation('Lumbar_error')])
            response = main.quality_session(snapshot, 'alice')
            sid = response['session_id']
            with self.assertRaises(Exception) as denied:
                main.finish(sid, 'bob')
            self.assertEqual(denied.exception.status_code, 404)
            first = main.finish(sid, 'alice')
            self.assertEqual(first['quality'], snapshot['quality'])
            self.assertEqual(main.finish(sid, 'alice'), first)

    def test_unconfigured_and_unsupported_are_not_normal_results(self):
        with patch.object(self.main, 'authenticate', return_value='local'):
            response = self.client.post('/api/analyze/video', files={'video': ('a.mp4', b'bad')},
                                        data={'exercise': 'overhead_press'})
            self.assertEqual(response.status_code, 400)
        with patch.object(self.main.quality_classifier, 'require_configured', side_effect=EquipmentError(503, 'not configured')):
            response = self.client.post('/api/analyze/video', files={'video': ('a.mp4', b'bad')}, data={'exercise': 'squat'})
            self.assertEqual(response.status_code, 503)

    def test_video_http_flow_needs_no_pose_and_cleans_temporary_upload(self):
        main = self.main
        snapshot = main.quality_classifier.result('squat', [observation('SS_error', i) for i in (1, 2)], 3, True)
        paths = []
        def evaluate(path, exercise):
            self.assertTrue(path.exists())
            paths.append(path)
            return snapshot
        with tempfile.TemporaryDirectory() as folder, patch.object(main, 'DATA', Path(folder)), \
             patch.object(main.quality_classifier, 'require_configured'), \
             patch.object(main.quality_classifier, 'video', side_effect=evaluate), \
             patch.object(main, 'pose_required', side_effect=AssertionError('pose dependency')):
            response = self.client.post('/api/analyze/video', files={'video': ('a.mp4', b'clip')}, data={'exercise': 'squat'})
            self.assertEqual(response.status_code, 200)
            self.assertFalse(paths[0].exists())
            sid = response.json()['session_id']
            saved = self.client.post('/api/session/'+sid+'/finish')
            self.assertEqual(saved.status_code, 200)
            self.assertEqual(saved.json()['quality'], snapshot['quality'])
            self.assertEqual(self.client.post('/api/session/'+sid+'/finish').json(), saved.json())
            with patch.object(main.quality_classifier, 'video', side_effect=EquipmentError(429, 'quota')):
                rejected = self.client.post('/api/analyze/video', files={'video': ('a.mp4', b'clip')}, data={'exercise': 'squat'})
                self.assertEqual(rejected.status_code, 429)
            self.assertFalse(any(Path(folder).glob('tmp*')))


if __name__ == '__main__':
    unittest.main()
