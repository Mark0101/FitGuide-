"""Exercise the live wiring using deterministic landmarks, without cloud calls."""
import json
import contextlib
import io
import runpy
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from backend.pose_engine import Motion, PoseEngine
from tests.test_form_engine import VIS, front_pose, shallow, standard


class LiveFormTests(unittest.TestCase):
    def setUp(self):
        self.engine = PoseEngine.__new__(PoseEngine)
        self.frame = np.zeros((64, 64, 3), dtype=np.uint8)

    def analyze(self, motion, world, frontal, t, **kwargs):
        world = np.asarray(world) if world is not None else None
        with patch.object(self.engine, 'infer', return_value=(world, VIS, frontal)):
            return self.engine.analyze(self.frame, motion.exercise, motion, t, **kwargs)

    def drive(self, motion, shape, start=0.):
        outputs = []
        phases = [0.]*5 + list(np.linspace(0., 1., 16)) + [1.]*3 + list(np.linspace(1., 0., 16)) + [0.]*5
        for i, p in enumerate(phases):
            world, frontal = shape(p)
            outputs.append(self.analyze(motion, world, frontal, start+i*.15))
        return outputs

    def test_live_squat_returns_form_and_saves_reference_score(self):
        motion = Motion('squat')
        out = self.drive(motion, standard)
        self.assertEqual(motion.repetitions, 1)
        self.assertEqual(motion.summary()['form_summary']['repetitions_analyzed'], 1)
        self.assertGreaterEqual(motion.summary()['form_summary']['average_score'], 85)
        self.assertFalse(out[-1]['form']['calibrated'])

    def test_shallow_squat_is_judged_without_incrementing_full_rep_counter(self):
        motion = Motion('squat')
        out = self.drive(motion, shallow)
        self.assertEqual(motion.repetitions, 0)
        self.assertEqual(len(motion.form_reps), 1)
        self.assertIn('depth', motion.form_reps[0]['issues'])
        self.assertEqual(sum(bool(p['cue']) for p in out), 1)
        self.assertIn('form_depth', {f['code'] for f in motion.summary()['feedback_summary']})

    def test_view_switch_resets_partial_but_preserves_completed_assessments(self):
        motion = Motion('squat')
        self.drive(motion, standard)
        for i in range(7):
            result = self.analyze(motion, front_pose(.07), .95, 8.+i*.15)
        self.assertEqual(result['form']['spec_id'], 'squat_front')
        self.assertIn('valgus', [p['code'] for p in result['form']['issues']])
        self.assertNotIn('depth', motion.coach.checks)
        self.assertEqual(len(motion.form_reps), 1)

    def test_missing_pose_and_reset_clear_partial_form(self):
        motion = Motion('squat')
        world, frontal = shallow(.8)
        self.analyze(motion, world, frontal, 0.)
        result = self.analyze(motion, None, None, .15)
        self.assertIsNone(result['form']['score'])
        world, frontal = standard(0.)
        result = self.analyze(motion, world, frontal, .3, reset=True)
        self.assertEqual(motion.form_reps, [])
        self.assertIsNone(result['form']['last_rep'])
        self.assertIsNone(result['cue'])

    def test_other_actions_keep_original_response(self):
        motion = Motion('deadlift')
        world, frontal = standard(0.)
        result = self.analyze(motion, world, frontal, 0.)
        self.assertNotIn('form', result)
        self.assertNotIn('form_summary', motion.summary())

    def test_live_http_finish_persists_form_and_is_idempotent(self):
        from fastapi.testclient import TestClient
        from backend import main
        with tempfile.TemporaryDirectory() as folder, patch.object(main, 'DATA', Path(folder)), \
             patch.object(main.engine, 'infer', return_value=(np.asarray(standard(0.)[0]), VIS, .1)), \
             patch.object(main.auth, 'owner', return_value='form-test'), TestClient(main.app) as client:
            sid = client.post('/api/session/start', json={'exercise': 'squat'}).json()['session_id']
            try:
                response = client.post(f'/api/session/{sid}/frame?width=64&height=64&ms=100',
                                       content=bytes(64*64*4), headers={'content-type':'application/octet-stream'})
                self.assertEqual(response.status_code, 200)
                self.assertIn('form', response.json())
                motion = main.engine.session(sid)
                self.drive(motion, shallow, start=1.)
                saved = client.post(f'/api/session/{sid}/finish').json()
                self.assertEqual(saved['form_summary']['repetitions_analyzed'], 1)
                self.assertEqual(client.post(f'/api/session/{sid}/finish').json(), saved)
                self.assertEqual(client.get('/api/sessions').json(), [saved])
                json.dumps(saved, allow_nan=False)
            finally:
                main.engine.sessions.pop(sid, None)

    def test_server_bundle_contains_rules_without_private_data(self):
        root = Path(__file__).resolve().parents[1]
        open_tar = tarfile.open
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'server.tar.gz'
            with patch('tarfile.open', side_effect=lambda path, mode: open_tar(target, mode)), \
                 contextlib.redirect_stdout(io.StringIO()):
                runpy.run_path(str(root/'deploy/package.py'))
            with open_tar(target) as bundle:
                names = bundle.getnames()
            self.assertIn('backend/form_specs/squat.json', names)
            self.assertIn('backend/form_specs/squat_front.json', names)
            self.assertNotIn('deploy/fitguide.env', names)


if __name__ == '__main__':
    unittest.main()
