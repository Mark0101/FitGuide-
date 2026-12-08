"""Exercise the actual integration and rollback without touching live records."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from backend.plan_model import build_plan
from backend.pose_engine import Motion, PoseEngine
from tests import test_live_form as live_form
from tests.test_form_engine import standard, shallow

ROOT = Path(__file__).resolve().parents[1]


class OnboardIntegrationTests(unittest.TestCase):
    analyze = live_form.LiveFormTests.analyze
    drive = live_form.LiveFormTests.drive

    def setUp(self):
        self.engine = PoseEngine.__new__(PoseEngine)
        self.frame = np.zeros((64, 64, 3), dtype=np.uint8)

    def test_youth_never_builds_weight_target_or_adult_plan(self):
        for age in [10, 13, 16, 17]:
            result = build_plan(None, None, age)
            self.assertEqual(result['profile'], {'age': age})
            for key in ['bmi', 'bmi_class', 'target', 'plan']:
                self.assertIsNone(result[key])
        for age in [9, 101, 17.5, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                build_plan(170, 65, age)

    def test_python_javascript_plan_parity(self):
        script = "const m=require('./miniprogram/utils/plan_model'); console.log(JSON.stringify([m.buildPlan(null,null,16),m.buildPlan(170,65,20),m.buildPlan(165,60,65)]))"
        output = subprocess.check_output(['node', '-e', script], cwd=ROOT, text=True, encoding='utf-8')
        expected = [build_plan(None,None,16), build_plan(170,65,20), build_plan(165,60,65)]
        actual = json.loads(output)
        for python, js in zip(expected, actual):
            self.assertEqual(python['profile'], js['profile'])
            self.assertEqual(python['plan'], js['plan'])
            self.assertEqual(python['exercises'], js['exercises'])

    def test_visible_shallow_attempt_count_and_summary_agree(self):
        motion = Motion('squat')
        # Enter the counter's measurable range but reverse before the full-depth threshold.
        outputs = self.drive(motion, lambda p: standard(.6*p))
        summary = motion.summary()
        self.assertEqual(outputs[-1]['repetitions'], 1)
        self.assertEqual(summary['repetitions'], 1)
        self.assertEqual(summary['legacy_full_repetitions'], 0)
        self.assertEqual(summary['coaching']['review_attempts'], 1)
        self.assertIn('form', outputs[-1])
        self.assertIn('form_summary', summary)
        self.assertEqual(sum(bool(o['cue']) for o in outputs), 1)

    def test_interruption_does_not_complete_attempt_and_flag_restores_legacy(self):
        motion = Motion('squat')
        for i, p in enumerate([0.]*5 + list(np.linspace(0.,.8,10))):
            world, frontal = standard(p)
            self.analyze(motion, world, frontal, i*.15)
        motion.reset_partial()
        self.assertEqual(motion.summary()['repetitions'], 0)
        self.assertEqual(motion.summary()['coaching']['uncertain_attempts'], 1)
        with patch.dict(os.environ, {'FITGUIDE_REALTIME_COACH':'0'}):
            old = Motion('squat')
        self.drive(old, shallow)
        self.assertEqual(old.summary()['repetitions'], 0)
        self.assertNotIn('coaching', old.summary())
        self.assertIn('form_summary', old.summary())

    def test_finish_keeps_partial_attempt_uncertain_and_preserves_saved_record(self):
        from fastapi.testclient import TestClient
        from backend import main
        with tempfile.TemporaryDirectory() as folder, patch.object(main,'DATA',Path(folder)), \
             patch.object(main.auth,'owner',return_value='onboard-test'), TestClient(main.app) as client:
            sid=client.post('/api/session/start',json={'exercise':'squat'}).json()['session_id']
            try:
                motion=main.engine.session(sid)
                for i,p in enumerate([0.]*5+list(np.linspace(0.,.8,10))):
                    world,frontal=standard(p)
                    self.analyze(motion,world,frontal,i*.15)
                result=client.post(f'/api/session/{sid}/finish').json()
                self.assertEqual(result['repetitions'],0)
                self.assertEqual(result['coaching']['uncertain_attempts'],1)
                self.assertEqual(client.post(f'/api/session/{sid}/finish').json(),result)
                self.assertEqual(client.get('/api/sessions').json(),[result])
            finally:
                main.engine.sessions.pop(sid,None)

    def test_rollback_restores_dirty_bytes_and_refuses_later_edits(self):
        backup_rel = Path('work/onboard-integration-20261208')
        if not (ROOT/backup_rel/'manifest.json').is_file():
            self.skipTest('Local rollback snapshot is intentionally excluded from Git')
        records = json.loads((ROOT/backup_rel/'manifest.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            shutil.copytree(ROOT/backup_rel, target/backup_rel)
            shutil.copy2(ROOT/'work/onboard_release_backup.py', target/'work/onboard_release_backup.py')
            # Seal only the temporary workspace; never run restore in the real project.
            for r in records:
                r.pop('after', None)
                live = ROOT/r['path']
                if live.is_file():
                    out = target/r['path'];out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(live,out)
            (target/backup_rel/'manifest.json').write_text(json.dumps(records),encoding='utf-8')
            cmd = [sys.executable,'-B',str(target/'work/onboard_release_backup.py')]
            subprocess.run(cmd+['seal'],check=True,capture_output=True)
            edited = target/'backend/pose_engine.py'
            after = edited.read_bytes();edited.write_bytes(after+b'\n# later work\n')
            self.assertNotEqual(subprocess.run(cmd+['restore'],capture_output=True).returncode,0)
            self.assertTrue((target/'backend/realtime_coach.py').exists())
            edited.write_bytes(after)
            subprocess.run(cmd+['restore'],check=True,capture_output=True)
            for r in records:
                path=target/r['path']
                if r['before'] is None:self.assertFalse(path.exists(),r['path'])
                else:self.assertEqual(path.read_bytes(),(ROOT/backup_rel/'before'/r['path']).read_bytes(),r['path'])


if __name__ == '__main__':
    unittest.main()
