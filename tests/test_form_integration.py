"""Wiring test: the spec-driven form judge must actually run in the live path.

``backend/form_engine.py`` shipped with the project but nothing imported it
outside its own unit tests, so none of its checks (depth, torso, knee travel,
heel lift, symmetry, knee valgus) ever reached a device. These cases pin the
integration down at both levels: ``Motion.judge_form`` and ``PoseEngine.analyze``.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.pose_engine import EXERCISES, Motion, PoseEngine, form_specs_for  # noqa: E402
from tests.test_form_engine import VIS, front_pose, heel_up, shallow, side_pose, standard  # noqa: E402

DT = 0.1


def phases(down=1.4, hold=0.2, up=1.2, rest=0.4, dt=DT):
    frames = [i / max(1, int(down / dt) - 1) for i in range(int(down / dt))]
    frames += [1.0] * int(hold / dt)
    frames += [1.0 - i / max(1, int(up / dt) - 1) for i in range(int(up / dt))]
    frames += [0.0] * int(rest / dt)
    return frames


def drive(motion, shape, t0=0.0):
    t = t0
    out = []
    for p in phases():
        world, frontal = shape(p)
        out.append(motion.judge_form(world, VIS, frontal, t))
        t += DT
    return t, out


class MotionWiringTests(unittest.TestCase):
    def test_squat_session_produces_scored_reps(self):
        motion = Motion("squat")
        self.assertIsNone(motion.form_coach)
        drive(motion, standard)
        self.assertEqual(len(motion.form_reps), 1)
        self.assertGreaterEqual(motion.form_reps[0]["score"], 85)
        self.assertEqual(motion.form_reps[0]["issues"], [])
        summary = motion.form_summary()
        self.assertEqual(summary["spec"], "squat")
        self.assertEqual(summary["reps_scored"], 1)
        self.assertGreaterEqual(summary["average_score"], 85)
        self.assertEqual(summary["issue_counts"], {})

    def test_shallow_squat_is_reported_live_and_in_the_rep(self):
        motion = Motion("squat")
        _, out = drive(motion, shallow)
        self.assertTrue(any(i["code"] == "depth" for item in out if item for i in item["issues"]))
        self.assertIn("depth", motion.form_reps[0]["issues"])
        self.assertLess(motion.form_reps[0]["score"], 85)

    def test_heel_lift_reaches_the_session(self):
        motion = Motion("squat")
        drive(motion, heel_up)
        self.assertIn("heel", motion.form_reps[0]["issues"])

    def test_spec_follows_the_camera_view_with_hysteresis(self):
        motion = Motion("squat")
        self.assertEqual(motion.form_spec_for(0.1), "squat")
        self.assertEqual(motion.form_spec_for(0.9), "squat_front")
        # Already on the front spec: only a clear turn back to the side switches.
        motion.form_spec_name = "squat_front"
        self.assertEqual(motion.form_spec_for(0.6), "squat_front")
        self.assertEqual(motion.form_spec_for(0.5), "squat")
        # An unknown view keeps whatever is in use instead of flapping.
        motion.form_spec_name = "squat"
        self.assertEqual(motion.form_spec_for(None), "squat")

    def test_front_spec_reports_knee_valgus(self):
        motion = Motion("squat")
        t = 0.0
        seen = []
        for p in phases():
            payload = motion.judge_form(front_pose(knee_x=0.03, hip_drop=0.25 * p), VIS, 0.9, t)
            t += DT
            if payload:
                seen += [i["code"] for i in payload["issues"]]
        self.assertEqual(motion.form_spec_name, "squat_front")
        self.assertIn("valgus", seen)

    def test_actions_without_a_spec_are_skipped(self):
        for exercise in ("deadlift", "bench_press", "dumbbell_lateral_raise", "pull_up"):
            with self.subTest(exercise=exercise):
                motion = Motion(exercise)
                self.assertIsNone(motion.judge_form(side_pose(0, 0, 0), VIS, 0.1, 0.0))
                self.assertIsNone(motion.form_summary())

    def test_unstable_frames_reset_the_judge(self):
        motion = Motion("squat")
        world, frontal = standard(0.5)
        motion.judge_form(world, VIS, frontal, 0.0)
        self.assertIsNotNone(motion.form_coach)
        self.assertIsNone(motion.judge_form(world, VIS, frontal, 0.1, unstable=True))
        self.assertEqual(motion.form_coach.rep_frames, 0)

    def test_specs_are_discovered_from_disk(self):
        self.assertEqual(form_specs_for("squat"), ("squat", "squat_front"))
        self.assertEqual(form_specs_for("deadlift"), (None, None))


class EnginePayloadTests(unittest.TestCase):
    """analyze() must expose the judge without disturbing the rule coach."""

    def engine(self, shape):
        engine = object.__new__(PoseEngine)

        def infer(frame):
            return np.asarray(shape, dtype=float), np.asarray(VIS), 0.1

        engine.infer = infer
        return engine

    def test_analyze_returns_form_detail_next_to_form(self):
        engine = self.engine(standard(0.0)[0])
        motion = Motion("squat")
        reply = engine.analyze(np.zeros((64, 64, 3), np.uint8), "squat", motion, 0.0)
        self.assertIn("form", reply)
        self.assertIn("form_detail", reply)
        self.assertIsNotNone(reply["form_detail"])
        self.assertEqual(reply["form_detail"]["spec"], "squat")
        self.assertIn("score", reply["form_detail"])
        self.assertIn("phase_name", reply["form_detail"])
        self.assertIn("form_cue", reply)

    def test_form_detail_is_none_for_actions_without_a_spec(self):
        engine = self.engine(standard(0.0)[0])
        motion = Motion("deadlift")
        reply = engine.analyze(np.zeros((64, 64, 3), np.uint8), "deadlift", motion, 0.0)
        self.assertIsNone(reply["form_detail"])
        self.assertIsNone(reply["form_cue"])
        self.assertIn("form", reply)

    def test_a_full_rep_scores_through_the_engine(self):
        engine = self.engine(standard(0.0)[0])
        motion = Motion("squat")
        t = 0.0
        for p in phases():
            engine.infer = (lambda frame, p=p: (np.asarray(standard(p)[0], dtype=float),
                                                np.asarray(VIS), 0.1))
            engine.analyze(np.zeros((64, 64, 3), np.uint8), "squat", motion, t)
            t += DT
        self.assertEqual(len(motion.form_reps), 1)
        self.assertGreaterEqual(motion.form_reps[0]["score"], 85)


if __name__ == "__main__":
    unittest.main()
