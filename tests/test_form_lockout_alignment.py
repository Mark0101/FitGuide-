"""Regressions for the three defects found after the judge was wired in.

1. The judge only settled a rep at a perfect lockout (knee >= 164 deg) while the
   rep counter accepts >= 151 deg, so anyone who stands with slightly soft knees
   was counted but never scored.
2. A continuous check that was skipped (wrong camera view / wrong phase) kept
   the verdicts it had collected, so turning back re-fired the issue at once.
3. Scored reps carried the counter's number and no spec name, so the review
   list could repeat an index and could not tell a side rep from a front one.
"""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

from backend.form_engine import FormCoach, load_spec  # noqa: E402
from backend.pose_engine import Motion  # noqa: E402
from tests.test_form_engine import SHIN, THIGH, TORSO, VIS, front_pose, side_pose  # noqa: E402

DT = 0.1


def frames(down=1.4, hold=0.2, up=1.2, rest=0.6):
    out = [i / max(1, int(down / DT) - 1) for i in range(int(down / DT))]
    out += [1.0] * int(hold / DT)
    out += [1.0 - i / max(1, int(up / DT) - 1) for i in range(int(up / DT))]
    out += [0.0] * int(rest / DT)
    return out


def drive(coach, shape, seq=None, t0=0.0):
    t, reps, out = t0, [], []
    for p in (seq if seq is not None else frames()):
        world, frontal = shape(p)
        payload = coach.update(world, VIS, frontal, t)
        out.append(payload)
        if "rep" in payload:
            reps.append(payload["rep"])
        t += DT
    return t, reps, out


def soft_knees(gap):
    """Standing knee angle is 180-gap; the descent itself is a textbook squat."""
    def shape(p):
        return side_pose(gap * (1 - p) + 95 * p, 20 * p, 5 + 33 * p), 0.1
    return shape


def front_squat(p, knee_x=0.1):
    """Frontal squat. Shoulders span x so the view reads as front-on, while the
    knee travels the same range as the sagittal fixture."""
    a, b, t = math.radians(95 * p), math.radians(20 * p), math.radians(5 + 33 * p)
    world = [[0.0, 0.0, 0.0] for _ in range(33)]
    for off, sx in ((0, 1.0), (1, -1.0)):
        ankle = (sx * 0.11, 0.0, 0.0)
        knee = (sx * knee_x, SHIN * math.cos(b), SHIN * math.sin(b))
        hip = (sx * 0.09, knee[1] + THIGH * math.cos(a), knee[2] + THIGH * math.sin(a))
        shoulder = (sx * 0.19, hip[1] + TORSO * math.cos(t), hip[2] + TORSO * math.sin(t))
        for idx, pt in ((11, shoulder), (23, hip), (25, knee), (27, ankle),
                        (29, (sx * 0.08, 0.0, -0.07)), (31, (sx * 0.14, 0.0, 0.18))):
            world[idx + off] = [pt[0], -pt[1], pt[2]]
    return world


class SoftLockoutTests(unittest.TestCase):
    def test_standing_without_locking_out_still_scores(self):
        for gap in (10, 16, 20, 25):
            with self.subTest(standing_knee=180 - gap):
                coach = FormCoach(load_spec("squat"))
                _, reps, _ = drive(coach, soft_knees(gap))
                self.assertEqual(len(reps), 1, "计数教练已算一次，规范评分不能丢")
                self.assertIsNotNone(reps[0]["score"])

    def test_the_lockout_check_is_judged_at_the_posture_actually_held(self):
        coach = FormCoach(load_spec("squat"))
        _, reps, _ = drive(coach, soft_knees(22))
        # 158 deg is short of the 162 deg "good" line, so it must be scored
        # rather than silently skipped.
        self.assertIn("lockout", reps[0]["checks"])
        self.assertLess(reps[0]["checks"]["lockout"], 1.0)
        self.assertGreater(reps[0]["checks"]["lockout"], 0.55)

    def test_a_genuinely_soft_lockout_is_flagged(self):
        coach = FormCoach(load_spec("squat"))
        _, reps, _ = drive(coach, soft_knees(28))
        self.assertIn("lockout", reps[0]["issues"])

    def test_a_full_lockout_is_unaffected(self):
        coach = FormCoach(load_spec("squat"))
        _, reps, out = drive(coach, soft_knees(0))
        self.assertEqual(len(reps), 1)
        self.assertGreaterEqual(reps[0]["score"], 85)
        self.assertEqual(reps[0]["issues"], [])
        self.assertEqual([p["cue"] for p in out if p.get("cue")], [])

    def test_a_pause_mid_ascent_does_not_settle_early(self):
        # Holding above the settle band must not close the rep before the
        # person has actually stood up.
        coach = FormCoach(load_spec("squat"))
        seq = [1.0] * 14 + [0.72] * 5 + [1.0] * 4 + [0.0] * 12
        _, reps, _ = drive(coach, soft_knees(0), seq=seq)
        self.assertEqual(len(reps), 1)

    def test_a_stalled_rep_is_scored_instead_of_dropped(self):
        coach = FormCoach(load_spec("squat"))
        _, reps, _ = drive(coach, soft_knees(0), seq=[0.0] * 4 + [1.0] * 120)
        self.assertEqual(len(reps), 1, "停在底部超过 max_rep_seconds 应强制结算")
        self.assertIsNotNone(reps[0]["score"])


class WindowHygieneTests(unittest.TestCase):
    def test_turning_back_to_the_camera_does_not_refire_an_old_issue(self):
        coach = FormCoach(load_spec("squat_front"))
        t = 0.0
        for _ in range(6):
            coach.update(front_pose(knee_x=0.03, hip_drop=0.2), VIS, 0.9, t)
            t += DT
        self.assertIn("valgus", coach.active)
        for _ in range(10):
            coach.update(front_pose(knee_x=0.1), VIS, 0.2, t)
            t += DT
        payload = coach.update(front_pose(knee_x=0.1), VIS, 0.9, t)
        self.assertNotIn("valgus", [i["code"] for i in payload["issues"]],
                         "膝盖正常时转回正面不该立刻报内扣")

    def test_a_real_fault_is_still_caught_after_the_turn(self):
        coach = FormCoach(load_spec("squat_front"))
        t = 0.0
        for _ in range(6):
            coach.update(front_pose(knee_x=0.03, hip_drop=0.2), VIS, 0.9, t)
            t += DT
        for _ in range(10):
            coach.update(front_pose(knee_x=0.1), VIS, 0.2, t)
            t += DT
        seen = []
        for _ in range(6):
            payload = coach.update(front_pose(knee_x=0.03, hip_drop=0.2), VIS, 0.9, t)
            seen += [i["code"] for i in payload["issues"]]
            t += DT
        self.assertIn("valgus", seen)


class RepIdentityTests(unittest.TestCase):
    def _run(self, motion, shape, t0=0.0, frontal=0.1):
        t = t0
        for p in frames():
            out = shape(p)
            world = out[0] if isinstance(out, tuple) else out
            motion.judge_form(world, VIS, frontal, t)
            t += DT
        return t

    def test_scored_reps_are_numbered_on_their_own(self):
        motion = Motion("squat")
        t = 0.0
        for _ in range(3):
            t = self._run(motion, soft_knees(0), t)
        self.assertEqual([r["index"] for r in motion.form_reps], [1, 2, 3])

    def test_every_rep_carries_the_spec_that_judged_it(self):
        motion = Motion("squat")
        self._run(motion, soft_knees(0))
        self.assertEqual(motion.form_reps[0]["spec"], "squat")
        self.assertEqual(motion.form_summary()["specs"], ["squat"])

    def test_a_view_change_is_visible_in_the_summary(self):
        motion = Motion("squat")
        t = self._run(motion, soft_knees(0))
        t = self._run(motion, front_squat, t, frontal=0.9)
        summary = motion.form_summary()
        self.assertEqual(summary["specs"], ["squat", "squat_front"])
        self.assertEqual([r["spec"] for r in motion.form_reps], ["squat", "squat_front"])
        self.assertEqual([r["index"] for r in motion.form_reps], [1, 2])
        self.assertEqual([r["counter_index"] for r in motion.form_reps], [0, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
