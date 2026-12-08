"""Synthetic-landmark tests for the real-time form coach (no mediapipe needed)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from form_engine import FormCoach, load_spec  # noqa: E402

THIGH = SHIN = 0.42
TORSO = 0.46
VIS = [1.0] * 33


def _blank():
    return [[0.0, 0.0, 0.0] for _ in range(33)]


def side_pose(alpha, beta, tilt, heel=0.0):
    """Sagittal squat pose. alpha = thigh lean, beta = shin lean, tilt = torso lean."""
    a, b, t = math.radians(alpha), math.radians(beta), math.radians(tilt)
    knee = (SHIN * math.sin(b), SHIN * math.cos(b))
    hip = (knee[0] + THIGH * math.sin(a), knee[1] + THIGH * math.cos(a))
    shoulder = (hip[0] + TORSO * math.sin(t), hip[1] + TORSO * math.cos(t))
    world = _blank()
    for side, z, off in (("left", 0.09, 0), ("right", -0.09, 1)):
        pts = {
            11: shoulder, 23: hip, 25: knee, 27: (0.0, 0.0),
            29: (-0.07, heel), 31: (0.18, 0.0),
        }
        for idx, p in pts.items():
            world[idx + off] = [p[0], -p[1], z]
    return world


def front_pose(knee_x=0.1, hip_drop=0.0):
    """Frontal squat pose. knee_x smaller than ankle_x == knee valgus."""
    world = _blank()
    for side, sign in (("left", 1.0), ("right", -1.0)):
        off = 0 if side == "left" else 1
        hip_y = -0.86 + hip_drop
        world[11 + off] = [sign * 0.19, hip_y - 0.46, 0.0]
        world[23 + off] = [sign * 0.09, hip_y, 0.0]
        world[25 + off] = [sign * knee_x, -0.48 + hip_drop, 0.0]
        world[27 + off] = [sign * 0.11, -0.05, 0.0]
        world[29 + off] = [sign * 0.08, 0.0, 0.0]
        world[31 + off] = [sign * 0.14, 0.0, 0.0]
    return world


def run_rep(coach, shape, t0=0.0, down=1.4, hold=0.2, up=1.2, rest=0.4, dt=0.1):
    """Drive one full repetition; returns (elapsed, payloads)."""
    frames = []
    for i in range(int(down / dt)):
        frames.append(i / max(1, int(down / dt) - 1))
    frames += [1.0] * int(hold / dt)
    for i in range(int(up / dt)):
        frames.append(1.0 - i / max(1, int(up / dt) - 1))
    frames += [0.0] * int(rest / dt)

    t = t0
    out = []
    for p in frames:
        world, frontal = shape(p)
        out.append(coach.update(world, VIS, frontal, t))
        t += dt
    return t, out


def standard(p):
    return side_pose(95 * p, 20 * p, 5 + 33 * p), 0.1


def shallow(p):
    return side_pose(35 * p, 12 * p, 8 + 12 * p), 0.1


def heel_up(p):
    return side_pose(95 * p, 20 * p, 5 + 33 * p, heel=0.08 * min(1.0, p * 2)), 0.1


def leaned(p):
    return side_pose(95 * p, 20 * p, 10 + 70 * p), 0.1


def codes(payloads):
    found = []
    for item in payloads:
        found += [i["code"] for i in item["issues"]]
    return found


class StandardRepTest(unittest.TestCase):
    def setUp(self):
        self.coach = FormCoach(load_spec("squat"))

    def test_clean_squat_scores_high_and_stays_quiet(self):
        _, out = run_rep(self.coach, standard)
        reps = [p["rep"] for p in out if "rep" in p]
        self.assertEqual(len(reps), 1, "一次完整动作应结算一次")
        self.assertGreaterEqual(reps[0]["score"], 85)
        self.assertEqual(reps[0]["level"], "good")
        self.assertEqual(reps[0]["issues"], [])
        self.assertEqual([p["cue"] for p in out if p.get("cue")], [], "标准动作不该出声")

    def test_phase_and_metrics_are_reported(self):
        _, out = run_rep(self.coach, standard)
        deep = max(out, key=lambda p: p["phase"] or 0)
        self.assertGreater(deep["phase"], 0.7)
        self.assertIn("knee_angle", deep["metrics"])
        self.assertIn("depth_ratio", deep["metrics"])
        self.assertEqual(deep["view"], "侧向")

    def test_three_reps_finalize_independently(self):
        t = 0.0
        reps = []
        for _ in range(3):
            t, out = run_rep(self.coach, standard, t0=t)
            reps += [p["rep"] for p in out if "rep" in p]
        self.assertEqual(len(reps), 3)
        self.assertTrue(all(r["score"] >= 85 for r in reps))


class FaultDetectionTest(unittest.TestCase):
    def test_half_squat_is_caught_without_hitting_bottom_phase(self):
        coach = FormCoach(load_spec("squat"))
        _, out = run_rep(coach, shallow)
        reps = [p["rep"] for p in out if "rep" in p]
        self.assertTrue(reps, "半蹲也必须结算，不能因为没到相位阈值就漏判")
        self.assertLess(reps[0]["score"], 70)
        self.assertIn("depth", reps[0]["issues"])
        cue = [p["cue"] for p in out if p.get("cue")]
        self.assertTrue(cue and "蹲低" in cue[0]["text"])

    def test_heel_lift_needs_sustained_frames(self):
        coach = FormCoach(load_spec("squat"))
        _, out = run_rep(coach, heel_up)
        self.assertIn("heel", codes(out))
        self.assertTrue(any("heel" in p["active"] for p in out))
        self.assertNotIn("heel", out[-1]["active"], "上一轮提示不能残留到站立休息")

    def test_excessive_forward_lean(self):
        coach = FormCoach(load_spec("squat"))
        _, out = run_rep(coach, leaned)
        self.assertIn("torso", codes(out))

    def test_knee_valgus_front_view(self):
        coach = FormCoach(load_spec("squat_front"))
        t = 0.0
        payloads = []
        for _ in range(12):
            payloads.append(coach.update(front_pose(knee_x=0.07), VIS, 0.95, t))
            t += 0.1
        self.assertIn("valgus", codes(payloads))
        self.assertEqual(max(i["priority"] for i in payloads[-1]["issues"]), 1)

    def test_valgus_ignored_when_camera_is_side_on(self):
        coach = FormCoach(load_spec("squat_front"))
        t = 0.0
        payloads = []
        for _ in range(12):
            payloads.append(coach.update(front_pose(knee_x=0.07), VIS, 0.2, t))
            t += 0.1
        self.assertNotIn("valgus", codes(payloads), "侧面机位没有资格判断膝内扣")


class FeedbackPolicyTest(unittest.TestCase):
    def test_one_voice_cue_per_rep(self):
        coach = FormCoach(load_spec("squat"))
        t = 0.0
        per_rep = []
        for _ in range(3):
            t, out = run_rep(coach, shallow, t0=t)
            per_rep.append([p["cue"]["code"] for p in out if p.get("cue")])
        self.assertTrue(all(len(c) <= 1 for c in per_rep), per_rep)

    def test_pose_hint_when_facing_camera_on_side_spec(self):
        coach = FormCoach(load_spec("squat"))
        payload = coach.update(side_pose(120, 25, 40), VIS, 0.9, 0.0)
        self.assertIn("侧身", payload["pose_hint"])

    def test_missing_person_is_graceful(self):
        coach = FormCoach(load_spec("squat"))
        payload = coach.update(None, VIS, None, 0.0)
        self.assertIsNone(payload["score"])
        self.assertIsNone(payload["cue"] if "cue" in payload else None)
        self.assertIn("画面", payload["pose_hint"])

    def test_occluded_knee_blocks_scoring(self):
        coach = FormCoach(load_spec("squat"))
        vis = list(VIS)
        vis[25] = vis[26] = 0.1
        payload = coach.update(side_pose(120, 25, 40), vis, 0.1, 0.0)
        self.assertIsNone(payload["score"])
        self.assertIn("遮挡", payload["pose_hint"])

    def test_wrong_or_unknown_view_never_scores(self):
        for frontal in (None, .95):
            coach = FormCoach(load_spec("squat"))
            payload = coach.update(side_pose(95, 20, 38), VIS, frontal, 0.)
            self.assertIsNone(payload["score"])
            self.assertEqual(payload["issues"], [])
            self.assertTrue(payload["pose_hint"])

    def test_front_view_requires_both_legs_and_never_checks_depth(self):
        coach = FormCoach(load_spec("squat_front"))
        self.assertEqual(set(coach.checks), {"valgus", "symmetry"})
        vis = list(VIS)
        vis[26] = .1
        payload = coach.update(front_pose(.07), vis, .95, 0.)
        self.assertIsNone(payload["score"])
        self.assertTrue(payload["pose_hint"])

    def test_nonfinite_landmarks_never_become_a_good_score(self):
        world = side_pose(95, 20, 38)
        world[25][0] = float('nan')
        payload = FormCoach(load_spec('squat')).update(world, VIS, .1, 0.)
        self.assertIsNone(payload['score'])

    def test_unseen_continuous_check_is_not_assumed_correct(self):
        coach = FormCoach(load_spec('squat'))
        coach.rep_checks = {'depth': .8}
        coach.rep_frames = 30
        coach.rep_started = 0.
        coach._finalize(3.)
        self.assertEqual(coach.last_rep['score'], 80)
        self.assertIn('heel', coach.last_rep['unchecked'])

    def test_multiple_faults_still_produce_one_cue_per_rep(self):
        coach = FormCoach(load_spec('squat'))
        def combined(p):
            return side_pose(45*p, 15*p, 10+70*p, heel=.08*p), .1
        _, out = run_rep(coach, combined, down=3., hold=1.2, up=3.)
        self.assertLessEqual(sum(bool(p.get('cue')) for p in out), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
