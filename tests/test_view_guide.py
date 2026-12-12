"""机位预检：角度要么算对，要么明确说不知道，绝不能给个似是而非的提示。"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import view_guide as vg  # noqa: E402


def pose(facing_deg, tilt=0., width=.42, hip_width=.28, visibility=.95, sign=1.):
    """Synthetic world landmarks: only the shoulder/hip axes matter here."""
    world = [[0., 0., 0.] for _ in range(33)]
    vis = [0.] * 33
    radians = math.radians(facing_deg)
    for right, left, half in ((12, 11, width / 2), (24, 23, hip_width / 2)):
        x, z = sign * half * math.cos(radians), half * math.sin(radians)
        world[right] = [x, -tilt / 2, z]
        world[left] = [-x, tilt / 2, -z]
        vis[right] = vis[left] = visibility
    return world, vis


class FacingTest(unittest.TestCase):
    def test_cardinal_angles(self):
        for degrees in (0, 15, 30, 45, 60, 75, 90):
            with self.subTest(degrees=degrees):
                world, vis = pose(degrees)
                self.assertAlmostEqual(vg.facing(world, vis), degrees, delta=.5)
                self.assertAlmostEqual(vg.axis_ratio(world, vis), vg.ratio_of(degrees), delta=.01)

    def test_ratio_and_degrees_round_trip(self):
        for degrees in range(0, 91, 5):
            with self.subTest(degrees=degrees):
                self.assertAlmostEqual(vg.facing_of(vg.ratio_of(degrees)), degrees, delta=.01)

    def test_turning_the_other_way_reports_the_same_angle(self):
        self.assertAlmostEqual(vg.facing(*pose(52, sign=1.)), vg.facing(*pose(52, sign=-1.)), delta=.2)

    def test_leaning_does_not_fake_a_rotation(self):
        self.assertAlmostEqual(vg.facing(*pose(35, tilt=.55)), 35, delta=1.)

    def test_vertical_axis_is_refused_not_guessed(self):
        # 肩宽只剩 2cm 而一肩比另一肩高 40cm：轴几乎竖直，无法判断朝向。
        world, vis = pose(0., width=.02, hip_width=.02, visibility=.9)
        for index in (12, 24):
            world[index] = [world[index][0], world[index][1] + .4, world[index][2]]
        self.assertIsNone(vg.facing(world, vis))

    def test_hidden_joints_are_refused(self):
        self.assertIsNone(vg.facing(*pose(40, visibility=.3)))

    def test_one_visible_axis_is_enough(self):
        world, vis = pose(40)
        vis[23] = vis[24] = 0.
        self.assertAlmostEqual(vg.facing(world, vis), 40, delta=.5)

    def test_display_never_promises_fake_precision_near_side_view(self):
        self.assertEqual(vg._display(88.7), 88)
        self.assertEqual(vg._display(89.9), 88)
        self.assertEqual(vg._display(62.4), 60)


class CapabilityTest(unittest.TestCase):
    def test_squat_needs_side_view_for_knee_travel_only(self):
        caps = vg.capabilities(75, "squat")
        self.assertTrue(caps["knee_travel"])
        self.assertTrue(caps["depth_ratio"])
        self.assertTrue(caps["torso"])
        self.assertNotIn("knee_in", caps)

    def test_front_view_flips_which_metrics_are_alive(self):
        caps = vg.capabilities(12, "squat")
        self.assertFalse(caps["knee_travel"])
        self.assertTrue(caps["depth_ratio"], "髋低于膝在正面也成立，不该一并关掉")
        self.assertTrue(caps["arms"])

    def test_research_metrics_never_appear_in_capabilities(self):
        for degrees in (5, 45, 80):
            with self.subTest(degrees=degrees):
                self.assertNotIn("knee_in", vg.capabilities(degrees, "squat"))

    def test_lateral_raise_wants_the_opposite_of_squat(self):
        self.assertEqual(vg.profile("squat")["target_facing"], [62, 85])
        self.assertEqual(vg.profile("dumbbell_lateral_raise")["target_facing"], [0, 28])

    def test_every_exercise_has_a_profile(self):
        from backend.pose_engine import EXERCISES
        for exercise in EXERCISES:
            with self.subTest(exercise=exercise):
                self.assertTrue(vg.profile(exercise).get("target_facing"))

    def test_unknown_exercise_degrades_instead_of_crashing(self):
        self.assertEqual(vg.capabilities(50, "not_an_exercise"), {})
        self.assertEqual(vg.muted(50, "not_an_exercise"), [])
        self.assertTrue(vg.prompt(20, "not_an_exercise"))


class GuideTest(unittest.TestCase):
    def feed(self, guide, degrees, start, count=14, step=.1):
        state = None
        for i in range(count):
            state = guide.observe(vg.ratio_of(degrees), start + i * step)
        return state

    def sweep(self, guide, start, count, step=.1, low=55., high=75.):
        """一个还在转身的人：每帧往侧身方向偏一点。"""
        state = None
        for i in range(count):
            state = guide.observe(vg.ratio_of(low + (high - low) * i / count), start + i * step)
        return state

    def test_off_angle_prompts_a_turn_and_mutes_the_blind_checks(self):
        state = self.feed(vg.CameraGuide("squat"), 20, 0.)
        self.assertEqual(state["phase"], "align")
        self.assertFalse(state["ready"])
        self.assertIn("再转", state["hint"])
        self.assertIn("knee_travel", state["muted"])
        self.assertTrue(state["metrics"]["range"])

    def test_reaching_the_target_locks_the_view(self):
        guide = vg.CameraGuide("squat")
        self.feed(guide, 20, 0.)
        state = self.feed(guide, 75, 2.)
        self.assertEqual(state["phase"], "ready")
        self.assertTrue(state["ready"])
        self.assertIn("机位就绪", state["hint"])
        # 侧身时手臂同步看不见，其余照常；研究项不在候选里。
        self.assertEqual(state["muted"], ["arms"])

    def test_a_single_frame_never_locks_the_view(self):
        self.assertNotEqual(vg.CameraGuide("squat").observe(vg.ratio_of(75), 0.)["phase"], "ready")

    def test_a_body_still_turning_does_not_lock_halfway(self):
        guide = vg.CameraGuide("squat")
        state = None
        for i in range(10):                       # 每帧再转 1°，还在路上
            state = guide.observe(vg.ratio_of(50 + i), i * .1)
        self.assertNotIn(state["phase"], ("ready", "accept"))
        self.assertIn("再转", state["hint"])

    def test_reaching_the_target_never_promises_ready_before_settling(self):
        guide = vg.CameraGuide("squat")
        self.feed(guide, 20, 0.)
        for i in range(14):
            state = guide.observe(vg.ratio_of(75), 2. + i * .1)
            if state["phase"] == "align":
                self.assertNotIn("就绪", state["hint"], "还没锁定就不能说就绪")

    def test_walking_away_beyond_tolerance_reopens_the_prompt(self):
        guide = vg.CameraGuide("squat")
        self.feed(guide, 75, 0.)
        self.assertEqual(guide.phase, "ready")
        state = self.feed(guide, 20, 2., count=120)
        self.assertEqual(state["phase"], "align")
        self.assertEqual(state["recalibrations"], 1)
        self.assertIn("再转", state["hint"])

    def test_a_short_step_sideways_is_not_a_recalibration(self):
        guide = vg.CameraGuide("squat")
        self.feed(guide, 75, 0.)
        state = self.feed(guide, 20, 2., count=20)
        self.assertEqual(state["phase"], "ready", "3 秒的走动不该反复打断训练")
        self.assertEqual(state["recalibrations"], 0)
        state = self.feed(guide, 68, 5.)
        self.assertEqual(state["phase"], "ready")
        self.assertEqual(state["recalibrations"], 0)

    def test_timeout_releases_the_session_with_fewer_metrics(self):
        state = self.feed(vg.CameraGuide("squat", max_align=2.), 10, 0., count=40)
        self.assertEqual(state["phase"], "accept")
        self.assertTrue(state["ready"], "机位提示绝不能把训练卡死")
        self.assertTrue(state["degraded"])
        self.assertIn("knee_travel", state["muted"])

    def test_losing_the_body_keeps_a_confirmed_lock(self):
        guide = vg.CameraGuide("squat")
        self.feed(guide, 75, 0.)
        self.assertEqual(guide.observe(None, 2.)["phase"], "ready", "短暂遮挡不该重置机位")
        state = guide.observe(None, 6.)
        self.assertEqual(state["phase"], "ready", "已确认的机位不该因为遮挡作废")
        self.assertIn("回到画面", state["hint"])

    def test_losing_the_body_before_a_lock_sends_the_user_back(self):
        guide = vg.CameraGuide("squat")
        self.feed(guide, 20, 0.)
        self.assertEqual(guide.phase, "align")
        self.assertEqual(guide.observe(None, 6.)["phase"], "search")

    def test_response_fields_are_additive_and_merge_existing_limiter(self):
        state = self.feed(vg.CameraGuide("squat"), 75, 0.)
        fields = vg.response_fields(state, drifting=True)
        self.assertEqual(fields["hint"], state["hint"])
        self.assertIn("torso", fields["tracking_limited"])
        self.assertEqual(fields["view_guide"], state)

    def test_prompt_is_short_and_never_guesses_a_direction(self):
        for degrees in range(0, 91, 3):
            text = vg.prompt(float(degrees), "squat")
            self.assertNotIn("向左", text)
            self.assertNotIn("向右", text)
            self.assertLess(len(text), 40)


if __name__ == "__main__":
    unittest.main()
