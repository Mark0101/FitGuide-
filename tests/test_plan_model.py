"""plan_model 的单元测试：重点验证数学性质，而不只是"能跑"。

覆盖三类：
1. 正确性——BMI 公式、分级边界、临床区间约束
2. 单调性——年龄升、BMI 升，能力系数不得上升（这是模型可信的前提）
3. 安全——极端画像必须给出警告，输入必须校验
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))
from plan_model import (  # noqa: E402
    AGE_RELAX, BMI_NORMAL_HI, WEIGHTS, age_factor, bmi_class, bmi_factor,
    bmi_value, build_plan, capacity,
)


class TestBMI(unittest.TestCase):
    def test_formula(self):
        self.assertAlmostEqual(bmi_value(175, 68), 68 / 1.75 ** 2, places=6)
        self.assertAlmostEqual(bmi_value(160, 50), 50 / 1.6 ** 2, places=6)

    def test_zero_height_rejected(self):
        with self.assertRaises(ValueError):
            bmi_value(0, 60)

    def test_class_china_standard(self):
        # 中国标准：<18.5 / 18.5~23.9 / 24~27.9 / >=28
        self.assertEqual(bmi_class(17.0, 30), "偏瘦")
        self.assertEqual(bmi_class(18.5, 30), "正常")
        self.assertEqual(bmi_class(23.9, 30), "正常")
        self.assertEqual(bmi_class(24.0, 30), "超重")
        self.assertEqual(bmi_class(27.9, 30), "超重")
        self.assertEqual(bmi_class(28.0, 30), "肥胖")

    def test_class_relaxed_for_seniors(self):
        # 60 岁以上"正常"上界放宽到 26.9；肥胖界仍是 28
        self.assertEqual(bmi_class(25.5, 30), "超重")
        self.assertEqual(bmi_class(25.5, 65), "正常")
        self.assertEqual(bmi_class(26.8, 65), "正常")
        self.assertEqual(bmi_class(26.9, 65), "超重")
        self.assertEqual(bmi_class(27.9, 65), "超重")
        self.assertEqual(bmi_class(28.0, 65), "肥胖")
        self.assertEqual(bmi_class(30.5, 65), "肥胖")


class TestFactors(unittest.TestCase):
    def test_age_rises_to_peak_then_falls(self):
        # 14~25 岁上升（发育），25 岁后单调不增（衰退）
        prev = age_factor(14)
        for a in range(15, 26):
            cur = age_factor(a)
            self.assertGreaterEqual(cur, prev - 1e-12, f"年龄 {a} 发育段反常")
            prev = cur
        self.assertAlmostEqual(prev, 1.0, places=6)
        for a in range(26, 100):
            cur = age_factor(a)
            self.assertLessEqual(cur, prev + 1e-12, f"年龄 {a} 处因子反弹")
            prev = cur

    def test_age_continuous_at_18(self):
        # 成年礼不能凭空多出训练量
        self.assertLess(abs(age_factor(18) - age_factor(17.999)), 0.01)

    def test_age_anchors(self):
        self.assertAlmostEqual(age_factor(25), 1.0)
        self.assertAlmostEqual(age_factor(60), 0.80)
        self.assertAlmostEqual(age_factor(80), 0.55)
        self.assertLessEqual(age_factor(95), 0.50)

    def test_bmi_factor_normal_band(self):
        self.assertAlmostEqual(bmi_factor(22.0, 30), 1.0)
        self.assertAlmostEqual(bmi_factor(18.5, 30), 1.0)
        self.assertAlmostEqual(bmi_factor(24.0, 30), 1.0)

    def test_bmi_factor_decreasing_above_band(self):
        prev = bmi_factor(24.01, 30)
        for i in range(25, 60):
            cur = bmi_factor(float(i), 30)
            self.assertLess(cur, prev, f"BMI {i} 处因子未下降")
            prev = cur

    def test_bmi_factor_floor(self):
        self.assertGreaterEqual(bmi_factor(80, 30), 0.58)

    def test_weights_sum_to_one(self):
        self.assertAlmostEqual(sum(WEIGHTS.values()), 1.0)


class TestCapacity(unittest.TestCase):
    def test_monotonic_in_age_after_peak(self):
        prev = capacity(25, 22.0)[0]
        for a in range(26, 95):
            cur = capacity(a, 22.0)[0]
            self.assertLessEqual(cur, prev + 1e-12, f"年龄 {a} 处容量反弹")
            prev = cur

    def test_monotonic_in_bmi(self):
        prev = capacity(30, 18.5)[0]
        for i in range(19, 50):
            cur = capacity(30, float(i))[0]
            self.assertLessEqual(cur, prev + 1e-12, f"BMI {i} 处容量反弹")
            prev = cur

    def test_within_range(self):
        for a in (16, 25, 45, 60, 70, 85):
            for b in (15, 18.5, 22, 28, 35, 45):
                c = capacity(a, b)[0]
                self.assertGreaterEqual(c, 0.35)
                self.assertLessEqual(c, 1.00)


class TestPlan(unittest.TestCase):
    def check_bounds(self, r):
        p = r["plan"]
        self.assertIn(p["exercises_per_session"], range(2, 6))
        self.assertIn(p["sets_per_exercise"], range(1, 4))
        self.assertIn(p["sessions_per_week"], (2, 3))
        self.assertGreaterEqual(p["reps"][0], 6)
        self.assertLessEqual(p["reps"][1], 20)
        self.assertGreaterEqual(p["intensity_pct_1rm"][0], 40)
        self.assertLessEqual(p["intensity_pct_1rm"][1], 85)
        self.assertGreaterEqual(p["weekly_sets"], 4)
        self.assertLessEqual(p["weekly_sets"], 60)
        # 动作清单数量必须和处方一致
        self.assertEqual(len(r["exercises"]), p["exercises_per_session"])

    def test_all_profiles_within_clinical_bounds(self):
        for h, w in ((160, 50), (170, 65), (175, 90), (180, 130)):
            for a in (18, 20, 30, 45, 60, 70, 80):
                self.check_bounds(build_plan(h, w, a))

    def test_youth_has_no_adult_plan_or_weight_target(self):
        for age in (10,13,16,17):
            r=build_plan(None,None,age)
            self.assertEqual(r['profile'],{'age':age})
            self.assertIsNone(r['plan'])
            self.assertIsNone(r['target'])

    def test_young_normal_hits_upper_end(self):
        r = build_plan(175, 68, 24)
        self.assertEqual(r["plan"]["sets_per_exercise"], 3)
        self.assertEqual(r["plan"]["exercises_per_session"], 5)
        self.assertEqual(r["plan"]["sessions_per_week"], 3)

    def test_senior_obese_is_lighter_then_young_normal(self):
        young = build_plan(175, 68, 24)["plan"]["weekly_sets"]
        senior = build_plan(165, 78, 68)["plan"]["weekly_sets"]
        self.assertLess(senior, young)

    def test_senior_gets_low_impact_exercises(self):
        r = build_plan(165, 78, 68)
        names = [e["name"] for e in r["exercises"]]
        self.assertTrue(any(n in names for n in ("靠墙静蹲", "臀桥", "坐姿推胸")),
                        f"老年未给低冲击动作：{names}")

    def test_obese_gets_joint_warning(self):
        r = build_plan(175, 92, 24)
        joined = " ".join(r["notes"])
        self.assertIn("低冲击", joined)

    def test_senior_gets_balance_note(self):
        r = build_plan(165, 68, 70)
        self.assertIn("平衡", " ".join(r["notes"]))

    def test_severe_thin_warns(self):
        r = build_plan(170, 45, 19)   # BMI 15.6
        self.assertTrue(r["warnings"])

    def test_extreme_obese_warns(self):
        r = build_plan(180, 130, 45)
        self.assertTrue(r["warnings"])

    def test_invalid_inputs(self):
        for args in ((50, 60, 30), (300, 60, 30), (170, 10, 30),
                     (170, 400, 30), (170, 60, 5), (170, 60, 120)):
            with self.assertRaises(ValueError):
                build_plan(*args)

    def test_deterministic(self):
        a = build_plan(172, 74, 38)
        b = build_plan(172, 74, 38)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
