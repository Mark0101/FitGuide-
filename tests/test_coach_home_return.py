"""真机场景回归：回到起始角、不越过它时也必须计数。

仓库原有用例的 home 取的是 `start - sign*12`（越过起始角 12°），
所以 `home = progress <= 0` 一直成立。真人站立时只会回到起始角附近，
而 EMA 是指数收敛，`progress` 永远到不了 0（实测稳定在 1e-8 量级），
于是 `home` 恒为 False：一次动作都结束不了，计数长期显示 0。
"""
import unittest

from backend.pose_engine import EXERCISES
from backend.realtime_coach import RealtimeCoach

DT = 1 / 30


def drive(exercise, bottom, seconds, reps=3, noise=0.0, dt=DT, seed=7):
    import random
    rng = random.Random(seed)
    cfg = EXERCISES[exercise]
    coach = RealtimeCoach(exercise, cfg)
    cues, t = [], 0.0

    def feed(v):
        nonlocal t
        t += dt
        reply = coach.update(v + (rng.gauss(0, noise) if noise else 0.0), t,
                             confidence=.95, delta=6., torso=6., frontal=.9)
        if reply.get("cue"):
            cues.append(reply["cue"]["text"])

    for _ in range(max(2, int(.8 / dt))):
        feed(cfg["start"])
    for _ in range(reps):
        n = max(2, int(seconds / dt))
        for i in range(1, n + 1):
            feed(cfg["start"] + (bottom - cfg["start"]) * i / n)
        for i in range(1, n + 1):
            feed(bottom + (cfg["start"] - bottom) * i / n)
        for _ in range(max(2, int(.5 / dt))):
            feed(cfg["start"])
    return coach, cues


class HomeReturnTests(unittest.TestCase):
    def test_exact_return_to_start_counts_every_rep(self):
        coach, _ = drive("squat", 108, 1.2, reps=5)
        result = coach.summary()
        self.assertEqual(len(coach.attempts), 5)
        self.assertEqual(result["complete_attempts"], 5)
        self.assertEqual(result["review_attempts"], 0)

    def test_all_five_exercises_count_without_overshoot(self):
        bottoms = {"squat": 108, "deadlift": 160, "bench_press": 100,
                   "dumbbell_lateral_raise": 70, "pull_up": 96}
        for exercise, bottom in bottoms.items():
            with self.subTest(exercise=exercise):
                coach, _ = drive(exercise, bottom, 1.2)
                self.assertEqual(len(coach.attempts), 3)
                self.assertEqual(coach.summary()["complete_attempts"], 3)

    def test_comfortable_frame_rate_does_not_drop_reps(self):
        for fps in (30, 15, 10, 8):
            with self.subTest(fps=fps):
                coach, _ = drive("squat", 108, 1.2, reps=3, dt=1 / fps)
                self.assertEqual(len(coach.attempts), 3, f"{fps}fps 丢次数")

    def test_shallow_rep_is_counted_and_told_to_go_lower(self):
        coach, cues = drive("squat", 135, 1.2, reps=3)
        result = coach.summary()
        self.assertEqual(len(coach.attempts), 3)
        self.assertEqual(result["review_attempts"], 3)
        self.assertEqual([f["code"] for f in result["findings"]], ["range"])
        self.assertIn("再往下蹲一点", cues)

    def test_shallow_rep_does_not_also_claim_tempo_is_fast(self):
        # 幅度都不够时行程太短，速度不可信，不能叠一条"放得太快了"。
        coach, _ = drive("squat", 147, 1.2, reps=3)
        codes = [f["code"] for f in coach.summary()["findings"]]
        self.assertEqual(codes, ["range"])

    def test_fast_descent_is_reported_as_tempo_not_as_range(self):
        coach, cues = drive("squat", 108, 0.35, reps=3)
        codes = [f["code"] for f in coach.summary()["findings"]]
        self.assertEqual(codes, ["tempo"], "幅度够了却报幅度不足")
        self.assertIn("慢一点放下来", cues)

    def test_standing_still_never_counts(self):
        cfg = EXERCISES["squat"]
        coach = RealtimeCoach("squat", cfg)
        t = 0.
        for _ in range(120):
            t += DT
            coach.update(cfg["start"], t, confidence=.95, torso=6., frontal=.9)
        self.assertFalse(coach.attempts)

    def test_noise_does_not_lose_or_invent_reps(self):
        for noise in (1., 2., 3.):
            with self.subTest(noise=noise):
                coach, _ = drive("squat", 108, 1.2, reps=3, noise=noise, seed=int(noise))
                self.assertEqual(len(coach.attempts), 3)
                self.assertEqual(coach.summary()["review_attempts"], 0)

    def test_home_tolerance_stays_inside_shallow_rep_amplitude(self):
        for exercise, cfg in EXERCISES.items():
            with self.subTest(exercise=exercise):
                coach = RealtimeCoach(exercise, cfg)
                self.assertLess(coach.tol, coach.span * .1,
                                "回到起始位的容差吃掉了浅动作的幅度")


if __name__ == "__main__":
    unittest.main()
