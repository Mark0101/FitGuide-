"""Real-person regression: standing back at the start angle without overshooting.

Every pre-existing coach test drives the "home" pose to ``start - sign*12``,
i.e. 12 degrees *past* the start angle. That makes the raw progress negative and
satisfies the old ``home = progress <= 0`` test for free. A real person only
returns to the start angle, and the smoothed angle approaches it asymptotically
without ever crossing it, so no cycle was ever closed on a real device.

These cases pin the behaviour down: reps are counted, standard depth is not
reported as shallow, and noise or standing still still produces nothing.
"""
import random
import unittest

from backend.pose_engine import EXERCISES
from backend.realtime_coach import RealtimeCoach

DT = 1 / 30


def drive(exercise, bottom, lowering=1.2, reps=3, noise=0.0, seed=7, lead=0.8, rest=0.5):
    """Feed ``reps`` cycles that start and end exactly at the start angle."""
    cfg = EXERCISES[exercise]
    random.seed(seed)
    coach = RealtimeCoach(exercise, cfg)
    state = {"t": 0.0}
    cues = []

    def feed(value):
        state["t"] += DT
        reply = coach.update(value + random.gauss(0, noise), state["t"],
                             confidence=0.95, delta=6.0, torso=6.0, frontal=0.9)
        if reply.get("cue"):
            cues.append(reply["cue"]["code"])

    for _ in range(max(2, int(lead / DT))):
        feed(cfg["start"])
    for _ in range(reps):
        steps = max(2, int(lowering / DT))
        for i in range(1, steps + 1):
            feed(cfg["start"] + (bottom - cfg["start"]) * (i / steps))
        for i in range(1, steps + 1):
            feed(bottom + (cfg["start"] - bottom) * (i / steps))
        for _ in range(max(2, int(rest / DT))):
            feed(cfg["start"])
    return coach, cues


class HomeReturnTests(unittest.TestCase):
    def test_standard_reps_are_counted_without_overshooting_home(self):
        for exercise, cfg in EXERCISES.items():
            with self.subTest(exercise=exercise):
                coach, cues = drive(exercise, cfg["turn"], reps=3)
                summary = coach.summary()
                self.assertEqual(summary["complete_attempts"], 3)
                self.assertEqual(summary["review_attempts"], 0)
                self.assertEqual(cues, [])
                self.assertEqual([a["status"] for a in summary["attempts"]], ["not_triggered"] * 3)

    def test_reference_depth_is_not_reported_as_shallow(self):
        # The smoothed angle lags in proportion to speed, so judging depth on it
        # used to flag a textbook rep as "not deep enough".
        coach, cues = drive("squat", 110, lowering=0.7, reps=2)
        self.assertEqual(coach.summary()["review_attempts"], 0)
        self.assertEqual(cues, [])

    def test_shallow_rep_is_counted_and_speaks_once_per_code(self):
        coach, cues = drive("squat", 135, reps=3)
        summary = coach.summary()
        self.assertEqual(summary["complete_attempts"], 3)
        self.assertEqual(summary["review_attempts"], 3)
        self.assertEqual(summary["findings"][0]["code"], "range")
        self.assertTrue(cues)
        self.assertEqual(set(cues), {"range"})

    def test_fast_lowering_reports_speed_only(self):
        coach, cues = drive("squat", 108, lowering=0.35, reps=3)
        codes = {f["code"] for f in coach.summary()["findings"]}
        self.assertEqual(codes, {"tempo"})
        self.assertEqual(set(cues), {"tempo"})

    def test_keypoint_noise_neither_drops_nor_invents_reps(self):
        for noise, seed in ((1.0, 1), (2.0, 2), (3.0, 3)):
            with self.subTest(noise=noise):
                coach, _ = drive("squat", 108, reps=3, noise=noise, seed=seed)
                self.assertEqual(coach.summary()["complete_attempts"], 3)
                self.assertEqual(coach.summary()["review_attempts"], 0)

    def test_standing_still_counts_nothing(self):
        for noise in (0.0, 1.2, 3.0):
            with self.subTest(noise=noise):
                coach, cues = drive("squat", 153, lowering=1.5, reps=1, noise=noise)
                self.assertEqual(coach.summary()["attempts"], [])
                self.assertEqual(cues, [])

    def test_low_frame_rates_still_close_a_cycle(self):
        for dt in (1 / 15, 1 / 10, 1 / 8):
            with self.subTest(fps=round(1 / dt)):
                cfg = EXERCISES["squat"]
                coach = RealtimeCoach("squat", cfg)
                t = 0.0
                for _ in range(max(2, int(0.8 / dt))):
                    t += dt
                    coach.update(cfg["start"], t, confidence=0.95, delta=6.0, torso=6.0, frontal=0.9)
                for _ in range(2):
                    steps = max(2, int(1.2 / dt))
                    for i in range(1, steps + 1):
                        t += dt
                        coach.update(153 - 45 * (i / steps), t, confidence=0.95, delta=6.0, torso=6.0, frontal=0.9)
                    for i in range(1, steps + 1):
                        t += dt
                        coach.update(108 + 45 * (i / steps), t, confidence=0.95, delta=6.0, torso=6.0, frontal=0.9)
                    for _ in range(max(2, int(0.5 / dt))):
                        t += dt
                        coach.update(cfg["start"], t, confidence=0.95, delta=6.0, torso=6.0, frontal=0.9)
                self.assertEqual(coach.summary()["complete_attempts"], 2)

    def test_peak_angle_reports_the_raw_deepest_angle(self):
        coach, _ = drive("squat", 108, reps=1)
        self.assertAlmostEqual(coach.attempts[0]["peak_angle"], 108.0, delta=1.0)


if __name__ == "__main__":
    unittest.main()
