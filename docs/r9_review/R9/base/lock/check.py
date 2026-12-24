"""Offline lock regression checks. Uses only synthetic observations and bundled reports."""
from pathlib import Path
import hashlib
import json
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runtime import Feedback, TargetSession, np
from target import Lock, point_seed
from reacquire import Reacquire
from station import Station
from stance import Stance


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


BOX = np.array([[20, 10, 120, 310]], dtype=float)
COLOR = np.zeros((1, 256), dtype=np.float32)
COLOR[0, [0, 128]] = 1.
OTHER = np.roll(COLOR, 2, axis=1)


def standing():
    pose = np.zeros((17, 3), dtype=np.float32)
    pose[:, 2] = .9
    for side, x in enumerate((60, 80)):
        pose[np.array([5, 11, 13, 15]) + side, :2] = [[x, 60], [x, 150], [x, 220], [x, 295]]
    return pose


class FakeDetector:
    """Exercise the live selection and scoring paths without an inference service."""
    def __init__(self):
        self.boxes = BOX.copy()
        self.calls = 0

    def detect_persons(self, frame):
        return self.boxes

    def estimate(self, frame, boxes):
        self.calls += 1
        return standing()[None], None


class TargetChecks(unittest.TestCase):
    def test_selection_and_ambiguity(self):
        boxes = np.vstack([BOX, BOX + [60, 0, 60, 0]])
        self.assertEqual(point_seed(boxes, [40, 90]), 0)
        self.assertIsNone(point_seed(boxes, [100, 90]))
        self.assertIsNone(point_seed(boxes, [0, 90]))
        with self.assertRaises(ValueError):
            point_seed(boxes, [np.nan, 90])
        lock = Lock()
        lock.start(0., BOX, COLOR, 0)
        self.assertEqual(lock.step(.13, BOX, OTHER, lambda j: True), -1)
        self.assertEqual(lock.step(.26, BOX, COLOR, lambda j: False), -1)
        self.assertEqual(lock.state, "low_pose")
        self.assertEqual(lock.step(.39, BOX.repeat(2, 0), COLOR.repeat(2, 0), lambda j: True), -1)
        self.assertEqual(lock.state, "ambiguous")
        self.assertEqual(lock.time, 0.)
        np.testing.assert_array_equal(lock.recent, COLOR[0])
        self.assertEqual(lock.step(.52, BOX, COLOR, lambda j: True), -1)
        self.assertEqual(lock.state, "confirming")
        self.assertEqual(lock.step(.65, BOX, COLOR, lambda j: True), 0)
        self.assertEqual(lock.step(1.86, BOX, COLOR, lambda j: True), -1)
        self.assertEqual(lock.state, "expired")

    def test_relock_requires_consecutive_evidence(self):
        tr = Reacquire()
        tr.start(0., BOX, COLOR, 0)
        self.assertEqual(tr.generation, 1)
        valid = lambda j: True
        # A wrong appearance interrupts the confirmation streak even at the old location.
        for t, c in [(1.4, COLOR), (1.53, COLOR), (1.66, OTHER), (1.79, COLOR), (1.92, COLOR)]:
            self.assertEqual(tr.step(t, BOX, c, valid), -1)
            self.assertEqual(tr.generation, 1)
        self.assertEqual(tr.step(2.05, BOX, COLOR, valid), 0)
        self.assertEqual(tr.generation, 2)
        self.assertEqual(tr.state, "locked")
        self.assertEqual(tr.step(6.06, BOX, COLOR, valid), -1)
        self.assertEqual(tr.state, "expired")
        self.assertIsNone(tr.anchor)
        self.assertEqual(tr.step(6.19, BOX, COLOR, valid), -1)

    def test_station_rejects_competitor_and_foot_shift(self):
        tr = Station()
        p = standing()
        tr.start(0., BOX, COLOR, 0, p)
        self.assertEqual(tr.step(.13, BOX.repeat(2, 0), COLOR.repeat(2, 0), lambda j: True, {}), -1)
        self.assertEqual(tr.state, "ambiguous")
        moved = p.copy()
        moved[15:17, 0] += 100.
        self.assertEqual(tr.step(.26, BOX, COLOR, lambda j: True, {0: moved}), -1)
        self.assertEqual(tr.step(.39, BOX, COLOR, lambda j: True, {0: p}), -1)
        self.assertEqual(tr.step(.52, BOX, COLOR, lambda j: True, {0: p}), 0)
        self.assertEqual(tr.generation, 2)
        self.assertEqual(tr.step(4.53, BOX, COLOR, lambda j: True, {0: p}), -1)
        self.assertEqual(tr.state, "expired")

    def test_scaled_station_rejects_ambiguous_scale_updates(self):
        tr = Stance()
        p = standing()
        box = np.array([[20., 120., 120., 310.]])
        bent = p.copy()
        bent[[5, 6], 1] = 140.
        bent[[11, 12], 1] = 215.
        bent[[13, 14], 0] += 64.
        tr.start(0., box, COLOR, 0, bent)
        initial = tr.height
        self.assertGreater(initial, tr.initial_height)
        self.assertLessEqual(initial, 1.8 * tr.initial_height)
        self.assertEqual(tr.step(.13, BOX.repeat(2, 0), COLOR.repeat(2, 0), lambda j: True, [p, p]), -1)
        self.assertEqual(tr.height, initial)
        self.assertEqual(tr.step(.26, BOX, COLOR, lambda j: True, [p]), -1)
        self.assertEqual(tr.step(.39, BOX, COLOR, lambda j: True, [p]), 0)
        self.assertGreaterEqual(tr.height, initial)
        self.assertLessEqual(tr.height, 1.8 * tr.initial_height)

    def test_history_and_confidence(self):
        fb = Feedback("side")
        fb.update(0., standing(), 1)
        previous = fb.scorer
        previous.quality.history.append(np.ones(33))
        self.assertEqual(fb.update(.13, None, 1, unsafe=True), [])
        self.assertEqual(fb.finish(), [])
        self.assertIsNone(fb.scorer)
        fb.update(.26, standing(), 1)
        self.assertIsNot(fb.scorer, previous)
        self.assertEqual(len(fb.scorer.quality.history), 0)
        previous = fb.scorer
        previous.quality.history.append(np.ones(33))
        fb.update(.39, standing(), 2)
        self.assertIsNot(fb.scorer, previous)
        self.assertEqual(len(fb.scorer.quality.history), 0)
        tagged = fb.tag(dict(confidence="中", results={"shallow_depth": {"confidence": "中"}}), .40)
        self.assertEqual(tagged["confidence"], "低")
        self.assertEqual(tagged["results"]["shallow_depth"]["confidence"], "低")
        self.assertTrue(tagged["after_gap"])
        self.assertEqual(fb.tag(dict(confidence="中"), 1.01)["confidence"], "中")

    def test_live_selector_and_expiry(self):
        net = FakeDetector()
        session = TargetSession(net, "side")
        image = np.full((320, 240, 3), 100, dtype=np.uint8)
        self.assertEqual(session.step(0., image), [])
        self.assertEqual(net.calls, 0)
        self.assertEqual(session.step(.1, image, (.25, .4)), [])
        self.assertEqual(session.state, "locked")
        net.boxes = BOX.repeat(2, 0)
        self.assertEqual(session.step(.23, image), [])
        self.assertIsNone(session.box)
        self.assertIsNone(session.feedback.scorer)
        self.assertEqual(session.finish(), [])
        with self.assertRaises(ValueError):
            session.step(.36, image, (.25, .4))
        net.boxes = BOX.copy()
        session.step(.49, image, (.25, .4))
        self.assertEqual(session.step(4.50, image), [])
        self.assertEqual(session.state, "expired")
        self.assertEqual(session.step(4.63, image), [])
        self.assertEqual(net.calls, 2)
        session.step(4.76, image, (.25, .4))
        self.assertEqual(session.state, "locked")


class ReportChecks(unittest.TestCase):
    def ratio(self, actual, numerator, denominator):
        if denominator:
            self.assertAlmostEqual(actual, numerator / denominator, places=11)
        else:
            self.assertIsNone(actual)

    def test_tracking_counts_and_ratios(self):
        for group in ("prior", "new", "held"):
            data = read(group + ".json")
            self.assertEqual(data["group"], group)
            for f, digest in data["sha256"].items():
                self.assertEqual(hashlib.sha256((HERE / f).read_bytes()).hexdigest(), digest, f)
            for threshold in ("0.3", "0.5"):
                scenes = data[threshold]
                parts = [item for key, item in scenes.items() if key != "total"]
                self.assertTrue(parts)
                for mode in ("r3", "stop", "motion", "lock", "relock"):
                    total = scenes["total"][mode]
                    rows = [item[mode] for item in parts]
                    for field in ("seeds", "identities", "evaluable", "sampled_frames", "exit_frames",
                                  "exit_selected", "all_annotated", "available_detections", "possible_in_scored_frames"):
                        self.assertEqual(total[field], sum(x[field] for x in rows))
                    for key in ("all", "overlap"):
                        for field in ("present", "selected", "correct", "other", "unmatched"):
                            self.assertEqual(total[key][field], sum(x[key][field] for x in rows))
                    for item in rows + [total]:
                        self.assertLessEqual(item["evaluable"], item["seeds"])
                        self.assertLessEqual(item["seeds"], item["identities"])
                        self.assertLessEqual(item["exit_selected"], item["exit_frames"])
                        self.ratio(item["exit_rate"], item["exit_selected"], item["exit_frames"])
                        self.assertLessEqual(item["overlap"]["present"], item["all"]["present"])
                        for key in ("all", "overlap"):
                            r = item[key]
                            s, n, h = r["selected"], r["present"], r["correct"]
                            self.assertLessEqual(s, n)
                            self.assertEqual(h + r["other"] + r["unmatched"], s)
                            self.ratio(r["precision"], h, s)
                            self.ratio(r["recall"], h, n)
                            self.ratio(r["coverage"], s, n)
                            self.ratio(r["f1"], 2*h, s+n)
                            self.ratio(r["wrong_person_per_present"], r["other"], n)

    def test_composite_squat_scores(self):
        for split in ("val", "test"):
            data = read("mix_" + split + ".json")
            self.assertEqual(data["split"], split)
            self.assertLessEqual(data["initialized"], data["scenes"])
            for method, stats in data.items():
                if not isinstance(stats, dict) or "counts" not in stats:
                    continue
                c = stats["counts"]
                self.assertEqual(c["visible"], data["r3"]["counts"]["visible"])
                self.assertLessEqual(c.get("correct", 0) + c.get("other", 0), c["visible"])
                self.assertLessEqual(c.get("hidden_selected", 0), c["hidden"])
                for k in ("shallow_depth", "forward_lean"):
                    m = stats[k]
                    self.assertEqual(m["n"], data["r3"][k]["n"])
                    self.assertEqual(m["positives"], data["r3"][k]["positives"])
                    self.assertLessEqual(m["tp"]+m["fp"], m["matched"])
                    self.assertLessEqual(m["matched"], m["n"])
                    self.assertEqual(m["tp"]+m["fn"], m["positives"])
                    self.assertEqual(m["fp"]+m["extra"], m["false_alerts"])
                    self.assertLessEqual(c.get("wrong_alerts_"+k, 0), m["extra"])
                    self.ratio(m["strict_f1"], 2*m["tp"], max(1, 2*m["tp"]+m["fn"]+m["false_alerts"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
