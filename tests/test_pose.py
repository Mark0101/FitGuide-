import unittest

import numpy as np

from backend.pose_engine import CHAINS, EXERCISES, Motion, extract_measurement


def timeline(motion, *angles, start=0.):
    for index, value in enumerate(angles):
        motion.step(value, start+index*.15)
    return start+len(angles)*.15


class MotionTests(unittest.TestCase):
    def test_complete_cycles(self):
        for exercise,cfg in EXERCISES.items():
            with self.subTest(exercise=exercise):
                sign = 1 if cfg["reverse"] else -1
                home, turn = cfg["start"]-sign*12, cfg["turn"]+sign*10
                motion = Motion(exercise)
                t = timeline(motion,*([home]*5),*([turn]*8))
                self.assertEqual(motion.repetitions, 1 if exercise=="deadlift" else 0)
                t = timeline(motion,*([home]*7),*([turn]*8),*([home]*7),start=t)
                self.assertEqual(motion.repetitions, 2)
                self.assertEqual(len(motion.durations), 2)
                motion.step(turn,t-1.)
                self.assertEqual(motion.sampled,35)

    def test_missing_keypoints_interrupt_partial_rep(self):
        motion = Motion("squat")
        t = timeline(motion,*([175]*5),*([90]*8))
        self.assertEqual(motion.stage,"return")
        t = timeline(motion,*([None]*7),*([175]*8),start=t)
        self.assertEqual(motion.repetitions,0)
        timeline(motion,*([90]*8),*([175]*8),start=t)
        self.assertEqual(motion.repetitions,1)

    def test_joint_angle_survives_view_rotation_and_side_occlusion(self):
        points = np.zeros((33,3))
        visibility = np.zeros(33)
        for offset,shift in ((-1,-.3),(0,.3)):
            idx = np.array(CHAINS["knee"])+offset
            points[idx] = [[shift,1,0],[shift,0,0],[shift+.5,0,1]]
            visibility[idx] = .9
        a = .9
        rotation = np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        self.assertAlmostEqual(extract_measurement(points,visibility,"knee")[0],90.)
        visibility[25] = .3
        value,_,side,_ = extract_measurement(points @ rotation.T,visibility,"knee","left")
        self.assertEqual(side,"right")
        self.assertAlmostEqual(value,90.)


if __name__ == "__main__":
    unittest.main()
