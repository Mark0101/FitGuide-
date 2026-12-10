"""Behavioral checks for the independently implemented repository-inspired flow."""
import math
import threading
import unittest
from types import SimpleNamespace

import numpy as np

from backend.pose_engine import EXERCISES, Motion, PoseEngine, PoseObservation
from backend.realtime_coach import RealtimeCoach
from backend.view_tracker import ViewTracker


def axis(degrees):
    a=math.radians(degrees)
    return np.array([math.cos(a),0.,math.sin(a)])


def skeleton(knee=170., yaw=0.):
    p=np.zeros((33,3))
    for offset,x in ((-1,-.2),(0,.2)):
        p[12+offset]=[x,-2,0];p[24+offset]=[x,-1,0];p[26+offset]=[x,0,0]
        a=math.radians(knee);p[28+offset]=[x+math.sin(a),-math.cos(a),0]
    a=math.radians(yaw);rotation=np.array([[math.cos(a),0,-math.sin(a)],[0,1,0],[math.sin(a),0,math.cos(a)]])
    return p@rotation.T


class IntegrationTests(unittest.TestCase):
    def test_slow_continuous_yaw_does_not_interrupt_a_full_squat(self):
        engine=object.__new__(PoseEngine);motion=Motion('squat')
        values=[170]*6+np.linspace(170,90,12).tolist()+[90]*4+np.linspace(90,170,12).tolist()+[170]*6
        for i,value in enumerate(values):
            engine.infer=lambda frame,p=skeleton(value,i*1.5):(p,np.ones(33)*.95,.8)
            result=engine.analyze(np.zeros((64,64,3),np.uint8),'squat',motion,i*.1)
            self.assertEqual(result['tracking']['state'],'stable')
        self.assertEqual(motion.repetitions,1)
        self.assertEqual(motion.coach.summary()['complete_attempts'],1)

    def test_fast_cumulative_turn_is_detected_without_a_single_large_jump(self):
        tracker=ViewTracker()
        states=[tracker.update(axis(i*12),i*.1) for i in range(6)]
        self.assertFalse(states[0]);self.assertTrue(any(states))
        self.assertTrue(tracker.update(axis(60),.7))
        self.assertFalse(tracker.update(axis(60),1.4))

    def test_moderate_camera_tilt_invalidates_torso_baseline(self):
        engine=object.__new__(PoseEngine);motion=Motion('dumbbell_lateral_raise')
        base=skeleton()
        base[13]=base[11]+[0,1,0];base[14]=base[12]+[0,1,0]
        for i in range(5):
            engine.infer=lambda frame:(base,np.ones(33)*.95,.9)
            engine.analyze(np.zeros((64,64,3),np.uint8),'dumbbell_lateral_raise',motion,i*.1)
        self.assertIsNotNone(motion.coach.baseline_torso)
        for i in range(1,12):
            a=math.radians(i*2);roll=np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
            engine.infer=lambda frame,p=base@roll.T:(p,np.ones(33)*.95,.9)
            result=engine.analyze(np.zeros((64,64,3),np.uint8),'dumbbell_lateral_raise',motion,.4+i*.1)
        self.assertTrue(result['detected'])
        self.assertEqual(result['tracking']['limited_checks'],['torso'])
        self.assertIsNone(motion.coach.baseline_torso)
        self.assertFalse(any(e['code']=='torso' for e in motion.coach.events))

    def test_turn_during_motion_marks_current_attempt_uncertain(self):
        engine=object.__new__(PoseEngine);motion=Motion('squat')
        for i,value in enumerate([170]*6+[100]*8):
            engine.infer=lambda frame,p=skeleton(value):(p,np.ones(33)*.95,.8)
            engine.analyze(np.zeros((64,64,3),np.uint8),'squat',motion,i*.1)
        for i in range(1,6):
            engine.infer=lambda frame,p=skeleton(100,i*12):(p,np.ones(33)*.95,.8)
            result=engine.analyze(np.zeros((64,64,3),np.uint8),'squat',motion,1.3+i*.1)
        self.assertEqual(result['tracking']['state'],'moving')
        self.assertEqual(result['form']['issues'],[])
        self.assertIsNone(result['pose'])
        self.assertEqual(motion.repetitions,0)
        self.assertFalse(motion.coach.attempts[0]['complete'])

    def test_low_confidence_cannot_count_while_correction_is_suspended(self):
        engine=object.__new__(PoseEngine);motion=Motion('squat')
        engine.infer=lambda frame:(skeleton(),np.ones(33)*.6,.8)
        for i in range(10):result=engine.analyze(np.zeros((64,64,3),np.uint8),'squat',motion,i*.1)
        self.assertFalse(result['detected']);self.assertEqual(motion.visible,0)
        self.assertEqual(result['form']['status'],'unobservable')

    def test_phase_feedback_and_focus_are_evidence_based(self):
        coach=RealtimeCoach('squat',EXERCISES['squat'])
        values=[170]*6+np.linspace(170,125,12).tolist()+[125]*4+np.linspace(125,170,12).tolist()+[170]*6
        phases={coach.update(v,i*.1)['phase'] for i,v in enumerate(values)}
        self.assertTrue({'eccentric','concentric','ready'}.issubset(phases))
        report=coach.summary();self.assertEqual(report['next_focus']['code'],'range')
        self.assertEqual(report['assessed_attempts'],1)
        self.assertGreater(report['attempts'][0]['concentric_seconds'],0)
        self.assertEqual(report['attempts'][0]['concentric_label'],'起身站立')
        self.assertNotIn('score',report)

    def test_missing_evidence_does_not_produce_positive_next_set_advice(self):
        coach=RealtimeCoach('squat',EXERCISES['squat'])
        for i in range(10):coach.update(None,i*.1)
        self.assertEqual(coach.summary()['next_focus']['code'],'visibility')

    def test_inference_adds_finite_projection_and_keeps_three_value_contract(self):
        engine=object.__new__(PoseEngine);engine.lock=threading.Lock()
        image=[SimpleNamespace(x=.5,y=.5,visibility=.9) for _ in range(33)]
        image[0]=SimpleNamespace(x=float('nan'),y=.5,visibility=.9)
        image[1]=SimpleNamespace(x=.5,y=.5,visibility=float('nan'))
        world=[SimpleNamespace(x=float(i%2),y=float(i//2),z=0) for i in range(33)]
        engine.pose=SimpleNamespace(process=lambda frame:SimpleNamespace(
            pose_landmarks=SimpleNamespace(landmark=image),pose_world_landmarks=SimpleNamespace(landmark=world)))
        observation=engine.infer(np.zeros((200,100,3),np.uint8))
        a,b,c=observation
        self.assertIsInstance(observation,PoseObservation)
        self.assertEqual(observation.landmarks[0],[0.,0.,0.])
        self.assertTrue(np.isfinite(observation.landmarks).all())
        self.assertEqual((observation.width,observation.height),(100,200))


if __name__=='__main__':unittest.main()
