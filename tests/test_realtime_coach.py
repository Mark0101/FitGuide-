import math
import unittest

import numpy as np

from backend.pose_engine import EXERCISES, Motion, PoseEngine
from backend.realtime_coach import RealtimeCoach


def cycle(exercise, depth=1.3):
    cfg = EXERCISES[exercise]
    sign = 1 if cfg['reverse'] else -1
    home = cfg['start']-sign*12
    turn = cfg['start']+sign*abs(cfg['turn']-cfg['start'])*depth
    return [home]*6 + np.linspace(home,turn,12).tolist()+[turn]*4+np.linspace(turn,home,12).tolist()+[home]*6


class CoachTests(unittest.TestCase):
    def feed(self, coach, values, start=0., **kwargs):
        replies = [coach.update(v, start+i*.1, **kwargs) for i,v in enumerate(values)]
        return replies, start+len(values)*.1

    def test_complete_cycles_for_all_five_actions(self):
        for exercise,cfg in EXERCISES.items():
            with self.subTest(exercise=exercise):
                coach=RealtimeCoach(exercise,cfg)
                self.feed(coach,cycle(exercise))
                result=coach.summary()
                self.assertEqual(result['complete_attempts'],1)
                self.assertEqual(result['review_attempts'],0)
                self.assertFalse(result['calibrated'])
                self.assertNotIn('score',result)
                self.assertGreater(result['attempts'][0]['end_seconds'],result['attempts'][0]['start_seconds'])

    def test_shallow_attempt_is_recorded_even_when_original_counter_cannot_count(self):
        coach=RealtimeCoach('squat',EXERCISES['squat'])
        replies,_=self.feed(coach,cycle('squat',depth=.6))
        result=coach.summary()
        self.assertEqual(result['complete_attempts'],1)
        self.assertEqual(result['review_attempts'],1)
        self.assertEqual(result['findings'][0]['code'],'range')
        self.assertEqual(len(result['events']),1)
        self.assertTrue(any(r.get('cue',{}).get('code')=='range' for r in replies))
        self.assertTrue(any(r['status']=='attention' for r in replies))

    def test_no_rep_from_standing_or_starting_halfway(self):
        for values in ([170]*80,[125]*50+[170]*30):
            coach=RealtimeCoach('squat',EXERCISES['squat'])
            self.feed(coach,values)
            self.assertFalse(coach.summary()['attempts'])

    def test_reaching_reference_later_resolves_early_range_hint(self):
        coach=RealtimeCoach('squat',EXERCISES['squat'])
        _,t=self.feed(coach,[170]*6+[128]*10+[141]*6)
        self.assertTrue(any(e['code']=='range' for e in coach.events))
        self.feed(coach,[95]*10+[170]*10,start=t)
        self.assertEqual(coach.summary()['complete_attempts'],1)
        self.assertFalse(any(e['code']=='range' for e in coach.events))

    def test_missing_pose_and_pause_end_the_attempt_as_uncertain(self):
        for pause in (False,True):
            coach=RealtimeCoach('squat',EXERCISES['squat'])
            _,t=self.feed(coach,cycle('squat')[:20])
            if pause:coach.update(170,t+2)
            else:self.feed(coach,[None]*12,start=t)
            row=coach.summary()['attempts'][0]
            self.assertEqual(row['status'],'uncertain')
            self.assertFalse(row['complete'])
            self.assertTrue(row['reason'])

    def test_low_confidence_does_not_clear_a_check(self):
        coach=RealtimeCoach('bench_press',EXERCISES['bench_press'])
        replies,_=self.feed(coach,cycle('bench_press'),confidence=.6)
        self.assertTrue(all(r['status']=='unobservable' for r in replies))
        self.assertFalse(coach.summary()['attempts'])

    def test_arms_require_continuity_and_expire_when_occluded(self):
        coach=RealtimeCoach('bench_press',EXERCISES['bench_press'])
        _,t=self.feed(coach,[165]*6)
        replies,t=self.feed(coach,[90]*12,start=t,delta=35)
        self.assertTrue(any(any(i['code']=='arms' for i in r['issues']) for r in replies))
        one_side=coach.update(90,t+.01,delta=None)
        self.assertFalse(one_side['issues'])
        hidden=coach.update(None,t+.1)
        self.assertEqual(hidden['issues'],[])
        self.assertNotIn('cue',hidden)
        resumed=coach.update(90,t+.2,delta=35)
        self.assertFalse(resumed['issues'])

    def test_absent_bilateral_evidence_is_unknown(self):
        coach=RealtimeCoach('pull_up',EXERCISES['pull_up'])
        self.feed(coach,cycle('pull_up'))
        arms=next(x for x in coach.attempts[0]['checks'] if x['code']=='arms')
        self.assertEqual(arms['status'],'uncertain')

    def test_duplicate_frame_does_not_duplicate_events_or_counts(self):
        coach=RealtimeCoach('squat',EXERCISES['squat'])
        self.feed(coach,cycle('squat',depth=.6))
        before=(coach.total,len(coach.events),len(coach.attempts))
        coach.update(90,1.)
        self.assertEqual(before,(coach.total,len(coach.events),len(coach.attempts)))

    def test_quick_return_is_lowering_for_deadlift_but_not_for_squat(self):
        for exercise,expected in [('deadlift',True),('squat',False)]:
            cfg=EXERCISES[exercise];sign=1 if cfg['reverse'] else -1
            home,turn=cfg['start']-sign*12,cfg['turn']+sign*12
            coach=RealtimeCoach(exercise,cfg)
            self.feed(coach,[home]*6+np.linspace(home,turn,16).tolist()+[turn]*5+np.linspace(turn,home,3).tolist()+[home]*6)
            self.assertEqual(any(e['code']=='tempo' for e in coach.events),expected)

    def test_sparse_frames_cannot_mark_attempt_as_assessed(self):
        coach=RealtimeCoach('squat',EXERCISES['squat'])
        for i,value in enumerate(cycle('squat')):coach.update(value,i*.6)
        self.assertTrue(coach.attempts)
        self.assertTrue(all(a['status']=='uncertain' for a in coach.attempts))

    def test_torso_change_needs_a_visible_baseline_and_sustained_evidence(self):
        coach=RealtimeCoach('dumbbell_lateral_raise',EXERCISES['dumbbell_lateral_raise'])
        _,t=self.feed(coach,[20]*6,torso=2,frontal=.9)
        replies,_=self.feed(coach,[80]*12,start=t,torso=25,frontal=.9)
        self.assertTrue(any(any(i['code']=='torso' for i in r['issues']) for r in replies))
        other=RealtimeCoach('dumbbell_lateral_raise',EXERCISES['dumbbell_lateral_raise'])
        self.feed(other,cycle('dumbbell_lateral_raise'),torso=25,frontal=.4)
        self.assertFalse(any(e['code']=='torso' for e in other.events))

    def test_view_interrupt_is_per_session(self):
        first=Motion('squat');second=Motion('squat')
        self.feed(first.coach,cycle('squat')[:20])
        first.coach.interrupt(3.,'镜头变化')
        self.assertEqual(first.coach.attempts[0]['status'],'uncertain')
        self.assertFalse(second.coach.attempts)

    def test_engine_adds_form_and_resets_on_sudden_yaw(self):
        engine=object.__new__(PoseEngine)
        world=np.zeros((33,3));vis=np.ones(33)*.95
        world[11]=[-.3,-1,0];world[12]=[.3,-1,0]
        world[23]=[-.3,0,0];world[24]=[.3,0,0]
        world[25]=[-.3,1,0];world[26]=[.3,1,0]
        world[27]=[-.3,2,0];world[28]=[.3,2,0]
        engine.infer=lambda frame:(world,vis,.9)
        motion=Motion('squat')
        for t in (0.,.15,.3):reply=engine.analyze(np.zeros((64,64,3),np.uint8),'squat',motion,t)
        self.assertIn('form',reply)
        self.assertEqual(reply['form']['status'],'ready')
        world[11]=[0,-1,-.3];world[12]=[0,-1,.3]
        reply=engine.analyze(np.zeros((64,64,3),np.uint8),'squat',motion,.45)
        self.assertFalse(reply['detected'])
        self.assertEqual(reply['form']['status'],'unobservable')
        self.assertEqual(motion.repetitions,0)


if __name__=='__main__':unittest.main()
