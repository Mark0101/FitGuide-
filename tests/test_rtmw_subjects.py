import copy
import unittest
import numpy as np
from training import rtmw_subjects as subject
from training.check_rtmw_subjects import select_holdout
from training.rtmw_subject_cache import pose_input


def case(two_lifters=False):
    frames=[]
    for slot in range(32):
        y=40*np.sin(np.pi*slot/31);people=[]
        for k,moving in enumerate((True,two_lifters)):
            x=50+150*k;p=np.full((133,2),[x,50.])
            for j in range(133):p[j]=[x,50+(y if moving else 0)]
            p[[11,12],1]+=60;p[[13,14],1]+=90;p[[15,16,17,18,19,20,21,22],1]=220
            people.append((p,[x-30,20,x+30,240]))
        frames.append(dict(frame_index=slot,bboxes=[r[1] for r in people],keypoints=[r[0].tolist() for r in people],scores=[np.ones(133).tolist()]*2))
    return dict(metadata=dict(width=300,height=260),frames=frames)


class SubjectTests(unittest.TestCase):
    def test_active_lifter_beats_stationary_large_observer(self):
        c=case()
        for f in c['frames']:f['bboxes'][1]=[150,0,295,259]
        r=subject.process_case(c)
        self.assertTrue(r['selection']['pose_enabled']);self.assertEqual(r['selection']['selected_track_id'],0)

    def test_two_similar_lifters_are_ambiguous(self):
        r=subject.process_case(case(True));self.assertFalse(r['selection']['pose_enabled'])
        self.assertEqual(r['selection']['reason'],'ambiguous_lifters')

    def test_duplicate_upper_body_removed_but_other_person_retained(self):
        f=case()['frames'][0];f['bboxes'].append([25,25,75,110]);f['keypoints'].append(copy.deepcopy(f['keypoints'][0]));f['scores'].append([1.]*133)
        clean=subject.remove_duplicates(f)
        self.assertEqual(clean['raw_detection_indices'],[0,1])

    def test_detection_reordering_and_short_gap_do_not_switch_identity(self):
        c=case()
        for i,f in enumerate(c['frames']):
            if i%2:
                for key in ('bboxes','keypoints','scores'):f[key].reverse()
        c['frames'][12]=dict(frame_index=12,bboxes=[],keypoints=[],scores=[])
        r=subject.process_case(c);self.assertTrue(r['selection']['pose_enabled'])
        t=r['selection']['selected_track_id']
        for f in r['frames']:
            if t in f['track_ids']:self.assertLess(f['bboxes'][f['track_ids'].index(t)][0],100)

    def test_empty_case_returns_rgb_fallback(self):
        c=case()
        for f in c['frames']:
            for key in ('bboxes','keypoints','scores'):f[key]=[]
        r=subject.process_case(c);self.assertFalse(r['selection']['pose_enabled']);self.assertIsNone(r['proposed_track_id'])

    def test_selection_ignores_error_label_and_preserves_input(self):
        c=case();before=copy.deepcopy(c);a=subject.process_case(dict(c,label=0));b=subject.process_case(dict(c,label=1))
        self.assertEqual(a['selection'],b['selection']);self.assertEqual(c,before)

    def test_abrupt_identity_shift_does_not_become_reliable_pose(self):
        c=case()
        for i,f in enumerate(c['frames']):
            for key in ('bboxes','keypoints','scores'):f[key]=f[key][:1]
            if i>=16:
                for k in range(1):
                    for point in f['keypoints'][k]:point[0]+=120
                    f['bboxes'][k][0]+=120;f['bboxes'][k][2]+=120
        self.assertFalse(subject.process_case(c)['selection']['pose_enabled'])

    def test_new_source_selection_has_no_pilot_groups_or_eval_clips(self):
        rows=[]
        for y in (0,1):
            for b,d in enumerate((2.,3.5,5.)):
                for i in range(8):rows.append(dict(id=f'{y}_{b}_{i}',group=f'{y}_{b}_{i}',label=y,partition='fit',augmentation=False,duration=d))
        excluded={rows[0]['group'],rows[1]['group']}
        for r in rows[:6]:rows.append(dict(r,id='valid_'+r['id'],partition='external_validation'))
        selected=select_holdout(dict(samples=rows),excluded)
        self.assertEqual(len(selected),24);self.assertEqual(len({r['group'] for r in selected}),24)
        self.assertFalse(excluded&{r['group'] for r in selected});self.assertTrue(all(r['partition']=='fit' for r in selected))
        self.assertEqual(selected,select_holdout(dict(samples=rows),excluded))

    def test_rejected_subject_has_zero_cache_even_if_candidate_is_present(self):
        c=subject.process_case(case(True));self.assertIsNotNone(c['proposed_track_id'])
        p,s,m=pose_input(c);self.assertFalse(p.any());self.assertFalse(s.any());self.assertFalse(m.any())

    def test_missing_frame_and_outside_point_are_masked_in_cache(self):
        c=subject.process_case(case());t=c['selection']['selected_track_id'];f=c['frames'][5];k=f['track_ids'].index(t)
        f['keypoints'][k][13]=[-4,12]
        c['frames'][6]['track_ids']=[]
        p,s,m=pose_input(c);self.assertFalse(m[5,13]);self.assertFalse(p[5,13].any());self.assertFalse(m[6].any())
        self.assertTrue(m[7].any());self.assertTrue(np.isfinite(p).all())


if __name__=='__main__':unittest.main()
