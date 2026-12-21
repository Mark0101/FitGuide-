import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from training import cache_rtmw_full as full,rtmw_pose_pilot as pose
from tests.test_rtmw_subjects import case
from training.rtmw_subjects import process_case


class FullCacheTests(unittest.TestCase):
    def test_only_fixed_original_partitions_are_allowed(self):
        rows=[dict(id=f'{p}_{i}',partition=p,label=i%2) for p,n in full.PARTS.items() for i in range(n)]
        data=dict(samples=rows+[dict(id='aug',partition='fit',label=1,augmentation=True)])
        self.assertEqual(len(full.original_rows(data)),1378)
        with self.assertRaises(ValueError):full.original_rows(dict(data,formal_test_included=True))
        with self.assertRaises(ValueError):full.original_rows(dict(samples=rows+[dict(id='test',partition='test',label=0)]))

    def test_consistent_pose_and_review_cannot_enable_rejected_subject(self):
        c=process_case(case());p,s=pose.chosen_pose(c,c['selection']['selected_track_id'])
        xy,score,mask,enabled,frames,d=full.arrays_for(c,p,s)
        self.assertTrue(enabled);self.assertEqual(frames,32);self.assertTrue(np.isfinite(xy).all())
        xy,score,mask,enabled,frames,d=full.arrays_for(c,p,s,dict(reviewed=True,disable_pose=True))
        self.assertFalse(enabled);self.assertFalse(mask.any());self.assertFalse(xy.any());self.assertFalse(score.any())

    def test_manual_bad_frame_is_removed_without_deleting_video(self):
        c=process_case(case());p,s=pose.chosen_pose(c,c['selection']['selected_track_id'])
        xy,score,mask,enabled,frames,d=full.arrays_for(c,p,s,dict(reviewed=True,blocked_slots=[20]))
        self.assertTrue(enabled);self.assertEqual(frames,31);self.assertEqual(mask.shape,(32,23));self.assertFalse(mask[20].any())

    def test_changed_resume_artifact_or_source_is_rejected(self):
        base=pose.ROOT/'work/rtmw_full_tests';base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            root=Path(folder);f=root/'pose.npz';f.write_bytes(b'pose');row=dict(id='squat:1',sha256='video',partition='fit',label=1)
            record=dict(source_sha256='video',partition='fit',label=1,pose=f.name,pose_sha256=pose.sha256(f),raw=None,case=None,flip=None)
            pose.save(root/'records/squat_1.json',record)
            self.assertEqual(full.checked_record(root,row),record)
            with self.assertRaises(ValueError):full.checked_record(root,dict(row,sha256='other'))
            f.write_bytes(b'changed')
            with self.assertRaises(ValueError):full.checked_record(root,row)

    def test_status_keeps_training_disabled_and_partitions_separate(self):
        rows=[dict(partition='fit',label=0,quality_enabled=True),dict(partition='calibration',label=1,quality_enabled=False)]
        r=full.summary(rows,1378,'running')
        self.assertFalse(r['fusion_training_allowed']);self.assertFalse(r['formal_training_ready'])
        self.assertEqual(r['by_partition']['fit']['quality_candidates'],1);self.assertEqual(r['by_label']['1']['quality_candidates'],0)


if __name__=='__main__':unittest.main()
