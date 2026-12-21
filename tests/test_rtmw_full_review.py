import unittest
import json
import tempfile
from pathlib import Path
from training.review_rtmw_full import audit_queue
from training.apply_rtmw_full_review import run
from training.rtmw_pose_pilot import sha256


class AuditQueueTests(unittest.TestCase):
    def rows(self):
        return [dict(id=f'{part}_{y}_{i}',group=f'{part}_{y}_{i}',partition=part,label=y,quality_enabled=i%3!=0,
            diagnostics=dict(review_priority=float(i%7))) for part in ('fit','calibration','external_validation') for y in (0,1) for i in range(40)]

    def test_queue_uses_balanced_new_fit_groups_only(self):
        rows=self.rows();excluded={'fit_0_0','fit_1_2'};q=audit_queue(rows,excluded)
        self.assertEqual(len(q),32);self.assertEqual(sum(r['label']==0 for r in q),16)
        self.assertEqual(len({r['group'] for r in q}),32);self.assertTrue(all(r['partition']=='fit' for r in q))
        self.assertFalse({r['group'] for r in q}&excluded);self.assertEqual(q,audit_queue(rows,excluded))

    def test_queue_includes_rejected_and_high_risk_cases(self):
        q=audit_queue(self.rows(),set());reasons={r['audit_reason'] for r in q}
        self.assertIn('fallback_review',reasons);self.assertIn('high_risk_review',reasons);self.assertIn('random_review',reasons)

    def test_manual_exclusions_reject_non_fit_and_changed_cases_before_writing(self):
        for part,case_hash in (('calibration','same'),('fit','changed')):
            with self.subTest(part=part),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);source=root/'source';source.mkdir()
                rows=[dict(id=str(i),partition=part,case_sha256='same') for i in range(1378)]
                (source/'manifest.json').write_text(json.dumps(dict(samples=rows)),encoding='utf-8')
                review=root/'review.json';review.write_text(json.dumps(dict(source_manifest_sha256=sha256(source/'manifest.json'),
                    samples={'0':dict(reviewed=True,case_sha256=case_hash)})),encoding='utf-8')
                with self.assertRaisesRegex(ValueError,'fit case'):run(source,review,root/'output')
                self.assertFalse((root/'output').exists())

    def test_manual_exclusions_preserve_original_cache_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaisesRegex(ValueError,'Preserve source'):run(root,root/'review.json',root)


if __name__=='__main__':unittest.main()
