"""指标分级策略：谁能对用户说话，谁只能写日志。"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import metric_tiers as tiers  # noqa: E402


class TiersTest(unittest.TestCase):
    def test_policy_covers_every_code_the_product_can_emit(self):
        # 新增指标必须显式登记，否则"降级"就没有覆盖面可言。
        from backend.quality import ADVICE as IMAGE_ADVICE
        from backend.video_quality import ADVICE as VIDEO_ADVICE
        known = set(IMAGE_ADVICE) | set(VIDEO_ADVICE)
        try:
            # 影子模式只在 v0.6.1 那条线上，本分支尚未接入，缺了就只查现有的码。
            from backend.squat_pilot import TASK_VIEW, SHADOW_TASKS
            known |= set(TASK_VIEW) | set(SHADOW_TASKS)
        except ImportError:
            pass
        missing = sorted(known - set(tiers.policy()['codes']))
        self.assertEqual(missing, [], f"这些指标没有分级：{missing}")

    def test_knee_in_is_downgraded_and_knee_forward_is_not(self):
        self.assertFalse(tiers.surface('KIE'))
        self.assertEqual(tiers.tier('KIE'), 'research')
        self.assertTrue(tiers.surface('KFE'))
        self.assertFalse(tiers.audible('KIE'))

    def test_downgrade_keeps_the_score_but_removes_the_conclusion(self):
        raw = {'code': 'KIE', 'status': 'error_detected', 'title': '可能出现膝部内移',
               'advice': '复核下蹲和站起时的膝部移动轨迹', 'confidence': .91,
               'segments': [{'start_seconds': 0., 'end_seconds': 3.}]}
        out = tiers.downgrade(raw)
        self.assertEqual(out['status'], 'research_only')
        self.assertFalse(out['surface'])
        self.assertEqual(out['title'], '膝部内移：本版不给出结论')
        self.assertEqual(out['advice'], '')
        self.assertEqual(out['confidence'], .91)
        self.assertEqual(out['segments'], [])
        self.assertEqual(raw['status'], 'error_detected', '不得就地修改原始结果')

    def test_surfaced_metrics_pass_through_untouched(self):
        raw = {'code': 'KFE', 'status': 'error_detected', 'title': '膝部前移标签需要复核', 'advice': 'x'}
        self.assertIs(tiers.downgrade(raw), raw)

    def test_feedback_drops_research_codes_even_if_the_provider_shouts(self):
        findings = [{'code': 'KIE', 'status': 'error_detected', 'title': 't', 'advice': 'a'},
                    {'code': 'KFE', 'status': 'error_detected', 'title': '膝部前移标签需要复核', 'advice': 'a'},
                    {'code': 'SS', 'status': 'no_error_detected', 'title': 't', 'advice': ''}]
        self.assertEqual([f['code'] for f in tiers.feedback(findings)], ['KFE'])

    def test_unknown_code_fails_open_so_new_metrics_are_not_silently_hidden(self):
        self.assertTrue(tiers.surface('SOMETHING_NEW'))
        self.assertEqual(tiers.tier('SOMETHING_NEW'), 'review')

    def test_a_corrupt_policy_file_never_crashes_the_request(self):
        import backend.metric_tiers as module
        with mock.patch.object(module, 'SPEC', Path(os.devnull)/'nope.json'):
            module._cache = None
            try:
                self.assertTrue(module.surface('KIE'))
            finally:
                module._cache = None


if __name__ == '__main__':
    unittest.main()
