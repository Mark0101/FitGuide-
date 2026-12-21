import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'training'))
from md_data import (POLICY, analyze_cycle, content_components, safe_member, sha256,
                     source_group, split_sources, verify_dataset, write_json)
from prepare_md_m0 import decode_check, finalize, index_archive, save_source


class TestMDData(unittest.TestCase):
    def cycle(self):
        return np.r_[np.linspace(100, 240, 40), np.linspace(240, 100, 40)].tolist()

    def test_complete_halves_in_both_directions(self):
        for trajectory in (self.cycle(), [350-x for x in self.cycle()]):
            result = analyze_cycle(trajectory, 80, 480)
            self.assertTrue(result['accepted'], result)
            self.assertIn(result['turn_frame'], (39, 40))
            self.assertEqual(len(set(result['first_half_indices'])), 16)
            self.assertEqual(result['first_half_indices'][-1], result['second_half_indices'][0])
        self.assertNotEqual(analyze_cycle(self.cycle(), 80, 480)['turn_type'],
                            analyze_cycle([350-x for x in self.cycle()], 80, 480)['turn_type'])

    def test_bad_trajectories_are_rejected(self):
        cases = [(self.cycle(), 79, 'trajectory_frame_mismatch'),
                 ([float('nan')]*80, 80, 'nonfinite_trajectory'),
                 ([None]*80, 80, 'nonfinite_trajectory'),
                 ([100]*80, 80, 'insufficient_vertical_excursion'),
                 (list(np.linspace(100, 250, 80)), 80, 'unbalanced_or_truncated_halves'),
                 (self.cycle()[:20], 20, 'too_few_frames'),
                 ([-1]*80, 80, 'insufficient_vertical_excursion')]
        for values, frames, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(analyze_cycle(values, frames, 480)['reason'], expected)
        repeated = self.cycle()*3
        self.assertFalse(analyze_cycle(repeated, len(repeated), 480)['accepted'])

    def test_source_coordinates_are_not_assumed_to_be_video_pixels(self):
        shifted = [x+500 for x in self.cycle()]
        result = analyze_cycle(shifted, 80, 270)
        self.assertTrue(result['accepted'], result)
        self.assertEqual(result['turn_frame'], analyze_cycle(self.cycle(), 80, 480)['turn_frame'])

    def test_long_static_tail_is_rejected(self):
        values = self.cycle()+[100]*120
        result = analyze_cycle(values, len(values), 480)
        self.assertEqual(result['reason'], 'half_dominated_by_static_endpoints')

    def test_exact_content_bridges_are_blocked_transitively(self):
        records = [dict(source_group='protected', sha256='A'),
                   dict(source_group='alias', sha256='A'),
                   dict(source_group='alias', sha256='B'),
                   dict(source_group='otherwise_fit', sha256='B'),
                   dict(source_group='independent', sha256='C')]
        groups, blocked = content_components(records, {'protected'})
        self.assertIn(groups.find('otherwise_fit'), blocked)
        self.assertNotIn(groups.find('independent'), blocked)

    def test_source_split_is_deterministic(self):
        rows = [dict(id=f'{g}_{rep}', group=str(g)) for g in range(30) for rep in range(2)]
        a, b = split_sources(rows), split_sources(rows)
        self.assertEqual(a, b)
        parts = {}
        for row in a:
            self.assertEqual(parts.setdefault(row['group'], row['partition']), row['partition'])
        self.assertEqual(source_group('squat:123_4'), '123')

    def test_archive_members_are_safe_and_unique(self):
        for name in ('../a.mp4', '/a.mp4', 'C:/a.mp4', 'a\\..\\b.mp4'):
            with self.assertRaises(ValueError):
                safe_member(name)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as z:
            z.writestr('one/a.mp4', b'a')
            z.writestr('two/a.mp4', b'b')
        with zipfile.ZipFile(stream) as z, self.assertRaises(ValueError):
            index_archive(z, '.mp4')

    def test_real_decode_and_frozen_manifest_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root/'cycle.mp4'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 20, (64, 64))
            self.assertTrue(writer.isOpened())
            trajectory = [x/5 for x in self.cycle()]
            for y in trajectory:
                frame = np.zeros((64, 64, 3), np.uint8)
                cv2.line(frame, (5, round(y)), (59, round(y)), (255, 255, 255), 2)
                writer.write(frame)
            writer.release()
            write_json(root/'trajectory.json', trajectory)
            row = dict(id='synthetic', group='synthetic', video='cycle.mp4', trajectory='trajectory.json',
                       sha256=sha256(video), trajectory_sha256=sha256(root/'trajectory.json'))
            row = decode_check(row, root)
            self.assertTrue(row['accepted'], row)
            self.assertEqual(row['frames'], 80)
            row['partition'] = 'ssl_train'
            dataset = dict(protocol='fitness_aqa_md_m0', visual_review_passed=True,
                           protected_source_components=['heldout'], samples=[row])
            write_json(root/'dataset.json', dataset)
            self.assertEqual(verify_dataset(root)['videos'], 1)
            copied = copy.deepcopy(dataset)
            copied['samples'][0]['label'] = 1
            write_json(root/'dataset.json', copied)
            with self.assertRaisesRegex(ValueError, 'labels'):
                verify_dataset(root)
            write_json(root/'dataset.json', dataset)
            with video.open('ab') as f:
                f.write(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verify_dataset(root)

    def test_resume_checks_source_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'source.mp4'
            digest = save_source(path, b'original')
            self.assertEqual(save_source(path, b'original'), digest)
            with self.assertRaisesRegex(ValueError, 'differs'):
                save_source(path, b'changed')
            self.assertEqual(path.read_bytes(), b'original')

    def test_review_exclusion_is_applied_before_verified_packaging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output, report, export = root/'data', root/'reports', root/'export'
            output.mkdir(); report.mkdir()
            rows = []
            for number in range(3):
                name = str(number)
                (output/(name+'.mp4')).write_bytes(('packaging fixture '+name).encode())
                write_json(output/(name+'.json'), self.cycle())
                rows.append(dict(id=name, group=name, video=name+'.mp4', trajectory=name+'.json',
                                 sha256=sha256(output/(name+'.mp4')), trajectory_sha256=sha256(output/(name+'.json')),
                                 frames=80, duration=4., partition='ssl_validation' if number == 2 else 'ssl_train',
                                 **analyze_cycle(self.cycle(), 80, 480)))
            data = dict(protocol='fitness_aqa_md_m0', visual_review_passed=False,
                        protected_source_components=[], samples=rows)
            write_json(output/'dataset.json', data)
            audit = dict(technical_gate_met=True, required_visual_review_ids=['0', '1', '2'],
                         partitions={'ssl_train': 2, 'ssl_validation': 1}, excluded_by_reason={})
            write_json(report/'audit.json', audit)
            write_json(report/'excluded.json', [])
            write_json(report/'all_source_hashes.json', [])
            review = dict(dataset_sha256='wrong', passed=True, reviewed_ids=['0', '1', '2'], notes='Synthetic packaging test',
                          rejections=[dict(id='0', reason='Synthetic visual exclusion')])
            review_path = root/'review.json'
            write_json(review_path, review)
            with self.assertRaisesRegex(ValueError, 'Visual review'):
                finalize(review_path, output, report, export)
            review['dataset_sha256'] = sha256(output/'dataset.json')
            write_json(review_path, review)
            with patch.dict(POLICY, minimum_ready_samples=1, minimum_validation_samples=1):
                result = finalize(review_path, output, report, export)
            self.assertEqual(result['verification']['videos'], 2)
            with zipfile.ZipFile(result['archive']) as z:
                self.assertNotIn('0.mp4', z.namelist())
                self.assertIn('1.mp4', z.namelist())
            self.assertTrue(verify_dataset(output)['known_source_and_exact_content_isolation'])


if __name__ == '__main__':
    unittest.main()
