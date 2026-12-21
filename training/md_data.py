"""CPU-only data invariants for the small-scale Fitness-AQA MD reproduction."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import random

import numpy as np

POLICY = dict(version=2, seed=42, validation_fraction=.10, frames_per_half=16,
              minimum_frames=32, smoothing='median_5_edge_padding',
              minimum_amplitude_source_units=1., maximum_endpoint_gap=.35,
              minimum_half_motion_coverage=.60,
              trajectory_coordinates='source_signal_only_no_image_coordinate_assumption',
              minimum_half_efficiency=.55, minimum_turn_fraction=.15,
              maximum_turn_fraction=.85, minimum_ready_samples=1000,
              minimum_validation_samples=100, trajectory_frame_mismatch='reject',
              nonfinite_trajectory='reject', grouping='source_prefix_plus_exact_raw_SHA256',
              identity_and_reencoded_near_duplicates_proven=False)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def source_group(sample_id):
    return str(sample_id).split(':')[-1].rsplit('_', 1)[0]


def safe_member(name):
    path = PurePosixPath(name.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts or any(':' in p for p in path.parts):
        raise ValueError('Unsafe archive member: '+name)
    return path


class Groups:
    def __init__(self):
        self.parents = {}

    def find(self, value):
        parent = self.parents.setdefault(value, value)
        if parent != value:
            self.parents[value] = self.find(parent)
        return self.parents[value]

    def union(self, a, b):
        aa, bb = self.find(a), self.find(b)
        if aa != bb:
            self.parents[max(aa, bb)] = min(aa, bb)


def content_components(records, protected_groups):
    groups = Groups()
    hashes = {}
    for group in protected_groups:
        groups.find(group)
    for row in records:
        group = row['source_group']
        groups.find(group)
        if row.get('sha256'):
            previous = hashes.setdefault(row['sha256'], group)
            groups.union(group, previous)
    blocked = {groups.find(g) for g in protected_groups}
    return groups, blocked


def analyze_cycle(values, video_frames, height, policy=POLICY):
    try:
        y = np.asarray(values, dtype=float)
    except (ValueError, TypeError):
        return {'accepted': False, 'reason': 'nonnumeric_trajectory'}
    if y.ndim != 1:
        return {'accepted': False, 'reason': 'trajectory_not_1d'}
    if not np.isfinite(y).all():
        return {'accepted': False, 'reason': 'nonfinite_trajectory'}
    if len(y) != video_frames:
        return {'accepted': False, 'reason': 'trajectory_frame_mismatch',
                'trajectory_frames': len(y), 'video_frames': video_frames}
    if len(y) < policy['minimum_frames']:
        return {'accepted': False, 'reason': 'too_few_frames'}
    if height <= 0:
        return {'accepted': False, 'reason': 'invalid_video_dimensions'}
    padded = np.pad(y, (2, 2), mode='edge')
    smooth = np.median(np.stack([padded[k:k+len(y)] for k in range(5)]), axis=0)
    amplitude = float(np.ptp(smooth))
    # Source trajectories do not document a transform into the decoded image coordinates.
    if amplitude < policy['minimum_amplitude_source_units']:
        return {'accepted': False, 'reason': 'insufficient_vertical_excursion',
                'amplitude_pixels': amplitude}
    endpoints = (np.median(smooth[:5])+np.median(smooth[-5:]))/2
    deviations = np.abs(smooth-endpoints)
    turn = int(np.argmax(deviations))
    left, right = turn, turn
    while left > 0 and deviations[left-1] == deviations[turn]:
        left -= 1
    while right+1 < len(y) and deviations[right+1] == deviations[turn]:
        right += 1
    turn = (left+right)//2
    fraction = turn/(len(y)-1)
    if (turn+1 < policy['frames_per_half'] or len(y)-turn < policy['frames_per_half']
            or not policy['minimum_turn_fraction'] <= fraction <= policy['maximum_turn_fraction']):
        return {'accepted': False, 'reason': 'unbalanced_or_truncated_halves', 'turn_frame': turn}
    gap = float(abs(np.median(smooth[:5])-np.median(smooth[-5:]))/amplitude)
    efficiencies = [float(abs(part[-1]-part[0])/max(1e-9, np.abs(np.diff(part)).sum()))
                    for part in (smooth[:turn+1], smooth[turn:])]
    coverage = []
    for part in (smooth[:turn+1], smooth[turn:]):
        net = part[-1]-part[0]
        progress = (part-part[0])/net if abs(net) > 1e-9 else np.zeros(len(part))
        begin, end = np.flatnonzero(progress >= .05), np.flatnonzero(progress >= .95)
        coverage.append(float((end[0]-begin[0]+1)/len(part)) if len(begin) and len(end) else 0.)
    result = {'accepted': True, 'reason': 'accepted', 'turn_frame': turn,
              'turn_fraction': fraction, 'amplitude_pixels': amplitude,
              'endpoint_gap_ratio': gap, 'half_motion_coverages': coverage,
              'half_direction_efficiencies': efficiencies,
              'turn_type': 'trough' if smooth[turn] < endpoints else 'peak',
              'first_half_indices': np.rint(np.linspace(0, turn, policy['frames_per_half'])).astype(int).tolist(),
              'second_half_indices': np.rint(np.linspace(turn, len(y)-1, policy['frames_per_half'])).astype(int).tolist()}
    if gap > policy['maximum_endpoint_gap']:
        result.update(accepted=False, reason='incomplete_cycle_endpoints')
    elif min(efficiencies) < policy['minimum_half_efficiency']:
        result.update(accepted=False, reason='nonmonotonic_or_multiple_cycles')
    elif min(coverage) < policy['minimum_half_motion_coverage']:
        result.update(accepted=False, reason='half_dominated_by_static_endpoints')
    return result


def split_sources(rows, seed=42, validation_fraction=.10):
    groups = sorted({r['group'] for r in rows})
    if len(groups) < 2:
        raise ValueError('At least two independent source components are required')
    random.Random(seed).shuffle(groups)
    count = max(1, min(len(groups)-1, round(len(groups)*validation_fraction)))
    held = set(groups[:count])
    return [dict(r, partition='ssl_validation' if r['group'] in held else 'ssl_train') for r in rows]


def verify_dataset(root, check_hashes=True):
    root = Path(root).resolve()
    data = json.loads((root/'dataset.json').read_text(encoding='utf-8'))
    if data.get('protocol') != 'fitness_aqa_md_m0' or not data.get('visual_review_passed'):
        raise ValueError('Expected a visually reviewed M0 data bundle')
    if not data['samples']:
        raise ValueError('Empty SSL dataset')
    groups, hashes, ids = {}, {}, set()
    protected = set(data['protected_source_components'])
    for row in data['samples']:
        if any(k in row for k in ('label', 'label_name', 'intervals', 'original_intervals')):
            raise ValueError('Supervised error labels must not enter the SSL manifest')
        if row['id'] in ids or row['partition'] not in ('ssl_train', 'ssl_validation'):
            raise ValueError('Duplicate ID or invalid SSL partition')
        ids.add(row['id'])
        if row['group'] in protected:
            raise ValueError('Protected source entered SSL data')
        if groups.setdefault(row['group'], row['partition']) != row['partition']:
            raise ValueError('Source component crosses SSL partitions')
        if hashes.setdefault(row['sha256'], row['partition']) != row['partition']:
            raise ValueError('Identical content crosses SSL partitions')
        for key in ('video', 'trajectory'):
            path = (root/row[key]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('Missing file or path escapes M0 dataset')
            if check_hashes and sha256(path) != row['sha256' if key == 'video' else 'trajectory_sha256']:
                raise ValueError('File checksum mismatch: '+row['id'])
        for key in ('first_half_indices', 'second_half_indices'):
            indices = row[key]
            if len(indices) != 16 or len(set(indices)) != 16 or indices != sorted(indices) or not 0 <= indices[0] <= indices[-1] < row['frames']:
                raise ValueError('Invalid half-cycle sample indices')
        if row['first_half_indices'][-1] != row['turn_frame'] or row['second_half_indices'][0] != row['turn_frame']:
            raise ValueError('Half cycles do not meet at the frozen turn frame')
    counts = defaultdict(int)
    for row in data['samples']:
        counts[row['partition']] += 1
    return dict(videos=len(ids), partitions=dict(counts),
                known_source_and_exact_content_isolation=True,
                identity_and_reencoded_near_duplicates_proven=False,
                model_training_performed=False)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_dataset(args.data), ensure_ascii=False))
