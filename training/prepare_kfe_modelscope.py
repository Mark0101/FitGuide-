"""Build a private, self-contained KFE training bundle from verified train/valid exports."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile

from sklearn.model_selection import GroupShuffleSplit

PROJECT = Path(__file__).resolve().parents[1]


def prepare_samples(source):
    source = Path(source).resolve()
    with (source/'clip_manifest.csv').open(encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows or any(r['error_code'] != 'KFE' or r['split'] not in ('train', 'valid') for r in rows):
        raise ValueError('Only KFE official train/valid export rows are allowed')
    train = [r for r in rows if r['split'] == 'train']
    ids = list(range(len(train)))
    groups = [r['group_id'] for r in train]
    fit, hold = next(GroupShuffleSplit(n_splits=1, test_size=.30, random_state=42).split(ids, groups=groups))
    dev, cal = next(GroupShuffleSplit(n_splits=1, test_size=.50, random_state=43).split(hold, groups=[groups[i] for i in hold]))
    assignments = {train[int(i)]['sample_id']: 'fit' for i in fit}
    assignments.update({train[int(hold[i])]['sample_id']: 'development' for i in dev})
    assignments.update({train[int(hold[i])]['sample_id']: 'calibration' for i in cal})
    samples, seen, group_parts, hash_parts = [], set(), {}, {}
    for row in rows:
        sample_id = row['sample_id']
        partition = assignments[sample_id] if row['split'] == 'train' else 'external_validation'
        label = int(row['export_label'])
        if sample_id in seen or label not in (0, 1) or label != int(row['label']):
            raise ValueError('Duplicate IDs or inconsistent labels')
        seen.add(sample_id)
        if group_parts.setdefault(row['group_id'], partition) != partition:
            raise ValueError('Source group crosses partitions')
        if hash_parts.setdefault(row['output_sha256'], partition) != partition:
            raise ValueError('Duplicate content crosses partitions')
        if row['group_id'] != sample_id.rsplit('_', 1)[0]:
            raise ValueError('Source group must match the original video prefix')
        # Source intervals use original-video seconds; exported videos start at row.start.
        start, end = float(row['start']), float(row['end'])
        duration = float(row['duration'])
        intervals = []
        for a, b in ast.literal_eval(row['intervals']):
            if not 0 <= a < b:
                raise ValueError('Invalid source interval')
            left, right = max(start, a), min(end, b)
            if right > left:
                intervals.append([round(max(0., left-start), 6), round(min(duration, right-start), 6)])
        if bool(intervals) != bool(label):
            raise ValueError('Exported interval and clip label disagree')
        relative = Path(row['output_path'].replace('\\', '/'))
        path = (source/relative).resolve()
        if not path.is_relative_to(source) or not path.is_file():
            raise ValueError('Export video missing or outside source directory')
        with path.open('rb') as file:
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.read(1024*1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != row['output_sha256']:
            raise ValueError('Export checksum mismatch: '+sample_id)
        samples.append({'id': sample_id, 'group': row['group_id'], 'partition': partition,
                        'label': label, 'label_name': 'KFE_error' if label else 'KFE_noerror',
                        'path': 'videos/'+path.name, 'duration': duration, 'fps': float(row['fps']),
                        'intervals': intervals, 'sha256': row['output_sha256'],
                        'export_start_in_original': start, 'export_end_in_original': end,
                        'original_intervals': ast.literal_eval(row['intervals']), '_source': str(path)})
    for partition in ('fit', 'development', 'calibration', 'external_validation'):
        if {r['label'] for r in samples if r['partition'] == partition} != {0, 1}:
            raise ValueError('Both classes required in '+partition)
    if len({r['path'] for r in samples}) != len(samples):
        raise ValueError('Duplicate exported filenames')
    return samples


def build(source, output):
    output = Path(output)
    archive = output/'KFE_ModelScope_v1.zip'
    notebook = output/'KFE_ModelScope.ipynb'
    if archive.exists() or notebook.exists():
        raise ValueError('Bundle already exists; use a new output directory')
    samples = prepare_samples(source)
    output.mkdir(parents=True, exist_ok=True)
    counts = {p: dict(Counter(r['label_name'] for r in samples if r['partition'] == p))
              for p in ('fit', 'development', 'calibration', 'external_validation')}
    data = {'task': 'KFE', 'format_version': 1, 'seed': 42, 'counts': counts,
            'formal_test_included': False,
            'split_policy': 'Official train -> fit/development/calibration by original source; official valid -> external_validation',
            'samples': [{k: v for k, v in r.items() if k != '_source'} for r in samples]}
    temporary = archive.with_suffix('.partial.zip')
    if temporary.exists():
        raise ValueError('An unfinished bundle exists; inspect it before retrying')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED) as z:
        z.writestr('dataset.json', json.dumps(data, ensure_ascii=False, indent=2))
        z.write(PROJECT/'training/train_kfe_video.py', 'train_kfe_video.py')
        z.write(PROJECT/'training/requirements_kfe_video.txt', 'requirements.txt')
        z.write(PROJECT/'docs/魔搭KFE训练.md', 'README.md')
        for index, row in enumerate(samples, 1):
            z.write(row['_source'], row['path'])
            if index % 250 == 0:
                print('Packaged', index, '/', len(samples), flush=True)
    with zipfile.ZipFile(temporary) as z:
        if z.testzip() is not None or len(z.namelist()) != len(samples)+4:
            raise ValueError('Bundle CRC or file-count check failed')
    temporary.replace(archive)
    notebook.write_bytes((PROJECT/'training/KFE_ModelScope.ipynb').read_bytes())
    with archive.open('rb') as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024*1024), b''):
            digest.update(chunk)
    report = {'archive': str(archive), 'bytes': archive.stat().st_size,
              'sha256': digest.hexdigest(), 'videos': len(samples), 'counts': counts,
              'formal_test_included': False, 'uploaded': False, 'trained': False}
    (output/'bundle_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=PROJECT/'data/exports/easydl_squat_kfe_video_v1')
    parser.add_argument('--output', type=Path, default=PROJECT/'data/exports/modelscope_kfe_v1')
    args = parser.parse_args()
    build(args.source, args.output)


if __name__ == '__main__':
    main()
