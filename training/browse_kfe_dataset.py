"""Build an offline KFE video/label browser from existing train/valid exports."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import statistics
from urllib.parse import quote
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXPORT = Path('data/exports/easydl_squat_kfe_video_v1')
RAW = Path('data/raw/fitness_aqa/labeled')


def error_segments(intervals, start, end):
    """Intersect original-second labels with the export window; shift to clip time."""
    if not all(math.isfinite(x) for x in (start, end)) or end <= start:
        raise ValueError('Invalid clip window')
    merged = []
    for a, b in sorted(intervals):
        if not all(math.isfinite(x) for x in (a, b)) or a < 0 or b <= a:
            raise ValueError('Invalid source annotation interval')
        a, b = max(a, start), min(b, end)
        if a >= b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [[a-start, b-start] for a, b in merged]


def relative_url(path, directory):
    return quote(os.path.relpath(path, directory).replace(os.sep, '/'), safe='/')


def split_stats(rows):
    positive = [r for r in rows if r['label'] == 1]
    fractions = [r['coverage'] for r in positive]
    return {'total': len(rows), 'error': len(positive), 'noerror': len(rows)-len(positive),
            'majority_accuracy': max(len(positive), len(rows)-len(positive))/len(rows),
            'positive_coverage_median': statistics.median(fractions),
            'positive_under_quarter': sum(x < .25 for x in fractions),
            'positive_under_half': sum(x < .5 for x in fractions),
            'cropped': sum(r['cropped'] for r in rows),
            'duration_median': statistics.median(r['duration'] for r in rows),
            'duration_min': min(r['duration'] for r in rows),
            'duration_max': max(r['duration'] for r in rows)}


def build_data(root=ROOT, output=None):
    root = root.resolve()
    output = (output or root/'reports/kfe_dataset_browser').resolve()
    export = root/EXPORT
    source_labels = json.loads((root/RAW/'Squat/Labeled_Dataset/Labels/error_knees_forward.json').read_text(encoding='utf-8-sig'))
    with (export/'clip_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        manifest = list(csv.DictReader(stream))
    archives = {'train': '01_UPLOAD_KFE_TRAIN_JSON.zip', 'valid': '02_VALIDATION_KFE_DO_NOT_TRAIN_JSON.zip'}
    annotations = {}
    for split, filename in archives.items():
        with zipfile.ZipFile(export/filename) as bundle:
            names = bundle.namelist()
            for name in names:
                if name.endswith('.json'):
                    obj = json.loads(bundle.read(name))
                    if set(obj) != {'labels'} or len(obj['labels']) != 1 or set(obj['labels'][0]) != {'name'}:
                        raise ValueError('Unexpected annotation structure: '+name)
                    if str(Path(name).with_suffix('.mp4')) not in names:
                        raise ValueError('Video/JSON pair missing: '+name)
                    annotations[split, Path(name).stem] = obj
    rows = []
    for r in manifest:
        if r['split'] not in archives:
            raise ValueError('Browser accepts train/valid only; test videos are excluded')
        identifier = r['sample_id'].split(':')[-1]
        original = source_labels[identifier]
        if original != json.loads(r['intervals']):
            raise ValueError('Original time annotations differ: '+identifier)
        label = int(r['export_label'])
        expected = 'KFE_error' if label else 'KFE_noerror'
        upload = annotations[r['split'], identifier]
        if upload != {'labels': [{'name': expected}]} or int(bool(original)) != label or int(r['label']) != label:
            raise ValueError('Source/export/JSON labels differ: '+identifier)
        start, end = float(r['start']), float(r['end'])
        segments = error_segments(original, start, end)
        if bool(segments) != bool(label):
            raise ValueError('Positive source lost its error interval: '+identifier)
        media = export/Path(r['output_path'].replace('\\', '/'))
        source = root/RAW/Path(r['source_path'].replace('\\', '/'))
        if not media.is_file() or not source.is_file():
            raise FileNotFoundError('Missing train/valid media: '+identifier)
        duration = float(r['duration'])
        rows.append({'id': identifier, 'group': r['group_id'], 'split': r['split'], 'label': label,
                     'name': expected, 'duration': duration, 'sourceDuration': float(r['source_duration']),
                     'start': start, 'end': end, 'segments': segments, 'originalIntervals': original,
                     'coverage': sum(b-a for a, b in segments)/(end-start),
                     'cropped': r['cropped'].lower() == 'true', 'fps': float(r['fps']),
                     'width': None, 'bytes': int(r['bytes']),
                     'media': relative_url(media, output), 'source': relative_url(source, output),
                     'uploadJson': upload, 'sourceHash': r['source_sha256'], 'outputHash': r['output_sha256']})
    if len(rows) != len(annotations):
        raise ValueError('Manifest and archives contain different sample counts')
    parts = {split: [r for r in rows if r['split'] == split] for split in archives}
    overlaps = {field: len({r[field] for r in parts['train']} & {r[field] for r in parts['valid']})
                for field in ('group', 'sourceHash', 'outputHash')}
    if any(overlaps.values()):
        raise ValueError('Train/valid overlap: '+str(overlaps))
    stats = {split: split_stats(selected) for split, selected in parts.items()}
    stats['checks'] = {'source_labels_match': True, 'upload_json_matches': True,
                       'media_files_present': len(rows), 'train_valid_overlap': overlaps,
                       'test_videos_read': 0,
                       'source_group_is_not_person_identity': True}
    stats['coverage_bins'] = {split: [sum(a <= r['coverage'] < b for r in selected if r['label'])
                                    for a, b in [(0, .25), (.25, .5), (.5, .75), (.75, 1.000001)]]
                              for split, selected in parts.items()}
    stats['source_groups'] = {split: len(Counter(r['group'] for r in selected)) for split, selected in parts.items()}
    # Hashes were checked for overlap above; keep the browser payload small.
    for r in rows:
        del r['sourceHash'], r['outputHash'], r['width']
    rows.sort(key=lambda r: (r['split'] != 'train', not r['label'], r['id']))
    return {'rows': rows, 'stats': stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'reports/kfe_dataset_browser')
    args = parser.parse_args()
    output = args.output.resolve()
    data = build_data(output=output)
    output.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name('kfe_dataset_browser.html').read_text(encoding='utf-8')
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    assert template.count('__KFE_DATA__') == 1
    target = output/'index.html'
    target.write_text(template.replace('__KFE_DATA__', payload), encoding='utf-8')
    (output/'analysis.json').write_text(json.dumps(data['stats'], ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'html': str(target), 'samples': len(data['rows']), 'stats': data['stats']}, ensure_ascii=True))


if __name__ == '__main__':
    main()
