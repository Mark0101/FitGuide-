"""Extract versioned, resumable MediaPipe features in worker processes."""
from __future__ import annotations
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .fitness_aqa import load_manifest, EXERCISE_ERRORS
from .pose_features import (cache_name, extract_pose, build_sequence, summarize,
                            SEQUENCE_NAMES, task_coverage)

_POSES = {}
VERSION = 2


def extract_one(job):
    sample_id, exercise, source, source_type, cache_dir, target_length, max_frames, skip = job
    destination = Path(cache_dir)/cache_name(sample_id)
    signature = {'version': VERSION, 'target_length': target_length, 'max_frames': max_frames,
                 'source': str(source.resolve()), 'size': source.stat().st_size,
                 'mtime_ns': source.stat().st_mtime_ns}
    started = time.monotonic()
    try:
        if skip and destination.exists():
            with np.load(destination, allow_pickle=False) as saved:
                if 'signature' in saved and str(saved['signature']) == json.dumps(signature, sort_keys=True):
                    return {'sample_id': sample_id, 'status': 'cached', 'seconds': 0}
        import mediapipe as mp
        static = source_type != 'video'
        if static not in _POSES:
            _POSES[static] = mp.solutions.pose.Pose(static_image_mode=static, model_complexity=1,
                min_detection_confidence=.5, min_tracking_confidence=.5)
        raw = extract_pose(source, source_type, max_frames, _POSES[static])
        qualities = {error: task_coverage(raw['visibility'], error) for error in EXERCISE_ERRORS[exercise]}
        sequence_raw = raw if len(raw['positions']) > 1 else {
            key: np.repeat(value, 2, axis=0) for key, value in raw.items()}
        sequence, coverage = build_sequence(sequence_raw, target_length)
        summary, names = summarize(sequence)
        temporary = destination.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, sequence=sequence, summary=summary, coverage=coverage,
            sequence_names=SEQUENCE_NAMES, summary_names=names,
            raw_positions=raw['positions'], raw_visibility=raw['visibility'],
            quality_codes=list(qualities), quality_values=list(qualities.values()),
            signature=json.dumps(signature, sort_keys=True))
        temporary.replace(destination)
        return {'sample_id': sample_id, 'status': 'ok', 'coverage': coverage,
                'seconds': time.monotonic()-started}
    except Exception as exc:
        return {'sample_id': sample_id, 'status': 'failed', 'error': str(exc),
                'seconds': time.monotonic()-started}


def run(manifest, data_root, cache_dir, target_length=32, max_frames=96,
        skip_existing=True, allow_failures=False, workers=4):
    df = load_manifest(manifest, data_root=data_root, check_paths=True)
    samples = df.drop_duplicates('sample_id').sort_values('sample_id')
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(r.sample_id, r.exercise, Path(data_root)/r.source_path, r.source_type,
             cache_dir, target_length, max_frames, skip_existing) for r in samples.itertuples()]
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        with (cache_dir/'progress.jsonl').open('w', encoding='utf-8') as progress:
            for result in pool.map(extract_one, jobs, chunksize=1):
                results.append(result)
                progress.write(json.dumps(result, ensure_ascii=False)+'\n')
                progress.flush()
                if len(results) % 100 == 0 or result['status'] == 'failed':
                    print(f"[{len(results)}/{len(jobs)}] {result['sample_id']}: {result['status']}", flush=True)
    failures = [r for r in results if r['status'] == 'failed']
    pd.DataFrame(failures, columns=['sample_id','status','error','seconds']).to_csv(
        cache_dir/'errors.csv', index=False, encoding='utf-8-sig')
    metadata = {'samples_requested': len(jobs), 'completed': len(jobs)-len(failures),
                'failed': len(failures), 'target_length': target_length, 'max_frames': max_frames,
                'version': VERSION, 'workers': workers, 'seconds': time.monotonic()-started}
    (cache_dir/'extraction_report.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata), flush=True)
    if failures and not allow_failures:
        raise RuntimeError(f"{len(failures)} samples failed; see errors.csv")
    return metadata


def main():
    parser = argparse.ArgumentParser(description='Fitness-AQA MediaPipe features')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--target-length', type=int, default=32)
    parser.add_argument('--max-frames', type=int, default=96)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--allow-failures', action='store_true')
    args = parser.parse_args()
    run(args.manifest, args.data_root, args.cache_dir, args.target_length, args.max_frames,
        not args.overwrite, args.allow_failures, args.workers)

if __name__ == '__main__':
    main()
