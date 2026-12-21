"""M0 only: isolate raw squat sources, audit bar trajectories, and package reviewed cycles."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import stat
import zipfile

import cv2
import numpy as np

from md_data import (POLICY, analyze_cycle, content_components, safe_member,
                     sha256, source_group, split_sources, verify_dataset, write_json)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/processed/md_m0'
REPORT = ROOT/'reports/kfe_md_m0'
EXPORT = ROOT/'data/exports/kfe_md_m0'


def index_archive(archive, suffix):
    result = {}
    for info in archive.infolist():
        path = safe_member(info.filename)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError('Symlink in source archive')
        if not info.is_dir() and path.suffix.lower() == suffix:
            if path.stem in result:
                raise ValueError('Duplicate sample ID: '+path.stem)
            result[path.stem] = info
    return result


def frozen_references():
    bundle = ROOT/'data/exports/pai_kfe_v2/KFE_PAI_v2.zip'
    with zipfile.ZipFile(bundle) as z:
        raw = z.read('dataset.json')
    dataset = json.loads(raw)
    originals = {r['id']: r for r in dataset['samples'] if not r.get('augmentation')}
    manifest = ROOT/'data/processed/fitness_aqa_manifest.csv'
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['error_code'] == 'KFE']
    references = []
    for row in rows:
        previous = originals.get(row['sample_id'])
        partition = 'official_test' if row['split'] == 'test' else (previous['partition'] if previous else 'excluded_train')
        if previous is None and row['split'] == 'valid':
            raise ValueError('Frozen validation record missing')
        path = (ROOT/'data/raw/fitness_aqa/labeled'/safe_member(row['source_path'])).resolve()
        if not path.is_relative_to((ROOT/'data/raw/fitness_aqa/labeled').resolve()):
            raise ValueError('Reference path escaped labeled data')
        references.append(dict(id=row['sample_id'].split(':')[-1], source_group=source_group(row['sample_id']),
                               partition=partition, path=str(path)))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row, digest in zip(references, pool.map(lambda r: sha256(r['path']), references)):
            row['sha256'] = digest
    partitions = {}
    for row in references:
        group, part = row['source_group'], row['partition']
        if part != 'excluded_train' and partitions.setdefault(group, part) != part:
            raise ValueError('Frozen source IDs already overlap: '+group)
    provenance = dict(frozen_dataset_sha256=hashlib.sha256(raw).hexdigest(),
                      official_manifest_sha256=sha256(manifest),
                      reference_counts=dict(Counter(r['partition'] for r in references)))
    return references, provenance


def decode_check(row, output):
    capture = cv2.VideoCapture(str(output/row['video']))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames, width, height = 0, 0, 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if frames and (width, height) != (w, h):
                return dict(row, accepted=False, reason='variable_frame_dimensions')
            height, width = h, w
            frames += 1
    finally:
        capture.release()
    if not frames or not np.isfinite(fps) or fps <= 0:
        return dict(row, accepted=False, reason='video_decode_failed')
    values = json.loads((output/row['trajectory']).read_text(encoding='utf-8'))
    result = analyze_cycle(values, frames, height)
    return dict(row, fps=fps, frames=frames, width=width, height=height,
                duration=frames/fps, **result)


def review_ids(rows):
    """Deterministic coverage of turn direction, duration and boundary cases; no KFE labels."""
    chosen = {}
    for direction in sorted({r['turn_type'] for r in rows}):
        items = sorted([r for r in rows if r['turn_type'] == direction], key=lambda r: r['frames'])
        for i in (0, len(items)//2, len(items)-1):
            chosen[items[i]['id']] = items[i]
    for key in ('endpoint_gap_ratio', 'turn_fraction'):
        items = sorted(rows, key=lambda r: r[key])
        chosen[items[0]['id']] = items[0]
        chosen[items[-1]['id']] = items[-1]
    if rows[0].get('half_motion_coverages'):
        borderline = min(rows, key=lambda r: min(r['half_motion_coverages']))
        chosen[borderline['id']] = borderline
    return list(chosen.values())


def previews(rows, output, report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    target = report/'previews'
    target.mkdir(exist_ok=True)
    chosen = review_ids(rows)
    for row in chosen:
        trajectory = json.loads((output/row['trajectory']).read_text(encoding='utf-8'))
        first, second = row['first_half_indices'], row['second_half_indices'][::-1]
        wanted = [indices[k] for indices in (first, second) for k in (0, 4, 8, 12, 15)]
        cap = cv2.VideoCapture(str(output/row['video']))
        try:
            images = {}
            for number in sorted(set(wanted)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, number)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError('Preview decode failed: '+row['id'])
                images[number] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        finally:
            cap.release()
        fig = plt.figure(figsize=(14, 8))
        grid = fig.add_gridspec(3, 5, height_ratios=(1, 1, .65))
        for j, indices in enumerate((first, second)):
            for k, offset in enumerate((0, 4, 8, 12, 15)):
                index = indices[offset]
                ax = fig.add_subplot(grid[j, k])
                ax.imshow(images[index])
                ax.axis('off')
                ax.set_title(('A chronological' if j == 0 else 'N REVERSED')+f' / frame {index}', fontsize=9)
        ax = fig.add_subplot(grid[2, :])
        ax.plot(trajectory, linewidth=1)
        ax.axvline(row['turn_frame'], color='red', label='frozen split')
        ax.scatter(first, np.asarray(trajectory)[first], s=12, label='first half')
        ax.scatter(second, np.asarray(trajectory)[second], s=12, label='second half')
        ax.set(xlabel='Video frame', ylabel='Raw vertical signal (source units)')
        ax.legend(fontsize=8, loc='best')
        fig.suptitle(f"{row['id']} | {row['turn_type']} | {row['frames']} frames | "
                     f"endpoint gap {row['endpoint_gap_ratio']:.3f} | efficiencies {row['half_direction_efficiencies']}", fontsize=10)
        fig.tight_layout()
        fig.savefig(target/(row['id']+'.jpg'), dpi=100)
        plt.close(fig)
    return [r['id'] for r in chosen]


def write_report(audit, dataset, report, output):
    removed = set(audit.get('manual_visual_excluded_ids', []))
    reasons = {'protected_source_or_exact_content': '与保护来源重叠', 'duplicate_ssl_content': '预训练内容完全重复',
               'half_dominated_by_static_endpoints': '半周期静止画面过多（信号规则）', 'nonfinite_trajectory': '轨迹含非有限值',
               'nonmonotonic_or_multiple_cycles': '往返不稳定或多周期', 'incomplete_cycle_endpoints': '首尾不完整',
               'too_few_frames': '帧数不足', 'unbalanced_or_truncated_halves': '半周期过短或严重失衡',
               'manual_visual_rejection': '视觉复核排除'}
    exclusions = ''.join(f'<tr><td>{html.escape(reasons.get(k,k))}</td><td>{v}</td></tr>'
                         for k,v in audit.get('excluded_by_reason',{}).items())
    integrity_note = ''
    if (report/'downstream_integrity.json').exists():
        integrity_note = '<p>另发现 valid 与 test 有一对完全相同的原视频；MD 已隔离这两个来源。后续正式测试需剔除重复项，明细见 <a href="downstream_integrity.json">下游数据完整性记录</a>。</p>'
    images = ''.join(f'<details><summary>{html.escape(i)}{"（人工排除，不进入训练）" if i in removed else ""}</summary><img loading="lazy" src="previews/{i}.jpg"></details>'
                     for i in audit['required_visual_review_ids'])
    table = []
    for row in dataset['samples']:
        video = (output/row['video']).resolve().as_uri()
        table.append(f'<tr><td>{row["id"]}</td><td>{row["partition"]}</td><td>{row["group"]}</td>'
                     f'<td>{row["duration"]:.2f}</td><td>{row["turn_frame"]}</td>'
                     f'<td><a href="{video}" target="_blank">播放原视频</a></td></tr>')
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>FitGuide M0 数据审计</title>
<style>body{{font:16px/1.65 system-ui;max-width:1150px;margin:30px auto;padding:0 20px}}pre{{white-space:pre-wrap;background:#f2f4f6;padding:18px}}img{{width:100%}}td,th{{padding:5px 12px;border-bottom:1px solid #ddd;text-align:left}}details{{margin:12px 0}}input{{padding:10px;width:350px}}</style>
<h1>M0：运动解耦预训练数据审计</h1><p>这些视频用于学习局部运动特征，不附带 KFE error/noerror 标签。没有执行 MD 或 KFE 训练。</p>
<h2>本次结果</h2><p>原始未标注视频 <b>{audit.get('original_unlabeled_videos',0)}</b> 段；最终接受 <b>{len(dataset['samples'])}</b> 段。SSL 训练 <b>{audit.get('partitions',{}).get('ssl_train',0)}</b> 段，SSL 监控 <b>{audit.get('partitions',{}).get('ssl_validation',0)}</b> 段。</p>
<p>代表性预览复核：{'已完成（不是逐段人工检查）' if audit.get('visual_review_passed') else '待完成'}。<b>这不是模型准确率或召回率的验收结果。</b></p>
<table><thead><tr><th>排除原因</th><th>段数</th></tr></thead><tbody>{exclusions}</tbody></table>{integrity_note}
<p>已隔离 KFE 开发、校准、valid、test 的已知来源和完全相同内容；尚不能证明不同 ID 的同一个人、转码近重复完全隔离。test 仅计算文件哈希，没有解码或预测。</p>
<details><summary>完整审计记录（技术细节）</summary><pre>{html.escape(json.dumps(audit,ensure_ascii=False,indent=2))}</pre></details>
<h2>两半周期预览</h2><p>上排为第一半周期，下一排将第二半周期倒序展示以对齐整体运动方向。红线为分割点。正式 MD 训练还需随机反转选择和正样本增强。</p>{images}
<h2>接受的视频清单</h2><input id="query" placeholder="搜索视频 ID / 来源 / SSL 划分" oninput="for(const r of document.querySelectorAll('tbody tr'))r.hidden=!r.textContent.includes(this.value)">
<table><thead><tr><th>ID</th><th>划分</th><th>来源组件</th><th>秒</th><th>转折帧</th><th>视频</th></tr></thead><tbody>{''.join(table)}</tbody></table></html>'''
    (report/'index.html').write_text(body, encoding='utf-8')


def save_source(path, content):
    digest = hashlib.sha256(content).hexdigest()
    if path.exists():
        if sha256(path) != digest:
            raise ValueError('Existing staging file differs from source: '+str(path))
    else:
        path.write_bytes(content)
    return digest


def prepare(output=DATA, report=REPORT, resume_staging=False):
    output, report = Path(output).resolve(), Path(report).resolve()
    if (output.exists() or report.exists()) and not resume_staging:
        raise ValueError('M0 output already exists; preserve it and choose fresh directories')
    if (output/'dataset.json').exists() or (report/'audit.json').exists():
        raise ValueError('An audit already completed; refusing to overwrite')
    references, provenance = frozen_references()
    protected = {r['source_group'] for r in references if r['partition'] not in ('fit', 'excluded_train')}
    fit_ids = {r['id'] for r in references if r['partition'] == 'fit'}
    archives = ROOT/'data/raw/fitness_aqa/archives'
    trajectory_outer = archives/'Squat-20261120T103008Z-1-001.zip'
    video_outer = archives/'Squat-20261120T103008Z-1-002.zip'
    provenance.update(trajectory_archive_sha256=sha256(trajectory_outer), video_archive_sha256=sha256(video_outer))
    with zipfile.ZipFile(trajectory_outer) as z:
        trajectory_bytes = z.read('Squat/Unlabeled_Dataset/bar_trajectories_raw.zip')
    output.mkdir(parents=True, exist_ok=resume_staging)
    report.mkdir(parents=True, exist_ok=resume_staging)
    (output/'videos').mkdir(exist_ok=resume_staging)
    (output/'trajectories').mkdir(exist_ok=resume_staging)
    raw_rows = []
    with zipfile.ZipFile(io.BytesIO(trajectory_bytes)) as tz, zipfile.ZipFile(video_outer) as outer:
        trajectories = index_archive(tz, '.json')
        with outer.open('Squat/Unlabeled_Dataset/videos.zip') as stream, zipfile.ZipFile(stream) as vz:
            videos = index_archive(vz, '.mp4')
            if videos.keys() != trajectories.keys():
                raise ValueError('Video/trajectory IDs are not one-to-one')
            for index, (sample_id, info) in enumerate(sorted(videos.items(), key=lambda pair: pair[1].header_offset), 1):
                group = source_group(sample_id)
                media = vz.read(info)
                row = dict(id=sample_id, source_group=group, sha256=hashlib.sha256(media).hexdigest(),
                           video='videos/'+sample_id+'.mp4', trajectory='trajectories/'+sample_id+'.json')
                if group not in protected:
                    save_source(output/row['video'], media)
                    trajectory = tz.read(trajectories[sample_id])
                    row['trajectory_sha256'] = save_source(output/row['trajectory'], trajectory)
                raw_rows.append(row)
                if index % 1000 == 0:
                    print(json.dumps(dict(stage='source_hash_and_extract', processed=index, total=len(videos))), flush=True)
    groups, blocked = content_components(references+raw_rows, protected)
    rejected, eligible, used_hashes = [], [], set()
    for row in sorted(raw_rows, key=lambda r: r['id']):
        row['group'] = groups.find(row['source_group'])
        if row['group'] in blocked:
            rejected.append(dict(row, reason='protected_source_or_exact_content'))
        elif row['sha256'] in used_hashes:
            rejected.append(dict(row, reason='duplicate_ssl_content'))
        else:
            used_hashes.add(row['sha256'])
            eligible.append(row)
    print(json.dumps(dict(stage='decode_eligible_only', videos=len(eligible), protected_decoded=0)), flush=True)
    accepted = []
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, row in enumerate(pool.map(lambda r: decode_check(r, output), eligible), 1):
            (accepted if row['accepted'] else rejected).append(row)
            if index % 500 == 0:
                print(json.dumps(dict(stage='decode_and_cycle_audit', processed=index, total=len(eligible), accepted=len(accepted))), flush=True)
    if len(accepted) < 2:
        raise ValueError('Insufficient complete cycles; inspect staged data')
    samples = split_sources(accepted, POLICY['seed'], POLICY['validation_fraction'])
    excluded_fit = [r['id'] for r in references if r['partition'] == 'fit' and groups.find(r['source_group']) in blocked]
    dataset = dict(protocol='fitness_aqa_md_m0', policy=POLICY, visual_review_passed=False,
                   provenance=provenance, protected_source_components=sorted(blocked),
                   samples=samples)
    write_json(output/'dataset.json', dataset)
    write_json(report/'all_source_hashes.json', [dict(r, path=None) for r in references]+raw_rows)
    write_json(report/'excluded.json', rejected)
    with (report/'accepted.csv').open('w', encoding='utf-8-sig', newline='') as f:
        columns = ['id', 'source_group', 'group', 'partition', 'frames', 'fps', 'duration', 'turn_frame',
                   'turn_type', 'endpoint_gap_ratio', 'half_direction_efficiencies', 'sha256']
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(samples)
    visual_ids = previews(samples, output, report)
    counts = dict(Counter(r['partition'] for r in samples))
    audit = dict(protocol='fitness_aqa_md_m0', policy=POLICY, original_unlabeled_videos=len(raw_rows),
                 excluded_by_reason=dict(Counter(r['reason'] for r in rejected)), accepted_videos=len(samples),
                 partitions=counts, source_components=len({r['group'] for r in samples}),
                 fit_id_overlaps_allowed=sum(r['id'] in fit_ids for r in samples),
                 protected_source_components=len(blocked), protected_videos_decoded=0,
                 protected_and_official_test_read_for_hash_only=True,
                 supervised_fit_exclusions=excluded_fit, supervised_error_labels_used=False,
                 known_source_and_exact_content_isolation=True,
                 identity_and_reencoded_near_duplicates_proven=False,
                 required_visual_review_ids=visual_ids, visual_review_passed=False,
                 technical_gate_met=(len(samples) >= POLICY['minimum_ready_samples'] and counts.get('ssl_validation', 0) >= POLICY['minimum_validation_samples']),
                 model_training_performed=False, provenance=provenance)
    write_json(report/'audit.json', audit)
    write_report(audit, dataset, report, output)
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return audit


def finalize(review_path, output=DATA, report=REPORT, export=EXPORT):
    output, report, export = Path(output).resolve(), Path(report).resolve(), Path(export).resolve()
    review = json.loads(Path(review_path).read_text(encoding='utf-8'))
    audit = json.loads((report/'audit.json').read_text(encoding='utf-8'))
    dataset_path = output/'dataset.json'
    dataset = json.loads(dataset_path.read_text(encoding='utf-8'))
    if not audit['technical_gate_met']:
        raise ValueError('Technical minimum sample gate was not met')
    if (review['dataset_sha256'] != sha256(dataset_path) or not review['passed']
            or set(review['reviewed_ids']) != set(audit['required_visual_review_ids'])
            or not review.get('notes')):
        raise ValueError('Visual review does not cover this frozen manifest')
    if export.exists():
        raise ValueError('Export already exists; refusing to overwrite')
    with (report/'dataset_before_visual.json').open('xb') as stream:
        stream.write(dataset_path.read_bytes())
    removals = review.get('rejections', [])
    if removals:
        samples = {r['id']: r for r in dataset['samples']}
        if any(r['id'] not in samples or r['id'] not in review['reviewed_ids'] or not r.get('reason') for r in removals):
            raise ValueError('Visual rejection must identify a reviewed sample and a reason')
        bad_groups = {samples[r['id']]['group'] for r in removals}
        rejected = [dict(r, accepted=False, reason='manual_visual_rejection') for r in dataset['samples'] if r['group'] in bad_groups]
        dataset['samples'] = [r for r in dataset['samples'] if r['group'] not in bad_groups]
        exclusions = json.loads((report/'excluded.json').read_text(encoding='utf-8'))
        write_json(report/'excluded.json', exclusions+rejected)
        audit.update(manual_visual_excluded_ids=[r['id'] for r in rejected],
                     accepted_videos=len(dataset['samples']),
                     source_components=len({r['group'] for r in dataset['samples']}),
                     partitions=dict(Counter(r['partition'] for r in dataset['samples'])))
        audit['excluded_by_reason']['manual_visual_rejection'] = len(rejected)
        fit_ids = {r['id'] for r in json.loads((report/'all_source_hashes.json').read_text(encoding='utf-8')) if r.get('partition') == 'fit'}
        audit['fit_id_overlaps_allowed'] = sum(r['id'] in fit_ids for r in dataset['samples'])
        with (report/'accepted.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            fields = ['id', 'source_group', 'group', 'partition', 'frames', 'fps', 'duration', 'turn_frame',
                      'turn_type', 'endpoint_gap_ratio', 'half_motion_coverages', 'sha256']
            writer = csv.DictWriter(stream, fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(dataset['samples'])
    if (len(dataset['samples']) < POLICY['minimum_ready_samples'] or audit['partitions'].get('ssl_validation', 0) < POLICY['minimum_validation_samples']):
        raise ValueError('Visual exclusions reduced data below the technical gate')
    dataset.update(visual_review_passed=True, visual_review=review)
    write_json(dataset_path, dataset)
    verification = verify_dataset(output)
    audit.update(visual_review_passed=True, verification=verification)
    write_json(report/'audit.json', audit)
    write_report(audit, dataset, report, output)
    export.mkdir(parents=True)
    archive = export/'KFE_MD_M0_Data.zip'
    with zipfile.ZipFile(archive.with_suffix('.partial.zip'), 'w', compression=zipfile.ZIP_STORED) as z:
        z.write(dataset_path, 'dataset.json')
        z.write(ROOT/'training/md_data.py', 'md_data.py')
        z.write(ROOT/'docs/MD_M0数据审计.md', 'README.md')
        z.write(report/'audit.json', 'audit.json')
        for row in dataset['samples']:
            for key in ('video', 'trajectory'):
                z.write(output/row[key], row[key])
    temporary = archive.with_suffix('.partial.zip')
    with zipfile.ZipFile(temporary) as z:
        if z.testzip() is not None or len(z.namelist()) != len(dataset['samples'])*2+4:
            raise ValueError('Bundle CRC or file count failed')
    temporary.replace(archive)
    result = dict(archive=str(archive), bytes=archive.stat().st_size, sha256=sha256(archive),
                  ready_for_md_training=True, uploaded=False, trained=False, verification=verification)
    write_json(export/'bundle_audit.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def recheck_draft(output=DATA, report=REPORT):
    """Recheck trajectory rules using full-decode metadata, after verifying identical file bytes."""
    output, report = Path(output).resolve(), Path(report).resolve()
    dataset = json.loads((output/'dataset.json').read_text(encoding='utf-8'))
    audit = json.loads((report/'audit.json').read_text(encoding='utf-8'))
    excluded = json.loads((report/'excluded.json').read_text(encoding='utf-8'))
    if dataset['visual_review_passed'] or dataset['policy'] == POLICY:
        raise ValueError('Only an unreviewed draft with a changed cycle policy may be rechecked')
    for source in (output/'dataset.json', report/'audit.json', report/'excluded.json'):
        backup = report/(source.stem+f'_policy{dataset["policy"]["version"]}.json')
        with backup.open('xb') as stream:
            stream.write(source.read_bytes())
    blocked = [r for r in excluded if r['reason'] in ('protected_source_or_exact_content', 'duplicate_ssl_content')]
    candidates = dataset['samples']+[r for r in excluded if r['reason'] not in ('protected_source_or_exact_content', 'duplicate_ssl_content')]
    accepted, rejected = [], blocked[:]
    for row in sorted(candidates, key=lambda r: r['id']):
        for key in ('video', 'trajectory'):
            if sha256(output/row[key]) != row['sha256' if key == 'video' else 'trajectory_sha256']:
                raise ValueError('Cached decode no longer matches file bytes: '+row['id'])
        if row.get('frames') is None:
            checked = decode_check(row, output)
        else:
            values = json.loads((output/row['trajectory']).read_text(encoding='utf-8'))
            checked = dict(row, **analyze_cycle(values, row['frames'], row['height']))
        checked.pop('amplitude_height_ratio', None)
        (accepted if checked['accepted'] else rejected).append(checked)
    samples = split_sources(accepted, POLICY['seed'], POLICY['validation_fraction'])
    dataset.update(policy=POLICY, samples=samples)
    write_json(output/'dataset.json', dataset)
    write_json(report/'excluded.json', rejected)
    with (report/'accepted.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ['id', 'source_group', 'group', 'partition', 'frames', 'fps', 'duration', 'turn_frame',
                  'turn_type', 'endpoint_gap_ratio', 'half_motion_coverages', 'sha256']
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(samples)
    visual_ids = previews(samples, output, report)
    counts = dict(Counter(r['partition'] for r in samples))
    fit_ids = {r['id'] for r in json.loads((report/'all_source_hashes.json').read_text(encoding='utf-8')) if r.get('partition') == 'fit'}
    audit.update(accepted_videos=len(samples), partitions=counts, source_components=len({r['group'] for r in samples}),
                 excluded_by_reason=dict(Counter(r['reason'] for r in rejected)), required_visual_review_ids=visual_ids,
                 fit_id_overlaps_allowed=sum(r['id'] in fit_ids for r in samples),
                 technical_gate_met=(len(samples) >= POLICY['minimum_ready_samples'] and counts.get('ssl_validation', 0) >= POLICY['minimum_validation_samples']),
                 decode_metadata_reused_after_exact_file_checks=True, policy=POLICY)
    write_json(report/'audit.json', audit)
    write_report(audit, dataset, report, output)
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'recheck-draft', 'finalize'))
    parser.add_argument('--output', type=Path, default=DATA)
    parser.add_argument('--report', type=Path, default=REPORT)
    parser.add_argument('--export', type=Path, default=EXPORT)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--resume-staging', action='store_true', help='Recheck existing extracted files against original archives after interruption')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.output, args.report, args.resume_staging)
    elif args.command == 'recheck-draft':
        recheck_draft(args.output, args.report)
    else:
        if args.review is None:
            parser.error('finalize requires --review')
        finalize(args.review, args.output, args.report, args.export)


if __name__ == '__main__':
    main()
