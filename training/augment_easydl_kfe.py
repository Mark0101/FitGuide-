"""Approved KFE v2: 1000+1000 clips, photometric changes only, no cloud calls."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import html
import json
import os
from pathlib import Path
import random
import shutil
import subprocess

import cv2
from PIL import Image, ImageDraw, ImageFont

from training.export_easydl_knees_video import inspect_video, make_zip, sha256

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT/'data/exports/easydl_squat_kfe_video_v1'
OUTPUT = ROOT/'data/exports/easydl_squat_kfe_aug_v2'
RECIPES = (
    dict(name='bright', title='轻微增亮', brightness=.035, contrast=.98, saturation=1., crf=23),
    dict(name='dark', title='轻微变暗', brightness=-.035, contrast=1.02, saturation=1., crf=23),
    dict(name='color', title='对比与颜色变化', brightness=0., contrast=1.05, saturation=.92, crf=23),
    dict(name='compression', title='轻度压缩', brightness=0., contrast=1., saturation=1., crf=25),
)
SEED = 42


def emit(phase, **extra):
    print(json.dumps(dict(phase=phase, **extra), ensure_ascii=True), flush=True)


def read_manifest():
    with (INPUT/'clip_manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if {r['split'] for r in rows} != {'train', 'valid'}:
        raise ValueError('Only existing train/valid metadata is allowed')
    for field in ('group_id', 'source_sha256', 'output_sha256'):
        if {r[field] for r in rows if r['split']=='train'} & {r[field] for r in rows if r['split']=='valid'}:
            raise ValueError('Original train/valid overlap: '+field)
    return rows


def jobs_for(rows):
    train = [r for r in rows if r['split']=='train']
    if Counter(int(r['export_label']) for r in train) != {1:781, 0:354}:
        raise ValueError('Unexpected original KFE class counts')
    jobs = []
    for label in (1, 0):
        selected = sorted((r for r in train if int(r['export_label'])==label), key=lambda r:r['sample_id'])
        random.Random(SEED).shuffle(selected)
        for index, source in enumerate(selected):
            if label == 1 and index >= 219:
                continue
            for variant in range(1 if label == 1 or index >= 292 else 2):
                recipe = (index+variant)%4
                identifier = source['sample_id'].split(':')[-1]
                jobs.append(dict(source=source, recipe=recipe, variant=variant+1,
                                 name=f'kfe_{identifier}_aug{variant+1:02d}.mp4'))
    if Counter(int(j['source']['export_label']) for j in jobs) != {1:219, 0:646}:
        raise ValueError('Augmentation allocation differs from approved plan')
    return jobs


def preview_jobs(jobs):
    return [j for label in (1,0) for recipe in range(4)
            for j in [j for j in jobs if int(j['source']['export_label'])==label and j['recipe']==recipe][:2]]


def frozen_inputs():
    files = [INPUT/'clip_manifest.csv', INPUT/'audit.json',
             INPUT/'01_UPLOAD_KFE_TRAIN_JSON.zip', INPUT/'02_VALIDATION_KFE_DO_NOT_TRAIN_JSON.zip',
             ROOT/'data/raw/fitness_aqa/labeled/Squat/Labeled_Dataset/Labels/error_knees_forward.json']
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def media_meta(path):
    result = inspect_video(path, decode=True)
    cap = cv2.VideoCapture(str(path))
    try:
        result.update(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                      height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                      orientation=cap.get(cv2.CAP_PROP_ORIENTATION_META))
    finally:
        cap.release()
    if not 0 < result['duration'] <= 10.001 or result['bytes'] >= 4_000_000 or result['bitrate'] > 3_000_000:
        raise ValueError('Media exceeds Baidu import bounds: '+str(path))
    if result['orientation'] != 0:
        raise ValueError('Unexpected orientation metadata: '+str(path))
    return result


def validate_preservation(source, output):
    for key in ('width', 'height', 'frames', 'decoded_frames'):
        if source[key] != output[key]:
            raise ValueError('Augmentation changed '+key)
    if abs(source['fps']-output['fps']) > 1e-6 or abs(source['duration']-output['duration']) > 1/source['fps']+1e-6:
        raise ValueError('Augmentation changed frame rate or timing')


def materialize(source, out, name, recipe_index=None, variant=0):
    label = int(source['export_label'])
    label_name = 'KFE_error' if label else 'KFE_noerror'
    original = INPUT/Path(source['output_path'].replace('\\','/'))
    expected_hash = source['output_sha256']
    actual_hash = sha256(original)
    if actual_hash != expected_hash:
        raise ValueError('Original video changed: '+source['sample_id'])
    recipe = RECIPES[recipe_index] if recipe_index is not None else None
    relative = Path('videos/train')/label_name/name
    target = out/relative
    check = out/'checks'/(Path(name).stem+'.json')
    signature = dict(parent_hash=actual_hash, recipe=recipe, name=name)
    if target.exists():
        if not check.exists():
            raise ValueError('Refusing to reuse output without verification: '+str(target))
        cached = json.loads(check.read_text(encoding='utf-8'))
        if cached['signature'] != signature or sha256(target) != cached['row']['output_sha256']:
            raise ValueError('Existing output differs from verified recipe: '+str(target))
        return cached['row']
    if check.exists():
        raise ValueError('Verification exists without its output: '+str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.partial.mp4')
    if recipe is None:
        shutil.copyfile(original, temporary)
        meta = media_meta(temporary)
        if sha256(temporary) != actual_hash:
            raise ValueError('Original copy changed')
    else:
        import imageio_ffmpeg
        original_meta = media_meta(original)
        eq = ':'.join(f'{key}={recipe[key]}' for key in ('brightness','contrast','saturation'))
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                   '-i', str(original), '-map', '0:v:0', '-map', '0:a?', '-c:a', 'copy',
                   '-vf', 'eq='+eq, '-c:v', 'libx264', '-preset', 'fast', '-crf', str(recipe['crf']),
                   '-maxrate', '2000k', '-bufsize', '2000k', '-pix_fmt', 'yuv420p',
                   '-fps_mode', 'passthrough', '-threads', '2', '-map_metadata', '-1',
                   '-movflags', '+faststart', str(temporary)]
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=90)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError('FFmpeg failed for '+name+': '+exc.stderr.decode('utf-8',errors='replace')[-500:]) from None
        meta = media_meta(temporary)
        validate_preservation(original_meta, meta)
    digest = sha256(temporary)
    if recipe is not None and digest == actual_hash:
        raise ValueError('Augmented video is byte-identical to its parent')
    row = dict(sample_id=Path(name).stem, parent_id=source['sample_id'], group_id=source['group_id'],
               split='train', export_label=label, label=label_name, variant=variant,
               recipe=recipe['name'] if recipe else 'original', parameters=recipe or {},
               parent_output_path=source['output_path'], source_sha256=source['source_sha256'],
               parent_sha256=actual_hash, output_sha256=digest,
               archive_path=label_name+'/'+name, output_path=relative.as_posix(),
               cropped=False, export_window_start=float(source['start']), export_window_end=float(source['end']),
               original_intervals=json.loads(source['intervals']), **meta)
    temporary.replace(target)
    check.parent.mkdir(parents=True, exist_ok=True)
    check.write_text(json.dumps(dict(signature=signature,row=row),ensure_ascii=False),encoding='utf-8')
    return row


def make_preview(out, jobs):
    from urllib.parse import quote
    preview = out/'preview'
    preview.mkdir(exist_ok=True)
    font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
    title_font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
    cards = []
    review = []
    for label in (1,0):
        for recipe_index, recipe in enumerate(RECIPES):
            group = [j for j in jobs if int(j['source']['export_label'])==label and j['recipe']==recipe_index]
            sheet = Image.new('RGB',(960,980),'#f2f5f7')
            draw = ImageDraw.Draw(sheet)
            label_name = 'KFE_error' if label else 'KFE_noerror'
            draw.text((18,12),label_name+' / '+recipe['title']+' / 上原片，下增强',font=title_font,fill='#183342')
            for index, job in enumerate(group):
                source = INPUT/Path(job['source']['output_path'].replace('\\','/'))
                dest = out/'videos/train'/label_name/job['name']
                y = 56+index*455
                draw.text((18,y),job['source']['sample_id']+' → '+job['name'],font=font,fill='#183342')
                for side, path in enumerate((source,dest)):
                    cap = cv2.VideoCapture(str(path))
                    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    for col, frac in enumerate((.2,.5,.8)):
                        cap.set(cv2.CAP_PROP_POS_FRAMES,int((count-1)*frac));ok,frame=cap.read()
                        if not ok: raise ValueError('Preview frame unreadable')
                        im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));im.thumbnail((300,190))
                        x=18+col*316;top=y+30+side*205
                        sheet.paste(im,(x+(300-im.width)//2,top+(190-im.height)//2))
                    cap.release()
                cards.append(f'<article><h2>{html.escape(job["source"]["sample_id"])} · {recipe["title"]}</h2>'
                             f'<p>{label_name} · 配方整段固定；不改变动作时间和标签。</p><div class="pair">'
                             f'<section><h3>原片</h3><video controls muted preload="none" src="{quote(os.path.relpath(source,preview).replace(os.sep,"/"),safe="/")}"></video></section>'
                             f'<section><h3>增强</h3><video controls muted preload="none" src="{quote(os.path.relpath(dest,preview).replace(os.sep,"/"),safe="/")}"></video></section></div>'
                             f'<pre>{html.escape(json.dumps(recipe,ensure_ascii=False))}</pre></article>')
            filename = label_name+'_'+recipe['name']+'.jpg'
            sheet.save(preview/filename,quality=90)
            review.append(dict(label=label_name,recipe=recipe['name'],contact_sheet=filename,
                               examples=[j['name'] for j in group]))
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>KFE 增强对照</title><style>body{margin:24px auto;padding:0 18px;max-width:1100px;background:#f2f5f7;color:#17303f;font:15px/1.6 system-ui}article{background:white;padding:20px;margin:20px 0;border-radius:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:16px}video{width:100%;height:330px;object-fit:contain;background:#111}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}h1,h2,h3{margin:4px 0}h2{font-size:19px}@media(max-width:600px){.pair{grid-template-columns:1fr}video{height:280px}}</style><h1>KFE 原片／增强对照</h1><p>16 组，覆盖两类及四种已批准配方。原始标签仅表示该项错误有无，不是模型预测。</p>'+''.join(cards)+'</html>'
    (preview/'index.html').write_text(page,encoding='utf-8')
    (preview/'review_items.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
    emit('preview_ready',html=str(preview/'index.html'),contact_sheets=8,pairs=16)


def write_manifest(out, rows):
    with (out/'augmentation_manifest.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def package(out, rows, filename):
    target=out/filename
    if target.exists():
        raise ValueError('Refusing to overwrite existing ZIP: '+str(target))
    temporary='building_'+filename
    info=make_zip(out,rows,'train',temporary,'KFE')
    (out/temporary).replace(target)
    info['file']=filename
    if target.stat().st_size>=5_000_000_000: raise ValueError('ZIP exceeds Baidu bound')
    return info


def write_guide(out, audit):
    full=next(a for a in audit['archives'] if a['file'].startswith('01_'))
    guide=f'''# KFE aug_v2 上传说明

## 你应该上传哪个包

- 试导入：`00_IMPORT_CHECK_KFE_AUG_V2_JSON.zip`，共4段，每类2段。
- 正式训练：`{full['file']}`，共2000段，KFE_error与KFE_noerror各1000段；ZIP约{full['bytes']/1_000_000:.1f} MB。
- 预览：打开 `preview/index.html`，查看16组原片／增强视频。
- 审计：`audit.json`；逐视频来源、参数与哈希：`augmentation_manifest.csv`。

## 百度控制台操作

1. 新建一个临时“视频分类／短视频单标签”数据集，选择“有标注信息 → 本地压缩包 → JSON平台通用”，只上传试导入包。应识别为KFE_error 2段、KFE_noerror 2段。
2. 小包成功后，另建正式数据集，例如 `FitGuide_Squat_KFE_aug_v2`，同样选择上述入口，只上传正式训练包一次。不要把小包、旧训练包或其他任务包叠加到这个数据集。
3. 展开数据集，核对只有 `KFE_error`、`KFE_noerror` 两类，各1000段。确认总计2000段且导入完成后，再开始训练；数量不符或缺JSON时先停止，记录平台提示。
4. 新建KFE训练版本，仅选择这个正式数据集。不要勾选KIE、Elbow、Knees，也不要覆盖原来的模型和服务接口。尽量沿用旧模型的训练设置，并保留设置记录。

ZIP内部是同名文件对，直接位于根目录，例如 `kfe_123_aug01.mp4` 与 `kfe_123_aug01.json`。JSON结构为 `{{"labels":[{{"name":"KFE_error"}}]}}` 或对应noerror标签。CSV、HTML、审计文件均不在上传ZIP内。

## 本次处理与验证

保留原训练视频1135段，新增增强865段，其中error新增219段、noerror新增646段。独立视频来源仍为1135个，增强不等于增加新人物或新动作。四种配方整段固定，不额外裁剪，不旋转、镜像、变速、抽帧或加入模糊／噪声。已有导出版本对超长视频的处理保持原样。

2000段全部完整解码；增强前后尺寸、帧数、帧率、顺序和播放速度保持。单视频最大{audit['max_video_bytes']/1_000_000:.3f} MB、最长{audit['max_duration']:.3f}秒、平均码率最高{audit['max_bitrate']/1_000_000:.3f} Mbps；ZIP配对与CRC检查通过。原始输入、243段外部开发验证数据及验证包未改变，未读取官方测试视频，未请求百度模型。

## 训练后如何判断提升

原片与增强版本可能被平台随机分到内部训练、评估两边，平台分数只能参考。原有 `../easydl_squat_kfe_video_v1/02_VALIDATION_KFE_DO_NOT_TRAIN_JSON.zip` 继续留作外部开发验证，不能加入训练。

训练后用同一批243段完整验证视频比较旧／新模型的逐类精确率、召回率、宏F1和混淆矩阵；固定0.8业务阈值另报拒评率。按已批准计划，宏F1至少提高3个百分点，且error召回下降不超过3个百分点，才视为本轮有效改善。当前没有训练效果结论，也没有替换线上接口。

格式依据：[百度视频有标注数据导入](https://cloud.baidu.com/doc/EasyData/s/7k9k72k8b)。本机检查符合其MP4/JSON配对、视频小于4MB、最长10秒、码率不超过3Mbps及ZIP小于5GB的约束；平台实际导入仍需按第1步确认。
'''
    (out/'README_上传说明.md').write_text(guide,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('preview','complete'),required=True)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=read_manifest();jobs=jobs_for(sources);snapshot=frozen_inputs()
    state=dict(seed=SEED,recipes=RECIPES,inputs=snapshot,expected_counts={'KFE_error':1000,'KFE_noerror':1000})
    state=json.loads(json.dumps(state))
    state_file=out/'run_state.json'
    if state_file.exists() and json.loads(state_file.read_text(encoding='utf-8'))!=state:
        raise ValueError('Existing run uses different inputs or settings')
    state_file.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    if (out/'audit.json').exists():
        audit=json.loads((out/'audit.json').read_text(encoding='utf-8'))
        if not audit.get('complete'): raise ValueError('Incomplete audit')
        for info in audit['archives']:
            if sha256(out/info['file'])!=info['sha256']: raise ValueError('Archive changed')
        write_guide(out,audit)
        emit('already_complete',audit=audit);return
    visual_review=None
    if args.stage=='complete':
        if not (out/'preview/visual_review.json').exists():
            raise ValueError('Preview contact sheets must be visually reviewed before generation')
        visual_review=json.loads((out/'preview/visual_review.json').read_text(encoding='utf-8'))
        if visual_review.get('approved_pairs')!=16 or visual_review.get('approved_recipes')!=4:
            raise ValueError('Visual review does not cover the approved preview')
    selected=preview_jobs(jobs) if args.stage=='preview' else jobs
    generated=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={pool.submit(materialize,j['source'],out,j['name'],j['recipe'],j['variant']):j for j in selected}
        for future in as_completed(pending):
            generated.append(future.result())
            if len(generated)%25==0 or len(generated)==len(selected):
                emit('augment',done=len(generated),total=len(selected))
    if args.stage=='preview':
        make_preview(out,selected)
        if frozen_inputs()!=snapshot: raise ValueError('Original inputs changed during preview')
        emit('preview_complete',pairs=len(selected));return
    originals=[]
    train=sorted((r for r in sources if r['split']=='train'),key=lambda r:r['sample_id'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending=[pool.submit(materialize,r,out,Path(r['archive_path']).name) for r in train]
        for future in as_completed(pending):
            originals.append(future.result())
            if len(originals)%100==0 or len(originals)==len(train):
                emit('validate_originals',done=len(originals),total=len(train))
    rows=sorted(originals+generated,key=lambda r:r['sample_id'])
    if Counter(r['label'] for r in rows)!={'KFE_error':1000,'KFE_noerror':1000}:
        raise ValueError('Final classes are not balanced')
    if len({r['output_sha256'] for r in rows})!=2000:
        raise ValueError('Duplicate output contents')
    for field,valid_field in (('group_id','group_id'),('source_sha256','source_sha256'),('output_sha256','output_sha256')):
        if {r[field] for r in rows}&{r[valid_field] for r in sources if r['split']=='valid'}:
            raise ValueError('Generated training data overlaps validation: '+field)
    write_manifest(out,rows)
    emit('packaging',clips=len(rows))
    smoke=[next(r for r in rows if r['label']==label and r['recipe']==kind)
           for label in ('KFE_error','KFE_noerror') for kind in ('original','bright')]
    archives=[package(out,smoke,'00_IMPORT_CHECK_KFE_AUG_V2_JSON.zip'),
              package(out,rows,'01_UPLOAD_KFE_AUG_V2_TRAIN_JSON.zip')]
    if frozen_inputs()!=snapshot: raise ValueError('Original inputs changed during generation')
    audit=dict(complete=True,seed=SEED,originals=len(originals),augmented=len(generated),
               independent_sources=len(train),counts=dict(Counter(r['label'] for r in rows)),
               augmentation_counts=dict(Counter(r['label'] for r in generated)),
               recipe_counts={label:dict(Counter(r['recipe'] for r in generated if r['label']==label)) for label in ('KFE_error','KFE_noerror')},
               archives=archives,input_snapshot=snapshot,originals_unchanged=True,validation_unchanged=True,
               test_videos_read=0,cloud_calls=0,temporal_cropping=False,
               max_video_bytes=max(r['bytes'] for r in rows),max_duration=max(r['duration'] for r in rows),
               max_bitrate=max(r['bitrate'] for r in rows),full_decode_checked=2000,
               geometry_and_timing_preserved=True,audio_policy='copy existing audio without re-encoding',
               json_format='one same-name MP4 and JSON per video; labels/name; no nested paths',
               limits=dict(video_bytes_less_than=4_000_000,max_seconds=10,max_bitrate=3_000_000,zip_bytes_less_than=5_000_000_000),
               source_spec='https://cloud.baidu.com/doc/EasyData/s/7k9k72k8b',
               visual_review=visual_review)
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    write_guide(out,audit)
    emit('complete',output=str(out),archives=archives,counts=audit['counts'])


if __name__=='__main__':
    main()
