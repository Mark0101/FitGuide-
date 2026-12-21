"""Prepare one Fitness-AQA video error task for EasyDL, without upload."""
import argparse
import hashlib
import json
import shutil
import subprocess
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

ROOT = Path('data/raw/fitness_aqa/labeled')
MAX_SECONDS = 9.6  # Leave margin below the documented 10-second import limit.
MAX_BYTES = 4_000_000
MAX_BITRATE = 3_000_000
TASK_FILES = {'Knees':'error_knees.json','Elbow':'error_elbows.json',
              'KIE':'error_knees_inward.json','KFE':'error_knees_forward.json'}
TASK_FOLDERS = {'Knees':'OHP','Elbow':'OHP','KIE':'Squat','KFE':'Squat'}
TASK_NAMES = {'Knees':'膝部借力','Elbow':'肘部位置','KIE':'膝部内移','KFE':'膝部前移'}


def label_names(task):
    if task not in TASK_FILES:
        raise ValueError('Unsupported video error task')
    return (task+'_noerror',task+'_error')


def sha256(path):
    with Path(path).open('rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()


def window(duration):
    if duration <= 10:
        return 0., duration
    start = (duration-MAX_SECONDS)/2
    return start, start+MAX_SECONDS


def clip_label(intervals, start, end, fps):
    if not intervals:
        return 0
    for a,b in intervals:
        if not 0 <= a < b:
            raise ValueError(f'Invalid error interval: {[a,b]}')
        if min(end,b)-max(start,a) >= .5/fps:
            return 1
    # Positive-source frames outside the annotated error are not verified negatives.
    return None


def remove_duplicates(rows):
    """Prefer official validation to train; never inspect test media."""
    kept, excluded = [], []
    seen = {}; groups = {}
    for row in sorted(rows,key=lambda r:(0 if r['split']=='valid' else 1,r['sample_id'])):
        if row['source_sha256'] in seen:
            other = seen[row['source_sha256']]
            if other['label'] != row['label']:
                raise ValueError('Identical video has conflicting labels')
            excluded.append(dict(**row,reason='duplicate_content',duplicate_of=other['sample_id']))
            continue
        if row['group_id'] in groups:
            other = groups[row['group_id']]
            if other['split'] != row['split']:
                raise ValueError('Source group spans official splits')
            excluded.append(dict(**row,reason='one_clip_per_source_group',duplicate_of=other['sample_id']))
            continue
        seen[row['source_sha256']] = row; groups[row['group_id']] = row; kept.append(row)
    return kept,excluded


def inspect_video(path, decode=False):
    cap = cv2.VideoCapture(str(path))
    try:
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or n < 1:
            raise ValueError('Invalid video metadata: '+str(path))
        duration = n/fps; decoded = 0
        if decode:
            while True:
                ok,_ = cap.read()
                if not ok:
                    break
                decoded += 1
            if decoded != n:
                raise ValueError(f'Incomplete decode {decoded}/{n}: {path}')
        size = path.stat().st_size
        return dict(fps=fps,frames=n,duration=duration,bytes=size,bitrate=size*8/duration,decoded_frames=decoded)
    finally:
        cap.release()


def plan(manifest,task='Knees'):
    label_names(task)
    label_file = ROOT/TASK_FOLDERS[task]/'Labeled_Dataset/Labels'/TASK_FILES[task]
    labels = json.loads(label_file.read_text(encoding='utf-8-sig'))
    rows = []
    for r in manifest[(manifest.error_code==task) & manifest.split.isin(['train','valid'])].itertuples():
        source = ROOT/r.source_path
        meta = inspect_video(source)
        intervals = labels[r.sample_id.split(':')[-1]]
        if int(bool(intervals)) != r.label:
            raise ValueError('Manifest and raw labels disagree')
        start,end = window(meta['duration'])
        label = clip_label(intervals,start,end,meta['fps'])
        rows.append(dict(sample_id=r.sample_id,error_code=task,group_id=r.group_id,split=r.split,label=r.label,
            source_path=r.source_path,source_sha256=sha256(source),source_duration=meta['duration'],
            start=start,end=end,export_label=label,intervals=intervals,source_bytes=meta['bytes']))
    return remove_duplicates(rows)


def export_one(row,out,ffmpeg,task='Knees'):
    names = label_names(task)
    if row['export_label'] is None:
        return dict(**row,reason='positive_source_window_without_error_evidence')
    split = 'train' if row['split']=='train' else 'validation_only'
    label = names[row['export_label']]
    name = row['sample_id'].split(':')[-1]+'.mp4'
    relative = Path('videos')/split/label/name
    dest = out/relative; dest.parent.mkdir(parents=True,exist_ok=True)
    cropped = row['start'] > 0 or row['end'] < row['source_duration']-.01
    signature = dict(source_sha256=row['source_sha256'],start=row['start'],end=row['end'],label=label,recipe='center_window_v1')
    check_file = out/'checks'/(row['sample_id'].split(':')[-1]+'.json')
    if dest.exists() and check_file.exists():
        previous = json.loads(check_file.read_text())
        if previous['signature'] == signature and sha256(dest)==previous['sha256']:
            return dict(**row,archive_path=f'{label}/{name}',output_path=str(relative),output_sha256=previous['sha256'],cropped=cropped,**previous['metadata'])
    if dest.exists():
        raise ValueError('Existing unverified output, refusing overwrite: '+str(dest))
    source = ROOT/row['source_path']
    temporary = dest.with_suffix('.partial.mp4')
    if not cropped:
        shutil.copyfile(source,temporary)
    else:
        command = [ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-y','-ss',str(row['start']),'-i',str(source),'-t',str(row['end']-row['start']),'-map','0:v:0','-an','-c:v','libx264','-preset','fast','-crf','23','-maxrate','2200k','-bufsize','4400k','-pix_fmt','yuv420p','-vf','scale=trunc(iw/2)*2:trunc(ih/2)*2','-threads','2','-map_metadata','-1','-movflags','+faststart',str(temporary)]
        subprocess.run(command,check=True,capture_output=True)
    meta = inspect_video(temporary,decode=True)
    if meta['duration'] > 10.001 or meta['bytes'] >= MAX_BYTES or meta['bitrate'] > MAX_BITRATE:
        raise ValueError('Export exceeds platform bounds: '+str(temporary))
    temporary.replace(dest)
    digest = sha256(dest)
    check_file.parent.mkdir(parents=True,exist_ok=True)
    check_file.write_text(json.dumps(dict(signature=signature,sha256=digest,metadata=meta)),encoding='utf-8')
    return dict(**row,archive_path=f'{label}/{name}',output_path=str(relative),output_sha256=digest,cropped=cropped,**meta)


def make_zip(out,rows,split,filename,task='Knees'):
    names = label_names(task)
    selected = [r for r in rows if r['split']==split and 'reason' not in r]
    if {r['export_label'] for r in selected} != {0,1}:
        raise ValueError('Both labels required')
    pairs=[(r,Path(r['archive_path']).name,
            json.dumps({'labels':[{'name':names[r['export_label']]}]},ensure_ascii=False).encode('utf-8'))
           for r in selected]
    video_names={name for _,name,_ in pairs}
    if len(video_names) != len(pairs):
        raise ValueError('Duplicate video filenames in JSON import archive')
    if sum(r['bytes']+len(annotation) for r,_,annotation in pairs) >= 5_000_000_000:
        raise ValueError('Uncompressed archive exceeds import limit')
    dest = out/filename
    if dest.exists():
        raise ValueError('Refusing to overwrite archive: '+str(dest))
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_STORED) as z:
        for r,name,annotation in pairs:
            z.write(out/r['output_path'],name)
            z.writestr(Path(name).with_suffix('.json').as_posix(),annotation)
    with zipfile.ZipFile(dest) as z:
        assert len(z.namelist())==2*len(selected)
        assert set(z.namelist())==video_names | {str(Path(name).with_suffix('.json')) for name in video_names}
        for r,name,_ in pairs:
            assert json.loads(z.read(str(Path(name).with_suffix('.json')))) == {'labels':[{'name':names[r['export_label']]}]}
        if z.testzip() is not None:
            raise ValueError('Archive CRC validation failed')
    return dict(file=filename,clips=len(selected),json_annotations=len(selected),annotation_format='json_platform_common',counts=dict(Counter(names[r['export_label']] for r in selected)),bytes=dest.stat().st_size,sha256=sha256(dest),cropped=sum(r['cropped'] for r in selected))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=sorted(TASK_FILES),default='Knees')
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    manifest=pd.read_csv('data/processed/fitness_aqa_manifest.csv')
    exercise_folder=TASK_FOLDERS[args.task]
    exercise_name='杠铃深蹲' if exercise_folder=='Squat' else '肩上推举'
    out=args.output or Path(f'data/exports/easydl_{exercise_folder.lower()}_{args.task.lower()}_video_v1')
    out.mkdir(parents=True,exist_ok=True)
    kept,excluded=plan(manifest,args.task)
    print('planned',len(kept),'duplicate exclusions',len(excluded),flush=True)
    exported=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(lambda r:export_one(r,out,ffmpeg,args.task),kept)):
            exported.append(result)
            if i%100==0: print('validated clips',i+1,len(kept),flush=True)
    accepted=[r for r in exported if 'reason' not in r]
    assert not set(r['group_id'] for r in accepted if r['split']=='train') & set(r['group_id'] for r in accepted if r['split']=='valid')
    assert not set(r['output_sha256'] for r in accepted if r['split']=='train') & set(r['output_sha256'] for r in accepted if r['split']=='valid')
    pd.DataFrame(exported).to_csv(out/'clip_manifest.csv',index=False,encoding='utf-8-sig')
    all_excluded=excluded+[r for r in exported if 'reason' in r]
    pd.DataFrame(all_excluded).to_csv(out/'excluded.csv',index=False,encoding='utf-8-sig')
    reserve=manifest[(manifest.error_code==args.task) & manifest.split.eq('test')]
    reserve.to_csv(out/'TEST_RESERVED_DO_NOT_UPLOAD.csv',index=False,encoding='utf-8-sig')
    train_zip=f'01_UPLOAD_{args.task}_TRAIN_JSON.zip'
    validation_zip=f'02_VALIDATION_{args.task}_DO_NOT_TRAIN_JSON.zip'
    smoke_zip=f'00_IMPORT_CHECK_{args.task}_JSON.zip'
    smoke=[r for label in (0,1) for r in [r for r in accepted if r['split']=='train' and r['export_label']==label][:2]]
    import_check=make_zip(out,smoke,'train',smoke_zip,args.task)
    archives=[make_zip(out,accepted,'train',train_zip,args.task),make_zip(out,accepted,'valid',validation_zip,args.task)]
    label_file=ROOT/exercise_folder/'Labeled_Dataset/Labels'/TASK_FILES[args.task]
    report=dict(task=f'{exercise_folder} {args.task} binary video classification',archives=archives,import_check=import_check,excluded=len(all_excluded),excluded_reasons=dict(Counter(r['reason'] for r in all_excluded)),reserved_test_metadata_rows=len(reserve),test_media_read=False,one_clip_per_source=True,window_policy='full video <=10s, otherwise fixed center 9.6s independent of label; positive-source crop without positive evidence excluded',source_labels_sha256=sha256(label_file),platform_upload_spec='https://ai.baidu.com/ai-doc/EasyData/7k9k72k8b')
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    other={'Knees':'Elbow','Elbow':'Knees','KIE':'KFE','KFE':'KIE'}[args.task]
    instruction=f'''# {exercise_name}{TASK_NAMES[args.task]}：EasyDL视频分类训练包

## 你现在上传哪个文件

创建新的视频分类数据集，例如 FitGuide_{exercise_folder}_{args.task}_v1；选择“有标注信息 / 本地压缩包”，若显示格式选项，选择“JSON平台通用”。不要加入已有的六分类图片数据集。旧版01_UPLOAD_TRAIN.zip只有标签文件夹，不适用于本次提示缺少JSON的导入入口，请改用本页中的JSON版。

先导入 **{smoke_zip}**，这是从训练包中选取的4段视频（每类2段），确认成功且只有两个标签后，再导入完整训练包 **{train_zip}**。试导入样本也在完整包里，平台可能去重，最终数量以audit.json的训练clips为准，不把4再加一次。若导入仍报错，先保留完整训练包，不继续批量上传。

ZIP根目录是视频与同名JSON一一对应的文件，例如sample.mp4和sample.json。JSON只有一个类别，结构为`{{"labels":[{{"name":"{args.task}_error"}}]}}`，不是逐帧骨架标注。类别为{args.task}_error（本段存在{TASK_NAMES[args.task]}错误标签）或{args.task}_noerror（本段没有该项错误标签）。noerror不代表整个动作正确，其他错误可能仍存在。本包不训练{other}。若需要同时识别两项，请为另一任务单独训练模型，后端同次分析分别调用、汇总结果；不要把四个error/noerror标签混成互斥分类。

**{validation_zip} 留在本地，模型训练完成后做外部开发验证，不要勾选它作为训练数据。** 视频分类公开操作文档未明确展示自定义验证集入口，因此默认不把该包上传到训练集。若控制台确实提供独立验证集入口，可以再核对后导入；不能把两个包混在一起让平台重新随机划分。

TEST_RESERVED_DO_NOT_UPLOAD.csv只是{len(reserve)}条官方测试样本的元数据清单；未读取、复制或打包测试视频。不要把它作为训练数据导入。本次外部validation已在此前研究中使用过，不是全新独立用户视频验收。

## 怎样训练

1. 创建类型为“视频分类／短视频单标签”的模型和数据集，先试导入{smoke_zip}，再导入{train_zip}。
2. 导入后核对两个标签和audit.json中的数量；不要把noerror改叫“标准动作”。
3. 每个原始来源只保留一个样本；字节完全重复视频已隔离。同一来源不会跨训练与外部验证。来源组不等于人员身份，不能据此声称跨人泛化已验证。
4. 若平台自动划分内部评估集，可用于开发观察；不能把平台内部准确率当独立验收成绩。本次使用官方train部分，训练量与本地旧实验不同，成绩差异不能全归因于平台。
5. 先确认所选算力和费用，再由你启动训练。此脚本没有上传、登录百度、启动训练或发布模型。
6. 训练完成保存模型版本和逐类精确率、召回率报告，再用02中的视频验证。目标仍是P≥85%、R≥70%，训练完成不等于达标。

## 数据处理范围

不超过10秒的视频保留原始视频；更长视频只取固定中心9.6秒并转为H.264，不改播放速度。窗口位置不看标签；裁剪后的正例必须与原标注错误区间有至少半个源帧的交集，否则单列排除，绝不改成负例。短视频中的error表示至少出现一次该错误，不能据此认为每帧都有错。

所有输出均已逐帧解码、检查时长/大小/平均码率、ZIP CRC和跨集合内容重复；本次补充JSON，复用已校验视频，未改变视频或标签。裁剪及排除详情在clip_manifest.csv、excluded.csv和audit.json中。新版包只含成对的MP4与JSON，不放说明或清单，训练集和验证集分别打包。生成格式已本地检查，但尚未登录平台验证导入。

EasyDL视频分类是可试验的时序/视频建模途径，不能保证等同于我们之前的姿态TCN，也不能保证达到目标。接口发布后还要适配后端的视频调用：现有逐帧图片分类代码不会自动变成视频推理。

官方导入规范：https://ai.baidu.com/ai-doc/EASYDL/0k38n37m2
官方JSON格式：https://ai.baidu.com/ai-doc/EasyData/7k9k72k8b
官方视频分类介绍：https://ai.baidu.com/ai-doc/EASYDL/ok38n2zq5
'''
    (out/'先读我_上传步骤.md').write_text(instruction,encoding='utf-8-sig')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
