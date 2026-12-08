"""Link the two independent OHP datasets without making their errors exclusive."""
import json
from pathlib import Path
import pandas as pd

EXPORTS=Path('data/exports')
FOLDERS={'Knees':EXPORTS/'easydl_ohp_knees_video_v1','Elbow':EXPORTS/'easydl_ohp_elbow_video_v1'}
OUT=EXPORTS/'easydl_ohp_two_errors_v1'


def join_tasks(knees,elbow):
    keys=['sample_id','split','group_id','source_sha256','start','end']
    if knees.sample_id.duplicated().any() or elbow.sample_id.duplicated().any():
        raise ValueError('A task has duplicate sample IDs')
    for frame in [knees,elbow]:
        if not frame.split.isin(['train','valid']).all():
            raise ValueError('Only train and validation clips belong in this manifest')
        if not frame.export_label.dropna().isin([0,1]).all():
            raise ValueError('Invalid task label')
    k=knees[keys+['export_label']].rename(columns={'export_label':'Knees'})
    e=elbow[keys+['export_label']].rename(columns={'export_label':'Elbow'})
    joined=k.merge(e,on=keys,how='outer',indicator=True,validate='one_to_one')
    if not joined['_merge'].eq('both').all():
        raise ValueError('Task windows or source splits differ')
    return joined.drop(columns='_merge')


def main():
    rows=join_tasks(*(pd.read_csv(FOLDERS[task]/'clip_manifest.csv') for task in ['Knees','Elbow']))
    OUT.mkdir(parents=True,exist_ok=True)
    rows.to_csv(OUT/'joint_clip_labels.csv',index=False,encoding='utf-8-sig')
    known=rows.dropna(subset=['Knees','Elbow'])
    counts=[]
    for (split,k,e),frame in known.groupby(['split','Knees','Elbow']):
        counts.append(dict(split=split,Knees=int(k),Elbow=int(e),clips=len(frame)))
    tasks={task:json.loads((folder/'audit.json').read_text()) for task,folder in FOLDERS.items()}
    both=int(((known.Knees==1)&(known.Elbow==1)).sum())
    audit=dict(tasks=tasks,joint_known_clips=len(known),unknown_task_labels=int(rows[['Knees','Elbow']].isna().sum().sum()),counts=counts,both_error_clips=both,labels_are_independent=True,uploaded=False,trained=False)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    lines=['# 肩上推举：同时检查两种错误','',
        '目标：同一次视频分析分别返回Elbow（推举肘部位置问题）和Knees（膝部借力），允许两项同时出现。',
        'Elbow中文名称仅表示数据集中的肘部位置错误类别；没有足够原始判据时，不擅自将它扩展为所有手腕弯曲、左右不同步或某个固定角度超限。',
        '', '## 上传和训练','',
        '分别创建两个「视频分类／短视频单标签」数据集和两个模型。不要把四个error/noerror标签混在一个互斥分类模型中。',
        '1. FitGuide_OHP_Knees_v1：上传Knees目录中的01_UPLOAD_Knees_TRAIN_JSON.zip，标签为Knees_error、Knees_noerror。',
        '2. FitGuide_OHP_Elbow_v1：上传Elbow目录中的01_UPLOAD_Elbow_TRAIN_JSON.zip，标签为Elbow_error、Elbow_noerror。',
        '两个任务都选择「有标注信息／本地压缩包」，若显示格式选项，选「JSON平台通用」。先用各目录00_IMPORT_CHECK开头的4段小包试导入，确认成功后再导入完整训练包；试导入片段已包含在完整包中，最终核对训练总数。02_VALIDATION开头的ZIP仅作训练后开发验证，不加入训练。旧版不带JSON的01_UPLOAD_TRAIN.zip不适用于当前入口。',
        '测试视频未读取或打包。现有数据中两种错误确实会共存；每项noerror仅表示没有该项标注，不能解释成整个动作正确。',
        '', '## 已准备的数据','']
    for task,folder in FOLDERS.items():
        report=tasks[task]
        lines.extend([f'### {task}',f'目录：{folder.resolve()}'])
        for pack in report['archives']:
            lines.append(f"- {pack['file']}：{pack['clips']}段，标签数量{pack['counts']}")
    lines.extend(['',f'两个标注都明确的共同片段中，有{both}段同时含两类错误。joint_clip_labels.csv只用于联合验证与追溯，不作为单标签训练导入文件。空白标签表示该裁剪片段没有足够已知标注，绝不等于0。',
        '', '## 怎样实现同一次识别','',
        '两个模型训练和发布后，后端为同一段视频分别请求两个视频API，分别应用各任务校准阈值，汇总为两条独立结果。例如Elbow=疑似有错、Knees=疑似有错可以同时返回；某项证据不足不应被另一项noerror覆盖。',
        '当前线上仍是图片分类接口，不能仅上传数据就自动增加这项能力。训练后需提供两个模型的正式版本和视频API地址，再适配后端及小程序；不要将密钥写入说明或提交GitHub。',
        '本轮只整理数据，没有登录百度、上传、开始训练或修改线上模型。EasyDL的视频分类不保证采用本地TCN架构，也不保证达到P85/R70；仍要独立检查精确率、召回率、两错共存和无法判断的样本。'])
    (OUT/'先读我_同时识别两种错误.md').write_text('\n'.join(lines),encoding='utf-8-sig')
    # Keep the per-task human wording consistent without rewriting existing ZIPs.
    guide=FOLDERS['Elbow']/'先读我_上传步骤.md'
    guide.write_text(guide.read_text(encoding='utf-8-sig').replace('肘腕排列','肘部位置'),encoding='utf-8-sig')
    print(json.dumps(dict(counts=counts,both_error_clips=both,tasks={t:r['archives'] for t,r in tasks.items()}),indent=2))


if __name__=='__main__': main()
