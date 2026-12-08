# EasyDL 四个视频分类模型：上传清单

2026-12-04 当前阶段：四个模型已完成训练，用户决定先接入并跑通测试版链路，效果验收留到后续。发布地址、配置与联调见 [四个视频模型接入](EasyDL四个视频模型接入.md)。下方保留数据准备及后续效果评价说明。

先分别训练 KIE、KFE、Elbow、Knees 四个二分类模型。每个模型只检查一种错误，同一视频可以被多个模型同时判为有错。

## 创建模型与数据集

每项各建一个“视频分类／短视频单标签”模型和一个独立数据集。导入方式选“有标注信息／本地压缩包”，若显示格式选项，选“JSON平台通用”。不要合并到已有的图片分类数据集。

先用小包确认导入格式，再上传完整训练包。试导入包每类2段，共4段，选自完整训练包；平台可能去重，最终数量按完整包合计核对，不再额外加4。

| 建议模型名称 | 4段试导入包 | 完整训练包 | 有该项错误 | 无该项错误 | 合计 |
|---|---|---|---:|---:|---:|
| FitGuide_Squat_KIE_v1 | [KIE小包](../data/exports/easydl_squat_kie_video_v1/00_IMPORT_CHECK_KIE_JSON.zip) | [KIE完整版](../data/exports/easydl_squat_kie_video_v1/01_UPLOAD_KIE_TRAIN_JSON.zip) | 160 | 975 | 1,135 |
| FitGuide_Squat_KFE_v1 | [KFE小包](../data/exports/easydl_squat_kfe_video_v1/00_IMPORT_CHECK_KFE_JSON.zip) | [KFE完整版](../data/exports/easydl_squat_kfe_video_v1/01_UPLOAD_KFE_TRAIN_JSON.zip) | 781 | 354 | 1,135 |
| FitGuide_OHP_Elbow_v1 | [Elbow小包](../data/exports/easydl_ohp_elbow_video_v1/00_IMPORT_CHECK_Elbow_JSON.zip) | [Elbow完整版](../data/exports/easydl_ohp_elbow_video_v1/01_UPLOAD_Elbow_TRAIN_JSON.zip) | 407 | 1,174 | 1,581 |
| FitGuide_OHP_Knees_v1 | [Knees小包](../data/exports/easydl_ohp_knees_video_v1/00_IMPORT_CHECK_Knees_JSON.zip) | [Knees完整版](../data/exports/easydl_ohp_knees_video_v1/01_UPLOAD_Knees_TRAIN_JSON.zip) | 534 | 1,040 | 1,574 |

旧版 `01_UPLOAD_TRAIN.zip` 只有标签文件夹，不能满足当前入口对JSON标注的要求；本次Elbow、Knees全部提示缺少JSON与此格式不匹配一致。旧包保留供追溯，请改用上表文件。KIE、KFE尚未上传，直接使用JSON版。

新版 ZIP 根目录是 `视频名.mp4` 与 `视频名.json` 成对文件。每段视频一个JSON，不是每帧一个，标签沿用原有清单，无需重新人工标注。比如Elbow错误视频的JSON为：

```json
{"labels": [{"name": "Elbow_error"}]}
```

导入后按下表核对标签名称和上表数量，避免上传到错误的数据集。小包若仍报错，先停止该任务的完整包上传，保留错误提示以便进一步核对。

| 任务 | 应出现的两个标签 | 含义概括 |
|---|---|---|
| KIE | KIE_error、KIE_noerror | 深蹲膝部内移相关错误 |
| KFE | KFE_error、KFE_noerror | 深蹲膝部前移相关错误 |
| Elbow | Elbow_error、Elbow_noerror | 推举肘部位置相关错误 |
| Knees | Knees_error、Knees_noerror | 推举膝部借力相关错误 |

`error` 表示这个视频片段至少出现过一次该项错误标注，不代表每一帧都有错。`noerror` 只表示没有该项错误标注，不代表整个动作标准，也不排除其他错误。
中文名称用于区分任务；不要仅凭名称扩展具体纠正规则。例如 Elbow 的详细标注判据尚未完整核实，暂不规定肘腕方向或固定角度。

## 验证包留在本地

每个任务目录里的 `02_VALIDATION_<任务名>_DO_NOT_TRAIN_JSON.zip` 留作训练后外部开发验证，不加入训练数据。若平台自动划分内部评估集，可以查看该报告，但它不能代替保留的验证集。

| 任务 | 验证段数 | 有该项错误 | 无该项错误 |
|---|---:|---:|---:|
| KIE | 243 | 36 | 207 |
| KFE | 243 | 158 | 85 |
| Elbow | 337 | 81 | 256 |
| Knees | 339 | 108 | 231 |

`TEST_RESERVED_DO_NOT_UPLOAD.csv` 是测试样本的元数据，不是上传包。本次未读取、复制或打包官方测试视频。保留的 validation 在此前研究中使用过，不是全新独立验收数据。

## 训练完成后保存什么

1. 每个模型的正式版本、训练设置和完整评估报告。
2. 两个类别各自的精确率、召回率和混淆矩阵；重点查看 `error` 类漏报。
3. 后续使用外部验证包评价，再冻结版本和阈值，最后进行保留测试集验收。不要用测试集反复调参。

KIE 的错误训练样本只有 160 段，数量少于无错误样本。只看总体准确率容易误判效果；例如全部预测为 KIE_noerror，也能在当前外部验证集取得约 85% 的准确率，却完全检不出错误。现阶段不通过复制重复样本人为增加数据量。
原计划目标仍为每项错误的精确率至少 85%、召回率至少 70%；这是待验证的目标，不是已有成绩。

四个模型通过验收并发布后，后端再按用户选择的动作调用相应视频 API，独立汇总各项错误。当前图片分类接口不会自动增加视频模型能力。

## 已完成的数据整理

- KIE、KFE 保留官方 train／valid 划分；每项排除一段与其他来源内容完全重复的训练视频。
- 两项分别得到 1,135 段训练视频和 243 段验证视频。每项 16 段超长视频取固定中心 9.6 秒，窗口位置不看错误标签；两项均没有因裁掉错误区间而需排除的样本。
- 输出视频已完整解码，并检查时长、文件大小、平均码率；ZIP 已校验 CRC；训练与验证之间没有相同来源组或相同输出视频内容。
- 每个目录的 `clip_manifest.csv`、`excluded.csv`、`audit.json` 可追溯处理结果。
- 四项沿用已校验的视频及标签，新增与视频一一对应的JSON；旧版ZIP没有覆盖，新版使用包含任务名及JSON的新文件名。

训练包按 [EasyData 官方视频JSON格式](https://ai.baidu.com/ai-doc/EasyData/7k9k72k8b)和 [EasyDL 文件约束](https://ai.baidu.com/ai-doc/EASYDL/0k38n37m2)整理：ZIP 内直接包含成对的MP4与JSON，无需逐帧导出 JSON，也无需手工重新标注这些视频。

本轮完成本地格式、标签、视频校验值及ZIP校验，没有登录百度验证实际导入，也没有上传、训练或发布模型；先通过小包确认当前平台入口，再继续完整导入。
