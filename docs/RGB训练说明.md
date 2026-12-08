# RGB监督微调：SS、TorsoAngle、Knees

本轮只使用已有Fitness-AQA。旧模型不覆盖，图片与视频分开报告。

## 环境

Windows本机已检测到RTX 5060系列8GB显卡。使用英文入口 `C:\FitGuide`，Python为 `work\video-python312\Scripts\python.exe`。

CUDA 12.8版依赖安装命令：

```powershell
& 'C:\FitGuide\work\video-python312\Scripts\python.exe' -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

## 运行

在项目根目录运行：

```powershell
& 'C:\FitGuide\work\video-python312\Scripts\python.exe' -m unittest tests.test_rgb_quality
& 'C:\FitGuide\work\video-python312\Scripts\python.exe' -m training.train_rgb_quality --smoke
& 'C:\FitGuide\work\video-python312\Scripts\python.exe' -m training.train_rgb_quality
```

仅运行单个任务可添加 `--tasks SS`；其他任务名为 `TorsoAngle`、`Knees`。默认seed42；初轮有提升后再运行seed43和44，不按验证成绩挑种子。

## 协议

- 来源ID取原始文件名第一段，不代表人员ID。官方训练来源按固定种子分成约60%拟合、20%开发、20%校准；官方验证另列，测试媒体不读取。
- ResNet18仅解冻layer4与分类头，BN统计冻结。AdamW编码器学习率0.0001，头0.001，最多20轮，开发集AP连续5轮无提升停止。
- 图片沿用全画面letterbox224与ImageNet归一化。推举采样8fps，16帧窗口、8帧步长，TCN输出逐帧分数。只在训练时按已知标签跳过无监督窗口；评价扫描全程。
- 视频错误区间内为正，官方无错误视频为负；阳性视频区间外忽略。填充帧不参与损失，视频训练总权重归一。
- 视频窗口重叠处平均概率，连续4个采样帧的最低概率作为候选片段分数，再取全片最高候选。校准集至少10次提示且精确率≥85%才允许选阈值，否则阈值设为1.01，明确拒绝启用。
- 每类目标P≥85%、R≥70%，报告原始来源分组bootstrap区间、样本数、误报漏报CSV。小规模smoke不具备成绩意义，产物在独立子目录。

## 输出与限制

权重位于 `models/rgb_quality_v1`，清单、逐轮耗时、预测、报告位于 `reports/rgb_quality_v1`。推举预处理缓存位于 `data/processed/rgb_quality_video8fps`。这些目录不上传GitHub。

本轮输出候选模型，不自动启用小程序建议。SS与TorsoAngle是图片任务；其图片指标不能解释成视频指标。已有4段手机视频只检查流程。正式视频聚合验收及测试集最终复核在权重和阈值冻结之后进行。
