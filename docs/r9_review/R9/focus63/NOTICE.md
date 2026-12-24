> 来源说明沿用完整研究包的记录。模型、原始数据和数据索引保留在组内，详情见[仓库说明](../../README.md)。

# 第三方模型与数据来源

## 视频检测器

历史完整版本使用的 `pose_landmarker_full.task`（不随本 Studio Windows 包提供）是未经修改的 MediaPipe Pose Landmarker Full 模型，来源为 [Google 官方存储](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)。文件 SHA-256 为 `5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1`。作者为 Google / MediaPipe。见 [使用文档](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python)、[模型卡和授权说明](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full) 与 [Apache License 2.0 全文](Apache-2.0.txt)。

模型卡指出多人、较远距离、头部不可见等情况存在局限。即使程序设置了多人检测上限，也不能保证每个目标都被检出或每个关节都属于正确的人。

### RTMPose 后端（可选）

`--backend rtmpose` 使用 OpenMMLab 的 RTMDet（行人检测）与 RTMPose（自顶向下姿态回归）end2end ONNX 权重，按 rtmlib 的部署约定从模型仓库载入。随包的 `models/rtmdet_nano_end2end.onnx` 与 `models/rtmpose_m_end2end.onnx` 来自 [zzzZhanzhan/rtmpose_onnx](https://github.com/zzzZhanzhan/rtmpose_onnx)，其原始权重由 [OpenMMLab mmpose](https://github.com/open-mmlab/mmpose) 训练并导出，遵循 [Apache License 2.0 全文](Apache-2.0.txt)。运行时依赖 [onnxruntime](https://github.com/microsoft/onnxruntime)（MIT License）。RTMDet-nano 在 COCO 上训练，仅输出 "person" 类候选。

## 动作捕捉数据

The data used in this project was obtained from mocap.cs.cmu.edu.
The database was created with funding from NSF EIA-0196217.

[CMU Graphics Lab Motion Capture Database](https://mocap.cs.cmu.edu/) 的数据不随本包分发，历史研究脚本按需从来源下载并校验；本次 Studio 发布包不附下载脚本。有关使用与转售的条件请查看原站。复现所用编号为 [02](https://mocap.cs.cmu.edu/search.php?subjectnumber=2)、[07](https://mocap.cs.cmu.edu/search.php?subjectnumber=7)、[09](https://mocap.cs.cmu.edu/search.php?subjectnumber=9)、[16](https://mocap.cs.cmu.edu/search.php?subjectnumber=16) 和 [35](https://mocap.cs.cmu.edu/search.php?subjectnumber=35)。具体分组记录于原研究版本的 cmu_motion.py。交付的 `focus.npz` 为本项目训练结果。


## SuperMimic 技术参考（Studio v6.3）

[SuperMimic](https://github.com/HybridRobotics/supermimic)（[论文](https://arxiv.org/abs/2610.28480)）的公开技术说明启发了本项目的参考条件可微分世界模型训练与物理复测流程。本项目自行实现 NumPy FP21 Mimic Lite；本包未包含 SuperMimic 的训练代码、模型权重或机器人任务定义。
