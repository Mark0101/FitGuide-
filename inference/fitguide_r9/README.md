# FitGuide R9.1 单摄像机深蹲模型

用固定的斜侧面摄像机观察一名指定练习者。模型在本机 CPU 上运行，包含 RTMDet、RTMPose、深蹲评分和视角判断所需的权重。

## 运行

使用 Python 3.10 或更高版本。在本目录打开终端，安装依赖后选择摄像机或录像。

~~~powershell
python -m pip install -r base/requirements-live.txt
python phone_live_9.py --camera 0 --pick --show
~~~

让练习者从头到脚入镜，点击躯干选人，站稳约一秒后开始。按 R 重新选人，按 Q 退出。录像选人时可按空格跳到下一帧。

~~~powershell
python phone_live_9.py --video squat.mp4 --pick --show --review-csv review.csv --report report.json
~~~

把 `squat.mp4` 换成录像路径。两个输出文件名都要用新名称。无窗口运行时，用 `--point X Y` 替换 `--pick --show`，指定第一帧中目标躯干的归一化坐标。仅在确认全程只有一位练习者的录像中才可加 `--solo-review`。

## 如何看输出

- 预览窗口显示深度和前倾提示。跟踪不稳定或视角证据不足时，先确认画面和目标。终端中的 `results` 是过滤前的分数，界面采用 `r81_research` 的 `would_display`。
- CSV 只记录新增的低置信前倾复核候选。回看 `bottom_s` 附近的画面。`review_s` 是候选确认时间。`direct_anchors` 表示最低点附近和决定时均直接观察到目标，`rescore` 表示中断后复算，`nested_boxes` 表示对重叠检测框另做了关节一致性核对。空表不代表动作全部合格。
- 报告的 `review.r91` 汇总视角复核、中断复核、额外姿态推理和关节冲突次数。主报告 `events` 中的原始命中次数不能用作实际提示次数。

## R9.1 的变化

沿用 R9 权重。目标身份发生争议时，根据画面内的候选人数，检查最近 30 次可信观测中是否有足够多的衣着特征支持重新锁定。跟踪编号变化会清除旧视角和待确认记录。严格模式仅在候选框高度重叠、至多一个强检测且多个关节位置一致时，才允许两框用于同一次前倾复核。复核结果不参与更新主跟踪器。

本版本仍需人工核实前倾候选。多人交叉、遮挡和移动机位可能导致错选或漏检。重新锁定时请检查画面中的目标框。

## 来源

检测与姿态模型见[第三方模型说明](focus63/NOTICE.md)和 [Apache 2.0 许可](focus63/Apache-2.0.txt)。训练和评测使用了 Zhiqiang Dai 的[非标准深蹲骨架数据](https://doi.org/10.5281/zenodo.19550070)、Divyansh Yadav 等人的[深蹲三维关键点](https://doi.org/10.5281/zenodo.24918574)及 [Fitness-7](https://doi.org/10.17632/kgbb3yn47p.3)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 归属。处理包括骨架格式转换、视角投影、特征提取与训练。逐次标签参考 [MotionIQ-Squat-analysis](https://github.com/Aashritha-2005/MotionIQ-Squat-analysis)。
