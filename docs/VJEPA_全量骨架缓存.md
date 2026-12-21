# 全量骨架缓存与质量核查

2026-12-11。当前任务只建立姿态输入并核查有效性，不提取J1视觉特征，不启动正式融合训练。

已完成：1378段全量缓存，本地57分16秒正常退出；自动候选1188段、回退190段。新32段fit来源复核发现补边区域虚构下肢、前景人物混入等漏检，新增4段整段排除和1段局部排除；派生缓存`work/rtmw_full_reviewed_20261211`为1184段候选、194段回退，仍保留全部1378视频且训练关卡关闭。累计39项检查通过，旧48段复用数组完全一致。详见[全量核查结论](../reports/rtmw_full_quality_20261211/全量骨架核查结论.md)。下一步先修补质量筛查并用新的fit来源复核，之后才做J1视觉缓存。

## 固定范围

输入为`work/md_m2_data/dataset.json`中1378段原片：fit 794、development 170、calibration 171、external_validation 243。离线增强副本、正式test均不包含。开发比较/校准分区仅做固定姿态预处理，不用这些结果调主体/质量规则；新的图像人工核查队列仅从fit抽取。

固定RTMW权重、主体V2和质量阈值；32帧、23个身体/脚部点，真实帧编号与J1保持一致。质量屏蔽包含图边、翻转映射后距离超过人体框高5%、主体不确定及既有局部排除。完整候选下肢不足16帧时关闭姿态，不删除视频。分数为原始响应，不视为概率。

## 程序与输出

- `training/cache_rtmw_full.py`：完整处理、逐视频记录、暂停恢复、模型/源文件/视频指纹及缓存校验。
- `training/rtmw_runtime.py`：独立进程内设置ORT线程及卷积搜索模式，不修改已有torch、依赖源码或模型权重。18个抽查帧与原输出检测数、框、关节点一致；这不是全量数值等价证明。配置依据[ORT官方说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#cudnn_conv_algo_search)。
- `training/review_rtmw_full.py`：完成后校验1378段全部缓存，为新的训练原片生成高风险、回退和随机检查队列。
- 缓存目录：`work/rtmw_full_quality_20261211`；报告目录：`reports/rtmw_full_quality_20261211`。

缓存保存原始所有人物结果、主体处理结果、翻转结果、最终掩码与逐视频记录。已核验的48段按源指纹复用，记录来源；其他视频用新运行设置提取。保留旧的样本级排除注释，不能把它当作适用于所有视频的自动遮挡识别。

## 状态和操作

```powershell
Get-Content work/rtmw_full_quality_20261211/state.json
```

暂停（下一段开始前退出，已完成视频不重跑）：

```powershell
New-Item -ItemType File -Path work/rtmw_full_quality_20261211/pause.request -Force
```

恢复（只删除这个暂停标志文件）：

```powershell
Remove-Item -LiteralPath work/rtmw_full_quality_20261211/pause.request
& 'C:\FitGuide\work\video-python312\Scripts\python.exe' -B -u training/cache_rtmw_full.py
```

已完成记录将校验后复用；源视频、模型、规则或旧缓存被改变时停止，不静默混用。`runner.lock`为系统文件锁，进程退出后自动释放，不通过删除锁文件抢占运行。

全部缓存完成时状态为`cache_complete_pending_review`，不表示骨架已验收。随后运行：

```powershell
& 'C:\FitGuide\work\video-python312\Scripts\python.exe' -B -u training/review_rtmw_full.py
```

审核队列选择32段新的fit来源组，覆盖两类，包含自动回退、高风险候选与随机片段。标签不显示在核查图中。图像核查完成前，`fusion_training_allowed=false`和`formal_training_ready=false`维持不变。

程序检查不能替代关节真值；自动候选率、掩码覆盖率和翻转一致性均不是定位准确率。必须单独说明已查看的图像范围、未覆盖的风险和按类别统计的可用率。

本轮排除注释存入报告`visual_review.json`，原始缓存保持不变。重建派生缓存：

```powershell
& 'C:\FitGuide\work\video-python312\Scripts\python.exe' -B -u training/apply_rtmw_full_review.py
```
