# 魔搭 Notebook：KFE 视频训练

这一版准备的是可检查、可修改的监督学习实验，不是 Fitness-AQA 论文的完整复现。仅使用已有 KFE 数据，不改动线上接口，也不读取官方测试视频。

## 上传位置与文件

在魔搭进入“我的 Notebook”，创建或启动支持 PyTorch 的开发环境。将以下两个文件上传到 Notebook 文件区的 `/mnt/workspace`，不用创建公开数据集，也不用在模型广场上传模型：

- `KFE_ModelScope.ipynb`：逐格运行的中文操作本。
- `KFE_ModelScope_v1.zip`：代码、标签、错误时间段及 1,378 段已有视频，约 750 MB。

本地文件生成到 `data/exports/modelscope_kfe_v1/`。保留原始 EasyDL 包；这次上传上面两个新文件即可，不用再同时上传旧的两个 ZIP。

代码和文件准备阶段可以使用 CPU 环境。正式训练需要可用的 GPU，环境内需有配套的 torch、torchvision；Notebook 会检查和打印 GPU 状态。免费资格、机型和剩余额度以账号页面为准。运行结束后在控制台停止实例，关闭浏览器不等于停止计算。

## 本轮控制的三个部分

1. **视频输入**：每个窗口按时间顺序取 16 帧，默认窗口 2 秒；保持全画面比例，补边到 160×160，避免直接中心裁掉关节。训练正样本从已标注错误附近取窗口，负样本来自明确的 noerror 视频。对同一窗口的全部帧使用相同的翻转和亮度变化。
2. **学习内容**：R(2+1)D-18 加载 Kinetics-400 视频预训练权重，训练 layer3、layer4 和分类层，以学习 KFE 的时空特征。不是从随机参数开始正式训练，也不是只训练一个固定图像特征后的分类器。
3. **训练损失与验证**：使用带类别权重的二元交叉熵，权重只由 fit 部分计算。development 选择训练轮次；calibration 选择阈值；外部验证只在冻结模型及阈值后运行。目标为错误类 P≥85%、R≥70%，目标不是已有成绩。

有错误视频中标注之外的时间不自动变成负样本。训练取样可以参考训练标签；验证预测始终按固定滑窗扫描全段视频，不根据错误标签挑选画面。视频分数取各窗口最大值，与“本段至少发生一次”的标签相对应。

这一版没有人体骨架监督、自动人体裁剪或论文的自监督对比学习。输入保持完整画面只是避免额外截断，不代表已经消除了背景干扰；是否提高效果要用验证结果判断。

## 数据划分

原有 1,135 段训练数据按来源组拆成 fit、development、calibration 三部分；原有 243 段 valid 只作为 external_validation。分组规则沿用原视频 ID 前缀，不能保证识别了全部拍摄者身份。正式测试集未打包。

`dataset.json` 保留每段视频的标签、原始错误区间、转成当前短视频时间轴后的区间、来源组、划分和 SHA-256。程序检查来源组及完全相同视频不能跨分区；这不等于已经排除了所有近重复或同一拍摄者的不同视频。

## 按 Notebook 顺序运行

1. 解包并检查依赖。不要把数据和训练输出放在临时目录。
2. 校验视频哈希和划分；先进行小规模连通检查（随机权重，仅用于检查代码）。
3. 下载官方通用视频预训练权重到持久化目录。
4. GPU 正式训练，先用默认 8 轮。显存不足时先把 batch size 从 4 改成 2；不要同时改变一大批参数。
5. 查看 loss、development AP、校准报告；不把 AP 或训练分数当召回率。
6. 最后执行一次外部验证，查看错误类精确率、召回率、F1 和混淆矩阵；不要据此外部结果反复挑参数。该 valid 在此前研究已被使用过，也不是全新独立用户验收集。

程序在每轮保存 `last.pt`、候选最佳 `best.pt` 和 `history.json`。当前版本不提供自动断点续训；已有输出目录不能覆盖。校准集上没有达到精确率条件时，阈值为 null，并明确提示未找到满足目标的阈值，不能解释成“全部动作正确”。

## 训练后保存什么

下载本次 `runs/` 子目录，包含 `best.pt`、`config.json`、`history.json`、`report.json`、`external_validation.json` 和逐视频预测。保留 `dataset.json` 与打包校验记录，才能复现同一划分。

`--smoke` 的所有结果仅用于程序检查。该模式使用随机权重和少量视频，不是已训练的 KFE 模型。模型未通过验收前不替换现有服务。训练后的推理部署、延迟和现有服务器资源需另行检查。

## 本地重新打包

```text
python -m training.prepare_kfe_modelscope
```

打包只读取已核对的 KFE train/valid 导出视频并复制到新 ZIP，不改变原始数据。源代码或说明更新后，需要生成新目录，不能继续使用旧 ZIP 假定代码同步。

官方参考：[魔搭 Notebook 使用说明](https://modelscope.cn/docs/notebook/intro)、[官方 Notebook 指南](https://github.com/modelscope/ms-cookbook/blob/main/content/chapters/chapter-04.md)、[Torchvision 视频权重](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.video.r2plus1d_18.html)。数据使用继续遵守已获得的 Fitness-AQA 许可，不把课程研究数据公开发布。
