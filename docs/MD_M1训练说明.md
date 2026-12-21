# M1：运动解耦预训练

M0已准备3422段深蹲视频：3080段SSL训练、342段SSL监控。M1学习视频表示，不预测KFE错误，也不能据M1的损失或排序比例宣称动作评价准确率提升。

## 上传到PAI

将以下三个文件放到Jupyter左侧文件区或文件中转站：

- `KFE_MD_M0_Data.zip`：M0数据，约1.1GB，保持原包。
- `KFE_MD_M1_Code.zip`：M1代码和官方Kinetics初始权重，约126MB。
- `KFE_MD_M1.ipynb`：依次执行的Notebook。

数据解压到 `/mnt/workspace/fitguide_md_m0`，代码放在 `/mnt/workspace/fitguide_md_m1`。已有KFE实验目录保持原样。Notebook会查找上传文件、校验哈希、核验3422段视频、显示真实三元组、做小规模程序检查，再启动正式预训练。复用现有PyTorch GPU环境，不重复安装torch。

## 学习目标

A来自前半周期；P是同一前半周期的独立增强；N来自后半周期。随机反转A/P这一组，或反转N，将三路整体运动方向对齐。空间变换在整段视频内保持一致，三路独立抽取变换。时间平移使用边缘补帧，既不循环跳帧，也不跨越两个半周期。

R(2+1)D-18的池化输出为512维特征，移除Kinetics分类层，全骨干参与训练。不添加姿态坐标、投影头或新损失。距离采用未L2归一化特征的欧氏距离；论文距离比损失稳定实现为 `softplus(d(A,P)-d(A,N))`。

## 设置及与论文的边界

保留论文的骨干、Kinetics初始化、每半16帧、Adam、学习率0.0001、batch size 5、20轮设置。采用完整画面等比缩放补边至112×112、Kinetics均值方差，而不是裁剪人体区域。112尺寸、补边、增强概率/幅度、SSL监控划分和按SSL损失选轮次均是本次明确规定的实现选择，不宣称完整官方复现。

增强包含水平翻转、平移/旋转/缩放、局部遮挡、模糊、颜色通道交换、时间平移。旋转±8度、平移±5%、缩放0.9–1.1；遮挡占画面3%–10%，模糊sigma为0.5–1.2，时间平移最多1个采样位置。详细概率记录在 `experiment.json` 和结果 `config.json`，不在看到KFE成绩后修改。

初始权重来自PyTorch官方：`r2plus1d_18-91a641e6.pth`。SHA256为 `91a641e6c2ab531d1aca5f4321b4d802ec5c3babc15df855cdb6e39c6a1107c8`。不使用此前已经训练过KFE的权重初始化M1。

## 进度、预算和恢复

正式目录固定为 `runs/md_seed42`。每轮打印训练损失、固定SSL监控损失、正负距离、排序比例、特征标准差；按SSL监控损失选择第1轮以后的最佳骨干，初始指标另外保留。

默认累计4小时预算，每轮结束检查，因此可能超出一轮。第一轮的进度会估算单轮耗时，实际时长由PAI GPU和解码速度决定。预算是训练程序的近似墙钟计时，不等同于云平台账单，也不会自动停止云实例。

每完成一轮保存完整模型、优化器和AMP状态；中断后重新运行正式训练单元，会从最近完整轮次恢复，未完成轮次的计算会丢失。恢复时必须保持数据、代码和模型设置一致；可提高累计 `MAX_HOURS`，不能改batch size或学习率来冒充同一训练。超过预算但未满20轮的结果应如实记为预算截断。

`smoke=true`是随机权重程序检查，绝不能用来评价或接入小程序。`rank_accuracy`仅表示三元组距离排序是否符合目标，不是健身错误分类准确率。特征标准差接近零可能提示表示坍缩；损失下降也可能只说明模型解决了预训练任务，仍需M2检验。

## 下载结果并进入M2

Notebook第8节生成reports ZIP和weights ZIP。weights保留初始骨干和所选MD骨干；M2将以它们为两组起点，使用同一KFE训练数据、分类头初始化、训练预算和校准规则。云端 `last_state.pt` 含优化器，保留它才可完整续训，可单独下载。

M0发现valid中的`37261_2`与test中的`37262_2`原视频完全相同，MD已隔离二者。M2/M3构建正式test清单时需排除`squat:37262_2`；现有历史报告不能追溯改写为新的成绩。不同ID的同一人及转码近重复尚不能保证完全独立。

## 来源

- [论文第3.2节、实验设置](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136980104.pdf)
- [论文补充材料](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136980104-supp.zip)
- [作者MD目录：当前仅README](https://github.com/ParitoshParmar/Fitness-AQA/tree/main/Code_Release/motion_disentanglement)
- [torchvision 0.18 R(2+1)D-18模型与预处理说明](https://pytorch.org/vision/0.18/models/generated/torchvision.models.video.r2plus1d_18.html)
