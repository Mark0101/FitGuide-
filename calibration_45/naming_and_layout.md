# 命名规则与目录结构

## 视频段命名

```
CAL_<受试者>_<机位>_R<序号>.mp4
```

| 字段 | 取值 | 示例 |
|---|---|---|
| 受试者 | S1 / S2 / S3 | S1 |
| 机位 | F(0°正对) / O(45°斜向) / S(75°侧面) | F |
| 序号 | R1–R5 | R1 |

例：`CAL_S1_F_R1.mp4` = 受试者 1、正对机位、第 1 段。共 45 个视频，文件名与 `assignment.csv` 的 `session_key` 一一对应（CSV 里的 key 不带 `.mp4`）。

**不写姓名**：用代号既是隐私要求，也防止标注/模型从文件名读到额外信息（红旗清单第一条）。

## 标注键

标注 JSON 的键 = `session_key`（与视频文件名去掉扩展名后一致）。例如视频 `CAL_S1_F_R1.mp4` 对应三个标注文件里同一个键 `CAL_S1_F_R1`：

```
error_knees_forward.json : {"CAL_S1_F_R1": [...], ...}   # A 膝前移
error_knees_inward.json  : {"CAL_S1_F_R1": [...], ...}   # B 膝内扣
error_shallow_squat.json : {"CAL_S1_F_R1": [...], ...}   # C 浅蹲
```

值为时间段列表 `[[起秒, 止秒], ...]`；该段没有这种错误写 `[]`。格式完全对齐 Fitness-AQA（`faqa/labels/.../Labels/*.json`）。

## 推荐目录结构（采集完成后）

```
calibration_45/
├── generate_assignment.py       # 随机化生成器
├── assignment.csv               # 45 段 × 4 take 分配表
├── 录制备忘单.md                 # 现场打印版
├── naming_and_layout.md         # 本文件
├── labels_prefill/              # 预填标注（按实际视频微调后另存为 labels/）
│   ├── error_knees_forward.json
│   ├── error_knees_inward.json
│   ├── error_shallow_squat.json
│   └── splits/{train,val,test}_keys.json
├── videos/                      # 45 段原始 mp4（不入库，体积大）
│   └── CAL_S1_F_R1.mp4 ...
├── labels/                      # 微调后的最终标注（复制 prefill 后改时刻）
│   ├── error_knees_forward.json
│   ├── error_knees_inward.json
│   ├── error_shallow_squat.json
│   └── splits/{train,val,test}_keys.json
└── skeleton/                    # skeleton/extract.py 产出
    ├── CAL_S1_F_R1.npz ...
    └── manifest.json
```

`videos/` 原始视频与 `skeleton/` 骨架体积大，不提交 git；`assignment.csv`、`labels_prefill/`、`labels/`、`splits/` 要提交（小而关键，是复核依据）。

## 与现有训练工具衔接

`skeleton/dataset.py` 的 `TASKS` 现为：

```python
TASKS = {
    "knees_forward": "error_knees_forward.json",
    "knees_inward":  "error_knees_inward.json",
}
```

标定集接入时增加一行（本次方案不改现有代码）：

```python
    "shallow_squat": "error_shallow_squat.json",
```

并把数据来源指向 `calibration_45/labels/` 与 `calibration_45/labels/splits/`（现有 `DATASET_ROOT` 指向 Fitness-AQA，需新增一个开关指向标定集；不要在 Fitness-AQA 路径上覆盖文件）。
