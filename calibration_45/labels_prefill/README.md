# 标注预填说明

本目录文件由 `generate_assignment.py` 生成，按随机化表**预填了错误时间段的预计时刻**，不是最终标注。

## 怎么用

1. 把本目录复制到同级 `calibration_45/labels/`。
2. 对着每段实际视频，把每个错误 take 的 `[[起, 止]]` 微调到错误真实起止（覆盖下蹲-上起主体，不要把站立帧算进去）。
3. 一个 take 做两次同类错误 → 同一键的列表写两个时间段。
4. 该段没有这种错误 → 写 `[]`，但键必须保留。
5. 双人独立标注，起止差 >0.3s 的段复看一致。

## 三个文件

| 文件 | 任务 | 错误类型 |
|---|---|---|
| `error_knees_forward.json` | 膝前移 | A |
| `error_knees_inward.json` | 膝内扣 | B |
| `error_shallow_squat.json` | 浅蹲 | C |

## 划分文件

`splits/{train,val,test}_keys.json` 按段给出（27/9/9），两两交集为 0。训练时直接读，**禁止重划、禁止按帧/window 随机**。
