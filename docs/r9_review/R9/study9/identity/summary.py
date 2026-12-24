from pathlib import Path
import json
here=Path(__file__).resolve().parent
s=json.loads((here/'identity.json').read_bytes())
lines=['# 跟踪中断后的多人身份压力测试','','本测试复用 R8.1 的 VerifiedStation、MOT15 四段行人录像及本机 RTM 检测缓存。共 1257 个采样帧、3645 个候选框，采样频率固定为 7.5 Hz。框、衣着色彩直方图及姿态可用性来自缓存，重新计算可用框的人体关键点。未训练，不持久化关键点。','','| 匹配 IoU | 初始化 | 统计范围 | 选中人帧 | 原人 | 其他人 | 未匹配 | 目标不在标注内 |','|---|---|---|---:|---:|---:|---:|---:|']
for th in ('0.5','0.3'):
    for mode,desc in [('first','每人一次'),('spaced','间隔重启')]:
        a=s[th][mode]['total']
        for group,label in [('stable','窗口外'),('return_frame','返回首帧'),('after_gap','恢复后 0.6 秒'),('same_generation','其中同代'),('generation_change','其中变代')]:
            c=a[group]
            lines.append(f"| {th} | {desc} | {label} | {c['selected']} | {c['correct']} | {c['other']} | {c['unmatched']} | {c['absent']} |")
lines += ['','## 解读','','- 主要口径为 IoU 0.5、每人仅初始化一次。间隔重启和 IoU 0.3 是敏感性检查，结果不能相加。间隔重启在同一身份下每隔至少两秒取下一个可用初始帧，旧试验先终止，避免重复计数。','- 使用 GT 及检测框 IoU 贪心一对一匹配，仅在选择首次无歧义且姿态可用的目标和事后评估时使用身份。选择器不会读取身份标注。首帧排除，目标末次出现后继续观察至多一秒。','- 经一次或多次拒选后重新输出，或者代号改变，开始 0.6 秒恢复窗口，再次中断则从下次输出重新计时。返回首帧是窗口的子集。每帧只归入最近一次恢复类型。分母仅含已选中人帧，未匹配不能视作正确，目标不在标注内与其他列有交叉。','- MOT15 包含行人移动、离场、交叉和相机运动，固定站位假设可能失效。结果只能反映身份误配风险，不能推算健身场景误报率或判定 R9 纠正准确度。相邻帧彼此相关，少量恢复不能证明安全。禁止基于该测试直接删除 after_gap 保护。','','## 复现','','参数依次为 R8.1 的 base 目录、MOT15/train、base/lock/cache.py 生成的缓存目录及新结果文件。四段名称见 identity.json。','','~~~powershell','python mot_gate.py ./base ./MOT15/train ./cache ./identity.json','python summary.py','~~~','']
(here/'README.md').write_text('\n'.join(lines),encoding='utf8')
