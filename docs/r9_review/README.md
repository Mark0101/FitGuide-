# FitGuide R9 · 单手机深蹲前倾复核

这是 2026-12-21 的研究快照。[完整实验报告](R9/00_R9_前倾复核与对比.md)说明了 R8.1 的视角判断与跟踪中断如何影响前倾提醒。此目录保留 125 个 Python 源文件、许可说明与汇总指标。没有改动小程序或线上后端。

## 如何看结果

**R9 新增的是待人工复核的时间点。** 界面仍沿用 R8.1 的提醒。下表中的候选包含已有提示。同一段录像分别运行两种模式，结果不能相加。

| 斜侧面前倾 | 验证组检出 / 15 | 验证误报 | 历史组检出 / 25 | 历史误报 |
| --- | ---: | ---: | ---: | ---: |
| R8.1 可提示 | 0 | 0 | 1 | 0 |
| R9 严格复核 | 4 | 1 | 6 | 0 |
| R9 单人录像扩展复核 | 7 | 1 | 8 | 0 |

历史组单人模式新增 7 次检出集中在同一人，验证组新增 7 次也集中在另一人。验证组的 1 次误报依据未逐次核验的默认零标签。历史组反复用于研究，无法据此判断陌生用户上的收益。单人扩展仅适用于已确认只有一名练习者的录像。

- [实时入口](R9/phone_live_9.py)、[弱框核查](R9/evidence9.py)、[跟踪恢复确认](R9/confirm9.py) 和 [视角训练](R9/train_view9.py) 是主要代码入口。
- [组合指标](R9/study9/combined_metrics.csv) 比较视角和二次确认。[分步实验](R9/study9/metrics.csv) 使用原视角规则。[视角对照](R9/study9/view_guard.csv) 按已锁定采样点计数。
- [四段 CPU 回放](R9/study9/bench9.json) 每种模式共 1,287 个采样点。R9 单步 P95 约 55 毫秒，二次确认另等 133–200 毫秒。未计手机传输及渲染。
- [多人身份压力测试](R9/study9/identity/README.md) 与 [跟踪中断核查](R9/study9/gap/读我_中断复核.md) 说明了保留降级策略的原因。

## 在仓库中核对

在仓库根目录使用 Python 3.10 或更高版本执行下面的命令。仅用标准库检查源码清单和汇总指标的算术一致性，不运行视频推理。

~~~powershell
python docs/r9_review/verify.py
~~~

## 使用组内完整包

按[团队协作约定](../../CONTRIBUTING.md)，权重、原始数据、逐人评测记录、训练缓存及完整压缩包留在组内。请使用已取得的 R9 原始研究包或同日技术交接包。以下命令将原始包恢复到一个全新的本地目录。脚本检查原包哈希、291 个清单条目，并比对源码。比对时忽略 CRLF 与 LF 的差异和文件末尾的空行。

~~~powershell
$zip = Join-Path ([Environment]::GetFolderPath('Desktop')) 'FitGuide_R9_单手机深蹲前倾复核_2026-12-21.zip'
$out = Join-Path $env:LOCALAPPDATA 'FitGuide\r9-20261221'
python docs/r9_review/verify.py --archive $zip --out $out
Set-Location $out
python -m pip install -r base/requirements-live.txt
python check9.py
python check_81.py
python adaptive/test_adaptive.py
~~~

恢复出的副本是冻结版本，只用于复现。若另行修改源码或训练权重，请在研究副本中明确指定新路径，特别注意 bench9.py 默认通过 load9() 读取 study9/view_weights.json。详见[运行与复现](R9/R9_运行与复现.md)及[数据来源](R9/sources/数据来源.md)。

## 下一轮建议

历史组单人模式仍漏掉 17 次前倾。按处理阶段分解，6 次没有对应事件，6 次原模型未命中，5 次模型命中后被拦截。建议分别测量最低段事件覆盖、跨人前倾评分及身份连续性。保留按人分组和额外报警计数，使用新受试者检验组内动作质量改变时的响应。
