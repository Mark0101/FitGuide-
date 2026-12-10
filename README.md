# FitGuide 0.6 · 双项目参考整合升级版

保留实时动作纠正、上传视频复盘和原图片/视频云端评价，在 0.5 版基础上参考 FitnessCoach 与 KineCue 的实际源码完善训练流程。参考文件、提交版本和许可证核对见 [整合说明](docs/参考仓库整合说明.md)。新增实现由本项目独立编写。

## 这次增加的功能

- **训练前状态选择**：状态良好 / 今天轻一点 / 时间有限。开始前显示本次动作数和组数；轻量训练保留约三分之二组数（向上取整），时间有限时每个动作练一组。调整仅作用于本次训练，属于可选择的程序安排。
- **实时骨架**：预览叠加可见关节，突出当前监测关节链，可关闭、切换镜像和做 0/90/180/270° 校正。淡绿色表示正在跟踪，暖橙色表示复核提示，颜色不代表动作正确。
- **分阶段反馈**：按动作显示下蹲、起身、推起、抬臂、回落等阶段、参考行程、关键点置信度与延迟。相机页训练计时在暂停时停止，分析时间轴仍保留真实间隔。
- **动态视角处理**：三维关节角度适应慢速朝向变化；多个小转动累计成为快速转向时，也会中断当前未完成动作并重新确认起始位。中等视角漂移时暂缓躯干倾斜检查。
- **旧反馈过期**：即使下一次请求卡住，旧骨架、文字和语音也会在对应画面超过 1.5 秒后清除。
- **组数衔接**：目标计数及完整、可评价的往返次数都达到目标后自动结束本组并复盘。硬拉会等还原后再结束；下一组保留休息倒计时，证据不足可重试。
- **逐次复盘**：实时与上传使用同一引擎，分别估计下放、发力和转折停顿时长。组后给一个有记录依据的“下一组重点”，上传视频仍可点击回看片段。

## 保留的功能

| 入口 | 范围 |
|---|---|
| 实时纠正 | 深蹲、硬拉、卧推、哑铃侧平举、引体向上；手动选动作 |
| 动作评价 → 本地逐次复盘 | 同样五动作，最长 90 秒 / 40 MB 视频，无需第三方密钥 |
| 动作评价 → 原云端专项评价 | 深蹲、杠铃划船、肩上推举；保留原图片/视频接口，需原 EasyDL 模型 |
| 其他 | 器材识别、计划、原示范视频、计数、微信登录、记录、部署配置 |

原云端深蹲/推举视频仍限 10 秒，划船限 90 秒。器材识别沿用原 EasyDL 配置；没有引入新的大模型服务、收费接口或示范视频。

## 电脑启动与手机连接

建议解压到纯英文路径，例如 `C:\FitGuideUp`。需要 64 位 Python 3.11、微信开发者工具；Node.js 仅用于前端测试。在项目根目录打开 PowerShell：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_fitguide.py --lan --local-miniapp
```

1. 电脑和手机连接同一 Wi-Fi，保持后端窗口打开。
2. 微信开发者工具导入解压后的项目根目录（有 `project.config.json`），使用团队自己的 AppID。
3. `--local-miniapp` 会修改当前副本的 `miniprogram/config.js`，使其连接本机服务。重新编译，在连接设置填写启动窗口打印的地址和密钥，测试连接。
4. 真机调试扫码 → 实时纠正 → 选动作 → 打开相机 → 开始训练。骨架与前置预览左右相反时，暂停后切换“骨架镜像”。
5. 视频上传在“动作评价 → 本地逐次复盘”；原图片/视频评价在“原云端专项评价”。

本地调试按微信开发者工具的局域网设置处理域名校验。正式发布需要团队 AppID、隐私声明、合法 HTTPS 域名及服务器部署；本次没有更新线上服务或发布体验版。

**手机负责采集和展示，模型运行在所连接的电脑/服务器上。** 健康检查应显示 `version=0.6.0`、`realtime_coaching.available=true`。

压缩包默认保留原团队线上连接；未使用 `--local-miniapp` 时可能连接旧服务器。`config.production.example.js` 可恢复正式连接；升级正式环境需一起更新完整后端与小程序。

## 评价范围

本版是角度与时序规则原型，参考阈值尚需教练标注视频校准。当前检查活动幅度、快速下放、可见的双臂角度差，以及部分动作相对起始位的躯干倾斜。不提供综合分数，不判断负重、脊柱安全、杠铃触胸或下巴过杠。证据不足明确保留未知。

单目模型仍受遮挡、多人背景、低照度和运镜影响；本次测试验证程序行为，尚未给出真实五动作纠正准确率。建议先用稳定机位，再测试斜向与慢速运镜。详见 [规则和接口](docs/实时纠正与视频复盘说明.md)。

记录保存评价文字和时间点，上传临时文件处理后清理。分段回放使用本次手机选取的视频，历史记录不保存原视频。相机页训练计时与后端分析时间轴分别显示。

## 验证

2026-12-08：Python 回归 79 项（77 通过、2 项 Linux 专属测试跳过），9 组 Node 测试通过；真实 Uvicorn + MediaPipe + RGBA 帧接口 + MP4 上传解码通过。详见 [验收记录](docs/升级验收记录.md)。尚未在用户 iOS/Android 微信上实测相机、Canvas 对齐和网络表现。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_reference_integration.py"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_realtime_coach.py"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_local_video_routes.py"
Get-ChildItem tests -Filter 'miniprogram*test.js' | ForEach-Object { node $_.FullName }
```

真实服务冒烟脚本：`python tests/smoke_test.py <全身姿态测试图路径>`。静态测试图及其编码视频保持零完整往返，不当作完成健身动作。

新增核心文件：`backend/coach_config.py`、`backend/view_tracker.py`、`miniprogram/lib/pose-overlay.js`、`miniprogram/lib/readiness.js`、`miniprogram/lib/active-clock.js`。原分支说明保存在 `docs/原分支README.md`。
