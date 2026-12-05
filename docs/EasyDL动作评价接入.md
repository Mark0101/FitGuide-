# EasyDL 动作评价接入

2026-12-04 更新：已增加 KIE、KFE、Elbow、Knees 四个视频分类接口的代码、配置和三动作选择入口，待填写发布后的真实配置。深蹲、推举视频上限10秒，划船仍为90秒。当前按测试版跑通链路，详见 [四个视频模型接入](EasyDL四个视频模型接入.md)。以下为原图像接口的行为说明。

当前接入一个图像分类 API，六个标签必须为 `SS_error`、`SS_noerror`、`TorsoAngle_error`、`TorsoAngle_noerror`、`Lumbar_error`、`Lumbar_noerror`。

2026-11-27 已完成少量真实图片、三段视频与保存流程验证，模型质量尚未验收，详见 [真实接口验收记录](EasyDL真实接口验收记录.md)。

图像 API 支持杠铃深蹲（SS）和杠铃划船（TorsoAngle、Lumbar）；肩上推举使用新增视频 API。模型在百度推理，后端负责解码、转换、抽帧、汇总与保存，小程序只访问后端。

## 本地启动

1. 在 EasyDL 发布公有云 API，等待已发布，给应用开通该模型调用权限。
2. 在启动 Python 的同一个终端中设置以下环境变量；密钥不要提交到仓库、截图或发到聊天里。也可用 `run_fitguide.py --configure-quality` 交互输入，密钥输入隐藏。

```powershell
$env:EASYDL_QUALITY_API_URL='填写服务详情中的完整 HTTPS 地址'
$env:EASYDL_QUALITY_API_KEY='仅在本机填写'
$env:EASYDL_QUALITY_SECRET_KEY='仅在本机填写'
$env:EASYDL_QUALITY_MODEL_VERSION='填写实际发布版本号'
$env:EASYDL_QUALITY_THRESHOLD='0.8'
.\.venv\Scripts\python.exe run_fitguide.py
```

现有器械模型继续使用 `EASYDL_API_URL` 等原配置，动作模型配置相互独立。脚本不会自动读取 `.env`。`/health` 中的 `quality_model.configured` 仅说明配置齐全，不代表接口已经真实验证成功。

## 接口与判断范围

- `POST /api/analyze/image`：multipart `image`、`exercise`，支持 `squat`、`barbell_row`。单张图片不计次、不保存视频会话。
- `POST /api/analyze/video`：multipart `video`、`exercise`。最大40 MB；深蹲和肩上推举10秒以内，划船90秒以内。原图像任务最多均匀抽取12帧，新视频任务分析完整短视频。
- 原响应增加 `quality`：`provider`、`model_version`、`status`、`findings`、`frames_analyzed`、`threshold`、`calibrated`、`notice`。每项 finding 包含 `code`、`status`、`title`、`advice`、`timestamps`、`evidence_count`。
- `quality.frame_predictions` 保留所选动作范围内的每帧最高分类标签、原始置信度与时间戳；另存 `global_label`、`global_confidence` 供复核全部类别的最高分结果，不把置信度当作准确率。旧保存记录仍兼容。
- 视频返回 `session_id`，通过原 `POST /api/session/{id}/finish` 保存分析快照，重复保存不会产生重复记录。会话 30 分钟过期，记录沿用现有按用户保存方式。
- 用户先选动作，后端仅在对应标签范围内选取每帧最高分：深蹲为 SS_error/SS_noerror，划船为 TorsoAngle 与 Lumbar 的四个标签。无匹配标签时返回未知；原始分数不重新归一化，0.8 测试阈值保持不变。
- 这属于输出筛选，百度六分类模型内部仍计算全部类别，不能据此保证召回率提高。划船两项任务的标签竞争仍可能存在，也不能把多个类别分数解释成独立错误概率。更强的模型级限制需要分别配置动作模型或重新训练。
- 测试阈值为 0.8；视频至少两帧出现同类高分 error 才提示。没有任何高分 error 且至少两帧对应 noerror，才显示该项抽样未检出；其余为 uncertain。图片只需要一帧。
- noerror 只针对对应错误，不代表整个动作正确。当前版本始终标为未校准；须记录独立样本误报、漏报后再调整阈值，不用测试集调参。
- `repetitions` 为 null，不推断次数、损伤、严重程度或整体分数。低置信度不等于正确。接口失败返回明确 HTTP 错误，不降级成规则结论。
- 暂时保持一次分析一份媒体；分类请求之间至少间隔 1 秒。Token 过期最多刷新后重试一次。视频抽样可能漏掉短暂错误，真实验证之前不能宣称准确率达标。

临时视频随请求结束删除，抽帧只在内存中处理，不保存原画面。用户取消等待不会保证服务器立即停止已发出的百度请求，可能仍消耗额度。

## 验证与服务器部署

自动测试使用模拟返回，不消耗百度额度：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_quality_api.py
node tests/miniprogram_quality_test.js
```

发布后先验证已知标签图片，再验证现有视频：记录每项真实标签、预测、时间戳、漏报、误报、耗时和模型版本。另测错误密钥、额度不足、错误模型、超时、重复保存。真实验证尚未完成。

后端部署继续使用 `deploy/README.md`、环境模板和现有打包脚本。部署包自动包含 backend 新增 Python 文件。到服务器再填写真实变量，开启生产微信登录，配置 HTTPS 和 request/uploadFile 合法域名。小程序只改为自有服务器地址，无需放入百度密钥。

官方接口说明：https://ai.baidu.com/ai-doc/EASYDL/Sk38n3baq
