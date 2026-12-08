# 四个视频模型接入：先跑通测试版链路

2026-12-04：按当前计划先完成接入与部署准备，不以模型效果验收作为本轮联调的前置条件。所有结果保留测试版、未校准提示，不宣称识别准确率已达标。

## 百度发布时填写的地址

发布页面若已显示 `https://aip.baidubce.com/rpc/2.0/ai_custom/v1/video_cls/`，下面的输入框只填写后缀。

| 模型 | 用户提供的模型 ID | 接口后缀 | 后端地址变量 |
|---|---|---|---|
| KIE | 737377 | fitguidekiev1 | EASYDL_KIE_API_URL |
| KFE | 737395 | fitguidekfev1 | EASYDL_KFE_API_URL |
| Elbow | 737396 | fitguideelbowv1 | EASYDL_ELBOW_API_URL |
| Knees | 737398 | fitguidekneesv1 | EASYDL_KNEES_API_URL |

例如 Elbow 完整地址为 `https://aip.baidubce.com/rpc/2.0/ai_custom/v1/video_cls/fitguideelbowv1`。
用户已提供四个完整 URL，均与上述后缀一致。每个模型分别发布为公有云视频分类服务，再为应用授予相应服务的调用权限。以实际服务详情中的完整 URL 为准；修改了后缀也可直接配置，无需改代码。

模型版本号不是该视频 API 的调用必填参数，只用于我们保存记录时追溯。当前服务列表没有展示正式版本，配置暂用 `unversioned` 明确表示未知，不阻断联调。截图中的模型 ID 和 URL 后缀里的 `v1` 都不等同于正式模型版本。之后若找到版本信息，再更新记录即可。

## 当前调用关系

| 用户选择 | 输入 | 后端检查 |
|---|---|---|
| 杠铃深蹲 | 10 秒以内视频 | 原图像 API 抽帧检查 SS；两个视频 API 分别检查 KIE、KFE |
| 杠铃划船 | 图片或 90 秒以内视频 | 原图像 API 检查 Lumbar、TorsoAngle |
| 肩上推举 | 10 秒以内视频 | 两个视频 API 分别检查 Elbow、Knees |
| 杠铃深蹲 | 图片 | 只检查 SS；KIE、KFE 需要视频 |

用户只选择动作并上传一次，请求仍为 `/api/analyze/video`。深蹲和推举视频上限为10秒，首版不自动截取长视频。后端将完整短视频转为无音轨 H.264 MP4，保留播放速度，检查转换前后时长及 base64 后的大小。上传文件上限仍为40 MB。
视频调用按[百度官方 API](https://ai.baidu.com/ai-doc/EASYDL/9k38n3g78)发送 `video` 和 `top_num=2`。服务器安装 `requirements.txt` 时一并安装 `imageio-ffmpeg`，无需研究模型权重。

## Key 怎么配置

可以用同一个百度应用授权这四项服务，此时只需一组 API Key、Secret Key：

```text
EASYDL_VIDEO_API_KEY=服务器上填写
EASYDL_VIDEO_SECRET_KEY=服务器上填写
```

四个模型各有自己的 URL。`EASYDL_<任务名>_MODEL_ID` 保存用户截图中的模型 ID；`EASYDL_<任务名>_MODEL_VERSION` 可留空或设为 `unversioned`。任务名使用 `KIE`、`KFE`、`ELBOW`、`KNEES`，见 `deploy/fitguide.env.example`。模型 ID 不参与视频请求，只作为独立的元数据保存在状态与评价快照中。
若分别使用不同应用，可设置每项 `EASYDL_<任务名>_API_KEY`、`EASYDL_<任务名>_SECRET_KEY`，它们优先于公共 Key；公共 Key 不能覆盖已有的专属 Key。
每项测试阈值默认为0.8，可用 `EASYDL_<任务名>_THRESHOLD` 单独配置，必须大于0.5且不超过1。置信度不是准确率，本轮没有根据测试视频调阈值。

### 本地 Windows 联调

安装 `requirements.txt` 后，在项目根目录运行：

```powershell
python run_fitguide.py --configure-video-quality
```

先隐藏输入同一应用的一组 Key／Secret，再依次确认四项 URL；这些 URL 已按用户提供的地址预填，直接回车即可。版本号找不到时也直接回车。若使用不同应用，预先配置各任务专属环境变量，它们仍优先于公共凭证。
原图像模型仍通过既有环境配置或同时添加 `--configure-quality` 输入。输入只用于本次服务进程，不写入小程序、仓库或聊天。输入框不显示字符或星号属于正常现象；粘贴后按回车确认。

### 服务器配置

代码更新和依赖安装完成后，可用同一组获授权的应用凭证：

```bash
sudo python3 /opt/fitguide/deploy/configure_quality.py --video
```

该命令隐藏输入凭证，分别填写四个 URL，版本可直接回车，保留原图片模型、模型 ID 及其他环境设置，并重启服务。不同应用的专属 Key 在 `/etc/fitguide/fitguide.env` 中填写；配置文件继续保持600权限。若是更新旧环境文件，可从示例补上四项 `_MODEL_ID`，但缺少 ID 不影响调用。
Nginx 使用更新后的 `deploy/nginx.conf`，分析响应等待260秒；小程序单次分析等待240秒。仍然一次分析一份媒体，尚未引入后台任务队列。

## 结果与联调检查

- 两个视频任务独立返回，允许同一视频同时出现两种错误。一项 noerror 不会清除另一项错误。
- 每项只接受对应的 `_error`／`_noerror` 标签。低分、缺配置或调用失败不解释为动作正确。有其他成功结果时，失败项返回 uncertain；全部服务失败返回明确错误。
- 视频分类不定位具体发生帧。`segments` 表示已分析视频范围，不作为错误发生起止点；`timestamps` 留空。
- `quality.model_versions` 保存各项版本，`quality.clips_analyzed` 表示分析的短视频数量；置信度不重新归一化。
- 原视频和转换文件随请求结束删除；通过 `/api/session/{sid}/finish` 保存评价快照、版本与建议，复盘和历史继续使用原流程。
- `/health` 的 `quality_model.video_models` 分别显示四项配置状态，不含Key。configured 仅表示配置齐全，实际可用性待发布后调用验证。
- 先测三个动作的选择、上传、提示、两错并存、保存、历史、复盘，以及错误密钥、额度不足和超时。此处是功能联调，不等同于动作质量效果验收。

已有图像六分类模型仍有 Lumbar／TorsoAngle 标签竞争的限制，本轮没有改为两个独立图像模型。Elbow 保持肘部位置复核提示，不编造具体角度与方向的纠正要求。推举尚无本地动作示意素材，仅加入上传评价入口。

本轮先完成代码和本地模拟测试，随后按用户要求更新既有测试服务器；具体执行记录见文末。小程序公开网络接入和上传由用户继续完成。

## 2026-12-04 四次真实接口连通检查

经用户明确授权，复用服务器上已有图像应用的凭证，向四个已提供的视频服务各发送一次现有训练预览视频。此项只检查权限、协议与标签对应关系，不评价准确率；未更改线上配置。

| 接口任务 | HTTP | 实际返回类别 | 结论 |
|---|---|---|---|
| KIE | 200 | KIE_noerror、KIE_error | 权限与标签对应正常 |
| KFE | 200 | KFE_error、KFE_noerror | 权限与标签对应正常 |
| Elbow | 200 | Knees_noerror、Knees_error | 任务标签不匹配，需要复核云端训练／发布关联 |
| Knees | 200 | Knees_noerror、Knees_error | 权限与标签对应正常 |

本地Elbow完整版已复核：Elbow_error共407段、Elbow_noerror共1174段；Knees完整版为Knees_error共534段、Knees_noerror共1040段。没有把Knees返回值重命名成Elbow。
用户截图确认名为Elbow的数据集实际含Knees标签和1574段视频。用户随后明确决定暂不重训，先保留现有四个接口跑通测试版链路。
Elbow接口返回Knees类别时，该项显示“暂时无法判断（模型待更新）”，状态为uncertain和pending_replacement，不生成肘部错误建议；Knees结果照常独立返回，上传、保存、历史、复盘不受此项影响。不会把Knees返回值重命名成Elbow。
后续正确Elbow模型发布后，更新EASYDL_ELBOW_API_URL和EASYDL_ELBOW_MODEL_ID，正式版本若已知则同时更新，再重启后端即可；若应用权限变化则更新对应应用凭证。代码保持期待Elbow_error／Elbow_noerror，正确接口返回后自动恢复该项判断。
详细脱敏记录：`reports/video_live/2026-12-04-existing-application-probe.json`。原有凭证可访问这四项服务，不必为当前权限检查重新输入Key；后续更换凭证时再使用隐藏输入。

## 2026-12-04 测试服务器更新与分工

按用户“先这样接入、不等重训”的要求，已将四模型接入代码和配置更新到现有测试服务器。复用原有、已确认有权限的应用凭证，密钥仅在服务器内处理。源码和原环境文件已备份，可回滚；没有更改持久训练记录、实际Nginx配置、微信配置或公网端口。

- 本地32项后端测试通过，小程序上传、复盘和网络模拟检查通过。
- 更新前在服务器隔离副本中生成合成视频，并模拟模型返回；深蹲、划船、推举三动作的上传、结果、保存、幂等保存和历史读取均通过。推举中Elbow明确为pending_replacement，Knees正常独立返回。
- 隔离模拟不请求百度；之前获授权的4次真实视频接口检查没有重复。模拟记录不写入正式数据目录。
- 更新后真实服务的`/health/live`、带认证的`/health`及`/api/exercises`检查通过，四视频模型均显示configured。该状态表示配置已载入，不表示Elbow已是正确模型或精度已达标。
- 模型版本仍为unversioned；Elbow实际模型待后续重新训练并更换接口。
- 脱敏更新记录：`reports/video_live/2026-12-04-server-integration.json`。

**分工：Agent负责模型接口和后端链路；用户负责HTTPS、微信request/uploadFile合法域名和新版体验版上传。** 后端继续监听服务器本机`127.0.0.1:8000`，Nginx反向代理到该地址。
公开体验版配置时，同时按`deploy/README.md`填写微信AppID、AppSecret及会话密钥，切换服务端`FITGUIDE_ENV=production`，小程序改为实际HTTPS的`BASE_URL`和`AUTH_MODE=wechat`；当前服务器原测试认证模式未被本轮更改。
