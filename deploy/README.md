# FitGuide 腾讯云部署准备（Ubuntu）

2026-12-04：已加入四个视频模型的配置与接入代码，待发布后填写真实 URL、版本和应用凭证。使用 `configure_quality.py --video` 可隐藏输入一组获授权的公共应用凭证，详见 [四个视频模型接入](../docs/EasyDL四个视频模型接入.md)。本轮按测试版先跑通链路。

2026-11-27 已完成云端测试部署及真实微信开发工具的视频上传、评价、保存与复盘联通，见仓库中的 [云端测试部署记录](../docs/云端测试部署记录.md)。当前没有域名，通过私有 SSH 通道测试。

动作模型密钥可在服务器网页终端执行 `sudo python3 /opt/fitguide/deploy/configure_quality.py` 隐藏输入并重启服务，不必把密钥发到聊天或 GitHub。新服务器仍需先完成下述环境准备。

目前的器材识别由服务端调用百度 EasyDL；动作照片和视频调用独立配置的 EasyDL 图像分类 API；实时画面保留现有 MediaPipe + 规则分析。`models/` 中的研究权重未接入后端，本部署包不包含它们。动作模型配置见 docs/EasyDL动作评价接入.md；真实接口链路已验证，模型质量尚未验收，先部署测试版，详见 docs/EasyDL真实接口验收记录.md。

## 发布前准备

- 建议先用 **4 核 4 GB、单个 API 进程**做小规模测试。视频分析已限制为同一时间一段；新模型的容量须在模型完成后实测。升级腾讯云轻量应用服务器套餐会关机，且套餐只支持升级，不支持降级；先确认费用和目标规格。
- 准备已解析到服务器的 API 子域名，例如 `api.example.com`。截图中的实例位于广州；中国内地轻量服务器绑定域名访问前，应按腾讯云要求完成 ICP 备案。
- 在轻量应用服务器防火墙放行 TCP 80、443；SSH 端口按管理方式开放。不要将后端 8000 端口开放到公网。
- 微信小程序后台将 `https://你的API域名` 同时加入 **request** 和 **uploadFile** 合法域名；正式版不能使用公网 IP 或 `http://` 作为 API 地址。
- 准备小程序 AppID / AppSecret，以及已发布的 EasyDL 接口地址、API Key / Secret Key。所有 Secret 只填写在服务器 `/etc/fitguide/fitguide.env`，不要提交到代码库或发到聊天中。
- 核对小程序后台隐私保护指引：动作画面上传到自有分析服务器，器材照片、动作照片及视频关键帧会再发往百度 EasyDL。只有通过隐私审核并完成真机验收后才发布正式版。

## 生成最小部署包

在项目根目录执行：

```powershell
python deploy/package.py
scp .\fitguide-server.tar.gz ubuntu@服务器IP:/tmp/
```

打包脚本只收集后端源码、依赖表和部署模板，不包含训练数据、照片、视频、研究模型、训练记录或本地虚拟环境。若本机 Python 被限制，可在其他可运行 Python 的机器上执行同一脚本。

## 首次部署

以下命令在服务器的 Ubuntu shell 中执行。示例使用 `ubuntu` 登录；其他镜像可能使用不同用户名。安装前确认 `python3 --version` 为 3.10–3.12 且服务器架构为 x86_64。

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip nginx certbot python3-certbot-nginx libgl1 libglib2.0-0
sudo mkdir -p /opt/fitguide /etc/fitguide
sudo tar -xzf /tmp/fitguide-server.tar.gz -C /opt/fitguide
sudo python3 -m venv /opt/fitguide/.venv
sudo /opt/fitguide/.venv/bin/python -m pip install -r /opt/fitguide/requirements.txt
sudo cp /opt/fitguide/deploy/fitguide.env.example /etc/fitguide/fitguide.env
sudo chmod 600 /etc/fitguide/fitguide.env
sudo nano /etc/fitguide/fitguide.env
```

将 `replace_...` 占位值替换为真实配置。用 `python3 -c 'import secrets; print(secrets.token_urlsafe(48))'` 生成 `FITGUIDE_SESSION_SECRET`。`FITGUIDE_ENV=production` 会要求微信登录配置齐全；开发环境原有本地密钥方式仍可用。

```bash
sudo cp /opt/fitguide/deploy/fitguide.service /etc/systemd/system/fitguide.service
sudo systemctl daemon-reload
sudo systemctl enable --now fitguide
curl -f http://127.0.0.1:8000/health/live
```

如果服务未启动，查看 `sudo journalctl -u fitguide -n 80 --no-pager`，重点检查依赖安装、配置格式和系统内存。服务只监听本机 `127.0.0.1:8000`，使用 `/var/lib/fitguide` 保存按用户隔离的计划和记录。

将 `/opt/fitguide/deploy/nginx.conf` 的 `api.example.com` 改为真实域名后安装代理和证书：

```bash
sudo cp /opt/fitguide/deploy/nginx.conf /etc/nginx/sites-available/fitguide
sudo nano /etc/nginx/sites-available/fitguide
sudo ln -s /etc/nginx/sites-available/fitguide /etc/nginx/sites-enabled/fitguide
sudo nginx -t
sudo systemctl reload nginx
sudo certbot --nginx -d 你的API域名 --redirect
curl -f https://你的API域名/health/live
```

部署模板将单次请求体限制为42 MB，图片上限10 MB，视频上限40 MB；深蹲、推举视频最长10秒，划船最长90秒。上传视频和转换文件分析后删除。Nginx 的 HTTPS 证书续期由 Certbot 管理，完成后用 `sudo certbot renew --dry-run` 验证。

## 小程序切换与验收

在 `miniprogram/config.js` 设置 `BASE_URL: 'https://你的API域名'`、`AUTH_MODE: 'wechat'`，重新编译并上传小程序体验版。生产模式通过 `wx.login` 向自有后端换取会话令牌；不会把 AppSecret 或 EasyDL 密钥放进小程序。微信后台 AppID 必须与服务端 `FITGUIDE_WECHAT_APP_ID` 一致。

分别用两个微信测试账号验证：照片识别、图片动作分析、短视频上传和保存、实时训练、计划与记录互相隔离。再用真实手机测 10–30 秒视频的响应时间，观察腾讯云控制台 CPU、内存和磁盘曲线；若视频超过小程序等待时间，再改为异步任务。新动作模型接入前，应先测模型加载后的常驻内存、单次推理时间和结果可靠性。

参考：[腾讯云升级实例套餐](https://cloud.tencent.com/document/product/1207/51730/)、[轻量服务器 ICP 备案](https://cloud.tencent.com/document/product/1207/45756)、[实例监控](https://cloud.tencent.com/document/product/1207/46856)、[微信小程序网络要求](https://developers.weixin.qq.com/miniprogram/dev/framework/ability/network.html)。
