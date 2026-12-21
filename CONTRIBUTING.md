# FitGuide 团队协作与首次上传

## 当前开发版本

仓库地址：`https://github.com/Mark0101/FitGuide-.git`。当前小程序 UI 对应体验候选版本 **0.4.1**，开发基线使用 `main`。本次已整合原功能分支与远端主分支的源码，后续任务从更新后的 `main` 创建开发分支。先保存自己的未提交改动，再通过 GitHub Desktop Fetch / Pull 同步。

每次进入均先选训练等级，首次填写资料后进入主页，之后可在个人信息中修改。四个底栏入口为开始训练、视频评价、健身记录、个人信息。详见 [UI 改版与体验验收](docs/UI改版与体验验收.md)。

小程序默认配置为`https://api.myfitguide.cn`和微信登录模式。使用真实接口需要有此小程序的开发／体验权限；在微信公众平台加入对应成员后，用自己的微信账号登录。AppID、模型ID和接口URL可以随源码共享，AppSecret、百度Key及登录令牌不在仓库中。

只开发页面时，按下方步骤导入`miniprogram`。需要本地后端时，在自己的开发分支将`miniprogram/config.js`改为`BASE_URL: 'http://127.0.0.1:8000', AUTH_MODE: 'local'`，再运行本地服务；真机开发使用`--lan`及终端显示的局域网地址。不要将临时本地连接配置覆盖团队默认HTTPS配置。

动作上传当前有三项：杠铃深蹲、杠铃划船、肩上推举。深蹲和推举视频最长10秒，划船最长90秒；Elbow暂作“模型待更新”项，后续再换正确模型。详细状态见[四个视频模型接入](docs/EasyDL四个视频模型接入.md)和[HTTPS部署记录](docs/HTTPS与微信体验版部署记录.md)。这些记录说明功能联通范围，不代表模型精度已验收。

已包含页面运行所需的插画、启动图集和音效；`design/`预览稿、动画导出帧、训练数据、权重、真实媒体、报告及本机环境保留在本地。前端与一般后端开发无需下载Fitness-AQA。

## 第一次发布：登录后再操作

本地仓库的默认分支为 `main`。下面是首次发布步骤；如果仓库已经发布，组员直接从“同学第一次运行”开始。提交需要使用你自己的 GitHub 提交身份，不使用临时或虚构姓名邮箱。

推荐用 GitHub Desktop 完成首次上传，不用在网页中拖入整个文件夹：网页上传不会应用本机 `.gitignore`。

1. 安装 GitHub Desktop，登录自己的 GitHub 账号，并按提示配置 Git 提交显示名和邮箱；显示名可用昵称，邮箱可使用账号的 GitHub 隐私邮箱。不要把密码、验证码或访问令牌发给别人。
2. 选择 **File → Add local repository**，添加现有项目目录。本机可以使用 `C:\FitGuide`，它与桌面的项目目录指向同一份文件。不要在项目里再创建一层仓库。
3. 查看 Changes，确认包含源码、测试、说明和模板，不包含 `data/`、`models/`、`reports/`、`.venv/`、`python310/`、真实密钥及训练记录。
4. 首次提交说明填 `Initial project source and collaboration setup`，点击 **Commit to main**。
5. 点击 **Publish repository**，仓库名称建议 `FitGuide`，保留勾选 **Keep this code private**，确认账号后发布。
6. 网页打开仓库，在 **Settings → Collaborators → Add people** 中邀请同学；同学接受邀请后即可协作。

不必提前在网页创建仓库。如果已经创建，请保持仓库为空，不额外生成 README、.gitignore 或 License，再由我们配置远程地址。当前没有替你们决定开源许可证，先按私有项目协作。

官方参考：[添加现有仓库](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-a-repository-from-your-local-computer-to-github-desktop?platform=windows)、[发布现有项目](https://docs.github.com/en/desktop/adding-and-cloning-repositories/adding-an-existing-project-to-github-using-github-desktop?platform=windows)、[邀请协作者](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)。

## 同学第一次运行

1. 接受仓库邀请，在 GitHub Desktop 中 Clone 仓库。Windows 建议放在纯英文路径，例如 `C:\Projects\FitGuide`。
2. 安装 64 位 Python，建议 3.11；每台电脑自行创建虚拟环境，不复制别人的 `.venv` 或 `python310`。
3. 在项目根目录运行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_fitguide.py
```

4. 按 README 用微信开发者工具导入 `miniprogram` 文件夹。默认使用团队HTTPS服务；如需本地调试，按本页当前版本说明切换为local配置，手机开发使用`--lan`。
5. EasyDL 密钥和微信 AppSecret 各自在本机或服务器配置；仓库只保留占位模板。AppID 是项目标识，不等于 AppSecret。

新电脑若只开发页面和后台，不必安装时序训练依赖或下载 Fitness-AQA。研究环境见 [研发状态与本地数据](docs/研发状态与本地数据.md)。

## 日常分支流程

每个任务使用一个分支，例如 `feature/upload-validation` 或 `fix/quality-status`。

1. 在 `main` 上 Fetch / Pull 最新代码，再创建任务分支。
2. 完成一项可说明清楚的修改，运行相关检查，再 Commit / Push。
3. 创建 Pull Request，写清“改了什么、如何验证、有哪些限制”。
4. 由另一位同学检查后合并到 `main`；大家同步后再开始下一项任务。

不要两个人同时在同一工作目录里工作，不通过复制整个文件夹相互覆盖代码。不强制推送或随意重写团队已有提交。接口变更先约定动作 ID、返回字段、拒评状态；同一次修改更新调用方和相应测试。

## 按改动范围检查

后端规则与器材模块（安装根目录依赖后）：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_auth.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_equipment.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_pose.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_quality_api.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_video_quality.py
```

页面逻辑（需要 Node.js）：

```powershell
node tests/miniprogram_test.js
node tests/miniprogram_api_test.js
node tests/miniprogram_quality_test.js
node tests/miniprogram_ui_test.js
node tests/miniprogram_motion_test.js
node tests/miniprogram_sheet_motion_test.js
node tests/miniprogram_release_ui_test.js
```

训练基础检查（另安装 `training/requirements.txt`）：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*aqa*.py'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_reference*.py'
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_roi_completion.py
```

完整 `test_*.py` 还会加载时序模型测试，需要额外的 PyTorch 依赖；不要求所有前端成员安装。自动测试通过不代表模型识别准确率已通过真实视频验证。

## 提交前检查

- 在 GitHub Desktop 查看实际修改内容，不只看文件名。
- 配置示例必须是占位值；真实密钥不得写进代码、提交说明或 PR。
- 数据、权重和大批生成文件通过组内资料渠道共享；小体积的重要实验结论整理到 `docs/`。
- `.gitignore` 只防止新文件被加入，已经进入历史的敏感信息需另行处理。
