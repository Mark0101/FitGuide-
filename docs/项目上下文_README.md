# FitGuide · 实时动作评价

微信小程序 + FastAPI 后端，用手机摄像头做**实时动作纠正**与**练后动作复盘**。
核心主张：只对"几何上看得见、数据上验证过"的东西下结论；证据不足就明确说不知道，不给综合分。

- 当前可交付版本：**0.6.1（影子模式修订版）**，目录 `_v061/`
- 正在做：**0.6.2**（指标分级 + 机位预检）
- 本文覆盖整个工作区的上下文，可整体作为仓库 README 使用

---

## 1. 目录地图（先看这张表，别改错副本）

工作区里有多份同源副本，只有一份是权威的：

| 目录 | 是什么 | 状态 |
|---|---|---|
| **`_v061/`** | **0.6.1 交付包，当前唯一权威代码** | 改这里 |
| `_gitpush/` | 仓库 `Mark0101/FitGuide-` 的克隆，分支 `feature/realtime-form-coach`（提交 `40ae1f7`），含 0.6 的规范引擎（form_engine） | main 未动 |
| `fitguide-v2/` | 0.6 双项目整合版，`form_engine` 的 P0/P1 修复（相位结算对齐）在这里 | 参考 |
| `fitguide-form/` | 规范反馈落地包（form_engine + form_specs + 回归测试） | 参考 |
| `fitguide-merged/` | 0.5 版，历史基线 | 归档 |
| `fitguide-plan/` | 数学建模汇报（英文稿 / PDF / 演讲稿），与代码无关 | 归档 |
| `faqa/` | Fitness-AQA 数据集验证产物：抽帧、姿态、标签、评估脚本、报告 | 实验 |
| `models/` | `pose_landmarker_{lite,full,heavy}.task`，供迁到 MediaPipe Tasks API 用 | 备用 |

> 目录名带 `_` 前缀的是工作副本，不带的是历史快照。**不要在 `_v061` 之外改功能代码。**

---

## 2. 架构

```
微信小程序（11 页）                 FastAPI 后端（单进程）             外部服务
┌──────────────────┐   RGBA 原始帧   ┌─────────────────────┐
│ live 相机页       │ ──────────────▶ │ /api/session/{id}/frame │
│  145ms 取帧 384px │                 │   → MediaPipe Pose    │
│  骨架 Canvas 叠加 │ ◀────────────── │   → 角度 / 相位 / 规则 │
└──────────────────┘   JSON 加字段   └─────────────────────┘
        │                                     │
        │ 上传视频                             ├─▶ EasyDL 图片分类（深蹲/划船）
        ▼                                     ├─▶ EasyDL 视频分类（KIE/KFE/Elbow/Knees）
   upload / review 页 ──────────────────────▶ └─▶ 影子模型（本地逻辑回归，默认关）
```

**手机只负责采集与显示，模型全在电脑/服务器上跑。** 这是刻意的：小程序端算力不够，而且规则要能热改。

小程序 11 页：`index`（首页）、`train`（选动作）、`live`（实时）、`review`（复盘）、`upload`（上传评价）、`plan`（计划）、`logs`（记录）、`equipment`（器材）、`demo`/`detail`（示范）、`settings`。

---

## 3. 功能矩阵

| 入口 | 覆盖动作 | 依赖 | 说明 |
|---|---|---|---|
| 实时纠正 | 深蹲、硬拉、卧推、哑铃侧平举、引体向上 | 本地 MediaPipe | 角度 + 时序规则，无综合分 |
| 动作评价 → 本地逐次复盘 | 同上五动作，≤90s / 40MB | 本地 MediaPipe | 与实时同一引擎，逐次可回看 |
| 动作评价 → 云端专项评价 | 深蹲、杠铃划船、肩上推举 | EasyDL（需密钥） | 深蹲/推举 ≤10s，划船 ≤90s |
| 其他 | 器材识别（EasyDL）、训练计划、示范视频、计数、微信登录、记录 | — | 0.5 起保留 |

不再做的事（明确的产品边界）：不给"动作总分"，不判负重是否合适、脊柱安全、杠铃触胸、下巴过杠。

---

## 4. 算法原理

### 4.1 姿态：MediaPipe BlazePose（两段式）

1. 检测器在整帧找人体框；
2. 回归器在 256×256 的 ROI 里回归 33 个关键点，输出两套坐标：
   - **图像坐标**（归一化 x,y + visibility）——只用来画骨架；
   - **世界坐标**（米，以髋为原点，重力对齐）——**所有角度都从这里算**。

为什么必须用世界坐标：像素坐标会被远近、画幅比例、镜头畸变污染，同一个人站远站近算出的膝盖角度能差十几度。世界坐标把尺度归一掉了。

代码：`backend/pose_engine.py::PoseEngine.infer`，`mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=.55)`，输入先缩到 768 上限。

### 4.2 角度

三点夹角：`angle(a,b,c)` 取 `acos(u·v/|u||v|)`，关节链见 `CHAINS`（膝 24-26-28、髋 12-24-26、肘 12-14-16、肩 24-12-14）。
近侧/远侧两条腿都算，都可见时取一致的那条；不一致就判未知，不猜。

### 4.3 相位：状态机 + 指数平滑

`waiting → ready → out → return`，每次动作按 `start/turn/reverse` 阈值切分，`Motion.step()` 用 EMA 平滑角度（`alpha = 1-exp(-dt/0.095)`），但**幅度判定用原始角度峰值**——滤波的尾巴会把真实幅度削掉。

### 4.4 反馈：四条规则，宁可说不知道

`RealtimeCoach` 当前只查四项：`range`（幅度）、`tempo`（快速下放）、`arms`（双臂角度差）、`torso`（相对起始位的躯干倾斜）。
每项有 `assessable` 门控：关键点可见度、机位、相位不满足时状态是 `uncertain`（"无法完整评价"），**不是"没问题"**。这是本项目的核心设计原则。

### 4.5 机位：facing 与指标契约（0.6.2 新增）

用三维肩轴/髋轴的水平分量定义：

```
facing = acos( |x| / |(x, z)| )      0° = 正对镜头   90° = 完全侧身
```

- **丢掉竖直分量**：单目视角下人体倾斜和镜头倾斜分不开，含胸、耸肩、手机没架平都会污染角度。
- **判定在"占比"空间做，不在"角度"空间做**：`acos` 在 r→0（正侧面，正是目标区）条件数发散。56 段实测，窗口内角度极差 p95=64°，而相邻窗口占比中位差 p95=0.013。
- **按指标分机位**：每个指标声明自己能在哪些角度带工作（`backend/view_profiles.json`），带外不判而不是判错。
- **引导只给幅度不给左右**：往左 30° 和往右 30° 对关节角等价，指定方向有一半概率是错的。

代码：`backend/view_guide.py`（状态机 `search → calibrate → align → ready`，30s 超时进 `accept` 放行，绝不阻塞训练）。

### 4.6 指标分级：谁能对用户说话（0.6.2 新增）

`backend/metric_tiers.json` 把指标分三级，只有 `surface: true` 的才允许出现在标题、建议、时间点、得分、语音里：

| 级别 | 含义 | 现状 |
|---|---|---|
| `live` | 实时可提示 | 暂无 |
| `review` | 仅作复核建议 | KFE、SS、TorsoAngle、Lumbar、Elbow、Knees |
| `research` | 仅内部研究，不进 UI | **KIE（膝内扣）**、影子模型三项 |

降级是数据变更，不是代码变更："数据够了就把 `tier` 改回 `review`"。

### 4.7 影子模型

`backend/data/squat_pilot.json`：两个逻辑回归（膝前移 12 维、底部过浅 8 维），0.42s 纯过去窗口，阈值 0.5，**仅侧面机位**，`production_enabled: false`，靠 `FITGUIDE_SHADOW_PILOT=1` 打开。只写 `data/shadow/shadow_squat_v2.jsonl`，**不参与任何反馈**。

---

## 5. 数据与验证结论

Fitness-AQA 4 个分片（深蹲为主），抽帧 → MediaPipe 世界坐标 → 逐帧/逐次评估。产物在 `faqa/`。

| 结论 | 数字 | 意味着什么 |
|---|---|---|
| 膝内扣（规则版） | 精确率 **0.538**，AUC **0.500**，基准率 0.50 | 等同随机 → 已降级为研究项 |
| 膝前移（影子模型） | TP/FP/FN/TN = 3/0/9/9，精确率 1.0，召回 **0.25** | 不误报但漏一半以上，只能当线索 |
| 下蹲深度 | 紧裁剪单帧仅 **155/320** 检出姿态，特征方向与标签相反 | 输入都不稳，无法验证 |
| 机位分布 | facing 中位 **44.6°**（P10 25.4 / P90 70.9），目标带 62–85° 仅 18% | 大部分素材机位不对 |
| 旧门控准确性 | `frontal<0.5` 误拒 **4/10** 真侧面素材 | 阈值本身算错了（混入竖直分量） |
| 按指标分机位 | 深度/节奏/幅度 **56/56** 可用，膝前移仅 9/56 | 整段丢素材浪费了 89% |

**最重要的一句：目前没有任何阈值经过真人标定。** 上面所有数字都是"在别人数据集上复现"，不是"在我们目标用户身上验证"。

---

## 6. 版本演进

| 版本 | 关键变化 |
|---|---|
| 0.5 | 实时纠正 + 保留上传评价 |
| 0.6 | 参考 FitnessCoach / KineCue 完善训练流程；轨迹、相位、组间衔接 |
| **0.6.1** | 影子模式接入（深蹲模型默认关）、稀疏帧实验、EasyDL 四模型验收 |
| 0.6.2（进行中） | 膝内扣降级、指标分级表、机位预检、依赖加固 |

---

## 7. 已知问题（按严重度）

**P0 · 阻断上线**

1. **无真人标定集**。所有阈值（`frontal<0.5`、62/85、各 `good/fail`）都是反推的，无法回答"这条提示对不对"。
2. **膝内扣 = 随机**。已降级，但正例采集流程还没建，等于"永久研究"。
3. **深度任务无法验证**。单帧检出率 48%，且特征方向与标签相反，先修输入再谈模型。

**P1 · 影响体验**

4. `view_guide` 模块就绪但**未接入** `pose_engine`（3 处改动，等确认）。
5. `accept`（超时放行、少评几项）只写在 `hint` 里，复盘页看不见，用户会误以为"这项没毛病"。
6. 依赖未锁死：`mediapipe` 1.4.0 已删除 `mp.solutions`，当前锁 0.10.21，迁移到 Tasks API 是定时炸弹。
7. 影子模型输出未进复盘，数据白采。

**P2 · 技术债**

8. `backend/form_engine.py` + `form_specs/` 在 0.6.1 内**无任何引用**（死代码），但 `feature/realtime-form-coach` 分支在用。
9. `main` 与功能分支是两条分叉，main 独有 23 个文件（onboard、plan_model、BMI）。
10. 四个纠正码（`posture`/`knee`/`heel`/`knees`）没有语音文件。
11. 阈值口径分裂：`depth=warn`、`knee_travel=info`，但用户端感知不到差别。

---

## 8. 三人分工

| 角色 | 负责 | 文件归属 | 第一件事 |
|---|---|---|---|
| 甲 · 看得见 | 感知、机位、依赖 | `pose_engine.py`、`view_guide.py`、`view_tracker.py` | 接入 view_guide，测 10 人机位锁定率 |
| 乙 · 说人话 | 规则、反馈、端到端 | `quality.py`、`metric_tiers.*`、`realtime_coach.py`、`miniprogram/` | 补全分级表，复盘页显示降级项 |
| 丙 · 值不值得 | 数据、模型、验收 | `training/`、`faqa/`、`models/` | 标定集 pipeline 与指标验收表 |

共享前置：**真人标定集 v0**（15 人 × 3 机位 × 3 组 × 8 次，双人标注算一致性）。这是唯一能裁决"阈值对不对"的东西。
路线与不做什么见 `_v061/docs/机位预检与指标分级.md` 与当周计划。
`main.py`、`app.json` 谁改谁先说一句——这两个文件坏了全链路都跑不起来。

---

## 9. 跑起来

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_fitguide.py --lan --local-miniapp
```

- `--lan` 允许局域网设备访问；`--local-miniapp` 把当前副本的 `config.js` 指向本机
- `--port 8000` 默认；`--configure-video-quality` / `--configure-quality` / `--configure-equipment` 进交互配置
- 微信开发者工具导入 `project.config.json` 所在目录，填团队自己的 AppID
- 健康检查：`GET /health` 应显示 `version=0.6.1`、`realtime_coaching.available=true`

### 测试

```powershell
# Python（需要 mediapipe；缺 pandas 的几个模块会 collection error，属环境问题）
python -m pytest tests -q

# 前端（逐文件跑，无 package.json 脚本）
node tests/miniprogram_test.js
node tests/miniprogram_api_test.js
```

当前基线：**116 passed / 2 skipped**，15 个模块因缺 pandas、pyarrow 等可选依赖无法收集。

### 工具

```powershell
# 回放一段视频，看机位预检会说什么
python _v061/tools/view_guide_demo.py 某段深蹲.mp4 --exercise squat
python _v061/tools/view_guide_demo.py faqa/poses/33245_2.npz

# 在 Fitness-AQA 上重跑机位分布与指标可用率
python faqa/view_analysis.py
```

---

## 10. 接口约定

**只加字段，不改语义**。老客户端忽略新键即可。

- `POST /api/session/start` → `{session_id}`
- `POST /api/session/{sid}/frame?width&height&ms&rotation&reset`（body 为 RGBA 裸字节）→
  `{detected, angle, phase, repetitions, hint, view, tracking, pose, form, cue, view_guide?}`
- `POST /api/session/{sid}/finish` → 会话汇总
- `POST /api/analyze/video-review` → 本地逐次复盘
- `POST /api/analyze/image` / `POST /api/analyze/video` → EasyDL 云端评价
- `GET/PUT /api/plan`、`GET /api/sessions`、`GET /api/exercises`、`GET /api/demo-videos`

关键响应字段语义：

| 字段 | 含义 |
|---|---|
| `detected` | 该帧是否拿到可用关节证据 |
| `phase` | 动作阶段（等待/下放/底部/起身） |
| `form` | 逐次评价；`status=unobservable` 表示**没评**（不是没问题），`attention` 表示有项目需复核，`observing` 表示动作进行中 |
| `hint` | 面向用户的一句话（机位引导也走这里，前端无需改） |
| `view` | `侧向 / 斜向 / 正向` |
| `tracking.limited_checks` | 本帧被机位或漂移降级的检查项 |
| `quality.research_findings` | 已降级指标的原始结果，不进 UI |

---

## 11. 代码约定

- **纯 `math`，不引 numpy** 的模块（如 `form_engine`）保持单帧 <0.1ms；几何密集处才用 numpy。
- **规范与逻辑分离**：阈值全在 `form_specs/*.json`、`metric_tiers.json`、`view_profiles.json`，改参数不碰代码。
- **不许动别人维护的既有文件**：`pose_engine.py`、`main.py`、`live.js`、`app.json` 的修改必须先说。默认只新增文件。
- **新文件名必须避开既有文件**（`form_engine.py` vs `pose_engine.py` 的教训）。
- 提交前跑 `python -m pytest tests -q`，涉及前端再跑 Node 测试。

---

## 12. 术语表

| 词 | 含义 |
|---|---|
| facing | 身体正面与镜头平面的夹角，0° 正对、90° 完全侧身 |
| frontal | 0.6.1 的旧指标 `|(x,y)|/|axis|`，混入竖直分量，已建议废弃 |
| 相位 | 一次动作内的阶段：下放 / 底部 / 起身 |
| 影子模式 | 模型只写日志、不产生用户反馈，用于离线评估 |
| 可评 / 不可评 | `assessable`；不可评时状态是 `uncertain` 而非"通过" |
| 研究项 | `tier=research`，永不进 UI 的指标 |
| 标定集 | 带人工标注的真人素材集，用于校准阈值与验收模型 |
