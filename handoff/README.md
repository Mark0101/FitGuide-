# FitGuide 交接：先读这里

范围：继续KFE的用户选人、目标轨迹、骨架有效性和J1空间融合工作。先将`context-summary.md`交给同学的GPT；若要实际运行，同学还需本地开发环境或云端Python/GPU环境。普通聊天读取说明不等于已能执行GPU推理。

## 1. 四个包解压到同一个新目录

例如建立`D:\FitGuideHandoff`，把四包内容都解压到这里，直接出现`training`、`work`、`reports`、`handoff`和`context-summary.md`，不要各自套一层ZIP文件名目录。

- `01_CONTEXT_CODE.zip`：上下文、当前研究源码/检查、必要历史依赖源码、当前报告/人工注释和应用结构快照。
- `02_ORIGINAL_VIDEOS.zip`：1378原片及原始dataset.json。没有611增强副本和正式test。
- `03_POSE_CACHES.zip`：1378完整原始/筛查/翻转缓存、最终排除版、必要48段复用缓存、最新3段预览结果证据。
- `04_MODEL_ASSETS.zip`：RTMW两个ONNX、J1差量权重ZIP、官方encoder.pt、恢复所需官方源码/依赖源码/资源指纹；不含原机虚拟环境或系统CUDA驱动。

构建后具体大小、ZIP的SHA256见旁边`archive_checksums.json`。包内`handoff/file_manifest.json`逐项列明文件、所属包、字节和SHA256；不需要原机Downloads或C:\FitGuide路径。

**只阅读方案：先打开01即可。运行预览/继续模型工作：四包都解压。** 应用源码供结构参考，没有复制旧线上所有模型、凭证或用户会话，不能据此声称已完整复刻生产服务。交接版小程序地址/项目ID已改为本地占位配置，原项目未改。

## 2. 先校验，再配置环境

以下在解压根目录运行，校验脚本仅需Python标准库：

```powershell
python handoff/verify_handoff.py
```

如需校验四个原ZIP（在01解压后）：

```powershell
python handoff/verify_handoff.py --archives '保存四个ZIP的目录' --crc
```

它验证媒体、资源与J1恢复材料的指纹，不能验证模型准确率。不得修改原始清单来强行通过检查。

## 3. 创建同学自己的推理环境

原机验证为Windows/Python3.12.14、NVIDIA RTX5060 Laptop 8GB、torch2.7.1+cu128。不要复制原机虚拟环境，它绑定原机解释器路径。先安装兼容Python与NVIDIA驱动，再在新目录创建环境：

```powershell
py -3.12 -m venv work/video-python312
& .\work\video-python312\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& .\work\video-python312\Scripts\python.exe -m pip install -r handoff/requirements-preview.txt
```

以上需要联网安装Python依赖；包里没有打入数GB的Torch安装文件。不同GPU/操作系统需重新核验驱动与包兼容性，不保证照搬即成功；现预览要求CUDA，不静默回退CPU。Linux请创建对应平台环境，不使用Windows Scripts路径；RTMW完整Linux流程尚未在本项目实测。

这些版本来自现有环境/隔离依赖。不要用根目录应用`requirements.txt`覆盖研究环境，它属于MediaPipe/FastAPI应用的另一套依赖。暂时也不要执行`prepare_rtmw_pilot.py`期待它替你安装依赖：已有reference时该脚本会校验模型后直接返回。

## 4. 跑当前检查，再打开预览

```powershell
& .\work\video-python312\Scripts\python.exe -B -m unittest tests.test_rtmw_pose_pilot tests.test_rtmw_subjects tests.test_rtmw_quality tests.test_rtmw_full tests.test_rtmw_full_review tests.test_vjepa_pose_fusion tests.test_rtmw_target_preview
& .\work\video-python312\Scripts\python.exe -B -u training/rtmw_target_preview.py
```

浏览器打开`http://127.0.0.1:8766/`。先用单人、路人遮挡、镜像示例，按“检测→点框→跟踪→核查→保存”操作。用完页底停止服务释放GPU。第一次加载可能需要数分钟。

## 5. 原片精简包的一个兼容性要点

原始dataset.json保留1989条记录及原SHA；其中611条增强记录的媒体未打包。新代码应先过滤，再检查原片：

```python
from handoff.load_originals import load_originals
data = load_originals('work/md_m2_data')
assert len(data['samples']) == 1378
```

旧`train_kfe_video.read_dataset`以及间接调用它的J0/J1旧audit入口会先检查增强文件存在，因此不能对该精简包直接调用。旧源码/冻结指纹保留不改，不为通过旧入口而改清单、重生成伪增强文件或改旧权重。恢复J1和开发新的目标融合输入不需要那611副本；若将来明确需要复跑旧训练，再另取完整历史增强数据。

## 6. J1恢复与迁移注意

- J1 ZIP在`work/j1_seed42_weights.zip`，必须结合`work/vjepa_probe_assets/encoder.pt`与官方源码恢复。不要把best.pt当完整模型。
- 需要构建V-JEPA时，可在上述环境另安装`work/vjepa_probe_assets/requirements.txt`；同时保留包内经过指纹校验的源码。CPU/环境检查通过不等于真实GPU连接通过。
- 旧连接检查命令需要显式传`--weights work/j1_seed42_weights.zip`；该程序读旧pilot，只作历史连接诊断，不能当作最新骨架验收或正式训练入口。
- 历史报告和冻结缓存里可能有原机绝对路径；它们是证据，不要改文件伪造一致性。读取时从当前项目根目录解析清单路径，新增运行用新输出目录，不直接续写旧全量缓存。
- 同学重新打开示例/上传视频，会创建本机source记录；交接的最新预览结果放在`handoff/evidence/target_preview`作证据，未把原机video.json当成可执行路径复制。

## 7. 最先开展的工作

实现批量目标确认队列，优先展示多人/镜像/遮挡/歧义；用户确认的人须与视频KFE标签对象一致。修规则后冻结，做新的24个独立fit来源核查。通过后再写人物/膝脚空间汇聚、小缓存与轻量融合训练。已有候选率不是准确率，所有交接姿态输入仍未获得正式训练放行。

不自动重跑J0/J1，不恢复J2，不直接上线，不删除原机数据。云端实例运行/计费状态需原用户确认，本包没有远程控制权限或凭证。
