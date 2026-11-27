# Windows 程序阻止与本地恢复

2026-11-25 检查结果：原 `.venv/Scripts/python.exe` 与 `python310/python.exe` 为未签名的 Python 3.10.22。Windows Code Integrity 事件3033/3077指出其未达到签名要求；对应策略ID为 `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`，即智能应用控制的 VerifiedAndReputableDesktop 策略。

本次没有关闭、降低或修改 Windows 安全策略，也没有复制改名被拦截的解释器。使用本机已安装、签名有效的 Codex Python 3.12.14，按标准 venv 流程创建了独立环境：

```text
C:\FitGuide\work\video-python312
```

新环境解释器签名有效，已重新安装 Python 3.12 匹配的依赖，不能与原 Python 3.10 的二进制扩展混用。MediaPipe 0.10.21、OpenCV 4.11、NumPy 1.26.4、scikit-learn 1.5.2 已加载；姿态模型完成实际加载和处理，`pip check` 通过。

本机视频检查入口：

```powershell
.\work\video-python312\Scripts\python.exe -B -m training.validate_phone_videos --manifest data/raw/phone_validation/2026-11-25/source_manifest.json --rois work/phone_validation_rois.json
```

输入视频与模型仍只保留在本地，输出位于 `reports/phone_validation/2026-11-25/`。其他电脑需自行取得输入资料，不能照抄本机资料路径。

## 使用边界

- 旧环境仍保留，其未签名程序仍会被 Windows 拦截；恢复的是上述新环境的运行能力。
- 新环境目前服务于训练基础检查与视频姿态验证，没有安装 PyTorch 时序实验依赖或完整后台依赖。
- 该环境依赖本机 Codex 安装目录中的解释器；Codex更新导致该目录变化时，需要用受信任解释器重新创建环境。它不是团队统一分发的Python安装包。
- 团队成员应按 README 在各自电脑正常安装有有效签名、与依赖兼容的 Python，再建立自己的环境。不要关闭智能应用控制来运行未知二进制文件。
- 更换 Python / 依赖环境后，应先做模型重载和参考预测核对，不重新训练、覆盖历史模型来掩盖差异。

参考：[Microsoft 内置应用控制策略](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/windows-defender-application-control/operations/inbox-wdac-policies)、[智能应用控制说明](https://support.microsoft.com/en-gb/windows/security/threat-malware-protection/smart-app-control-frequently-asked-questions)。
