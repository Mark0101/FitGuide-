# 公开资料与实现依据

- MediaPipe Pose：<https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/pose.md>。本原型使用 MediaPipe 0.10.21 的 Pose Solution；以模型的三维关键点和可见度估计为输入，针对五个动作分别配置计数规则。
- Parmar P, Gharat A, Rhodin H. *Domain Knowledge-Informed Self-Supervised Representations for Workout Form Assessment*. ECCV 2022. <https://arxiv.org/abs/2202.14019>。本项目参考其按动作周期分析质量的思路；没有使用该论文的模型或训练数据。
- 微信相机组件：<https://developers.weixin.qq.com/miniprogram/dev/component/camera.html>；连续取帧：<https://developers.weixin.qq.com/miniprogram/dev/api/media/camera/CameraContext.onCameraFrame.html>；隐私协议：<https://developers.weixin.qq.com/miniprogram/dev/framework/user-privacy/PrivacyAuthorize.html>；请求域名：<https://developers.weixin.qq.com/miniprogram/dev/framework/ability/network.html>。
- Apple Human Interface Guidelines：<https://developer.apple.com/design/human-interface-guidelines/>，参考其视觉层级、安全区和少量常驻标签页的设计原则。
- 本地语音：三条中文短提示使用 Piper 的 `zh_CN-huayan-x_low` 模型生成，项目包仅包含生成的音频，不包含声学模型。模型说明：<https://huggingface.co/rhasspy/piper-voices/blob/main/zh/zh_CN/huayan/x_low/MODEL_CARD>。

五个原视频页分别为 [深蹲](https://www.crossfit.com/essentials/the-back-squat)、[硬拉](https://www.crossfit.com/essentials/the-deadlift)、[卧推](https://www.crossfit.com/essentials/the-bench-press)、[哑铃侧平举](https://www.catalystathletics.com/exercise/825/Dumbbell-Lateral-Raise/) 和 [引体向上](https://www.crossfit.com/essentials/the-strict-pull-up)。小程序内的 GIF 是项目阶段示意；原视频由来源网站提供，未下载到交付包。
