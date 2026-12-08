"""Four independent EasyDL video classifiers; no local research weights required."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import cv2

from .equipment import EquipmentDetector, EquipmentError, number, valid_service_url

VIDEO_TASKS = {"squat": ("KIE", "KFE"), "overhead_press": ("Elbow", "Knees")}
ADVICE = {
    "KIE": ("膝部内移", "可能出现膝部内移", "复核下蹲和站起时的膝部移动轨迹，保持动作可控。"),
    "KFE": ("膝部前移", "膝部前移标签需要复核", "请结合参考动作与训练目标复核膝部移动，不把膝盖超过脚尖直接判为错误。"),
    "Elbow": ("推举肘部位置", "推举肘部位置可能需要检查", "请结合参考动作复核肘部位置；当前标签不足以给出具体角度或方向的纠正要求。"),
    "Knees": ("推举膝部借力", "可能出现膝部借力", "如果目标是严格推举，请复核是否出现屈膝蹬腿借力。"),
}
MAX_VIDEO_SECONDS = 10.
MAX_ENCODED_BYTES = 4_000_000


class VideoLabelMismatch(EquipmentError):
    """A reachable provider is serving a different quality task."""


def prepare_video(source, destination, duration):
    """Encode the entire short clip, with room for base64 expansion; never crop it."""
    import imageio_ffmpeg
    if not 0 < duration <= MAX_VIDEO_SECONDS + .001:
        raise EquipmentError(400, "深蹲和肩上推举请上传 10 秒以内、包含完整动作的短视频")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-i", str(source), "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "fast",
               "-crf", "25", "-maxrate", "1600k", "-bufsize", "1600k", "-pix_fmt", "yuv420p",
               "-vf", "scale=w='min(960,iw)':h='min(960,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
               "-threads", "2", "-map_metadata", "-1", "-movflags", "+faststart", str(destination)]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=25)
    except (OSError, subprocess.SubprocessError):
        raise EquipmentError(400, "视频转换失败，请换一段 MP4 短视频后重试") from None
    clip = Path(destination).read_bytes()
    if not clip or 4*((len(clip)+2)//3) >= MAX_ENCODED_BYTES:
        raise EquipmentError(400, "视频压缩后仍然过大，请缩短视频后重试")
    cap = cv2.VideoCapture(str(destination))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not number(fps) or fps <= 0 or not number(count) or count < 1:
            raise EquipmentError(400, "转换后的视频无法读取，请重新上传")
        if abs(count/fps-duration) > max(.15, 2/fps) or count/fps > MAX_VIDEO_SECONDS+.001:
            raise EquipmentError(400, "视频时长无法可靠保留，请重新导出为 MP4 后上传")
    finally:
        cap.release()
    return clip


class VideoQualityModel(EquipmentDetector):
    def __init__(self, code):
        if code not in ADVICE:
            raise ValueError("Unsupported video quality task")
        super().__init__()
        self.code = code
        prefix = "EASYDL_"+code.upper()
        self.key = os.environ.get(prefix+"_API_KEY", "").strip() or os.environ.get("EASYDL_VIDEO_API_KEY", "").strip()
        self.secret = os.environ.get(prefix+"_SECRET_KEY", "").strip() or os.environ.get("EASYDL_VIDEO_SECRET_KEY", "").strip()
        self.endpoint = os.environ.get(prefix+"_API_URL", "").strip().rstrip("/")
        self.valid_endpoint = valid_service_url(self.endpoint)
        self.model_id = os.environ.get(prefix+"_MODEL_ID", "").strip() or None
        self.model = os.environ.get(prefix+"_MODEL_VERSION", "unversioned").strip() or "unversioned"
        threshold = number(os.environ.get(prefix+"_THRESHOLD", "0.8"))
        if threshold is None or not .5 < threshold <= 1:
            raise RuntimeError(prefix+"_THRESHOLD 必须大于 0.5 且不超过 1")
        self.threshold = threshold

    def status(self):
        return {"configured": bool(self.key and self.secret and self.valid_endpoint and self.valid_auth_url),
                "model_id": self.model_id, "model_version": self.model,
                "threshold": self.threshold, "calibrated": False}

    def uncertain(self, reason):
        return {"code": self.code, "status": "uncertain", "title": ADVICE[self.code][0]+"：暂时无法判断",
                "advice": "", "timestamps": [], "segments": [], "evidence_count": 0,
                "evidence_type": "video", "reason": reason, "model_id": self.model_id, "model_version": self.model,
                "threshold": self.threshold}

    def classify_video(self, clip, duration):
        if not self.status()["configured"]:
            raise EquipmentError(503, "此项视频模型尚未配置")
        if not clip or not 0 < duration <= MAX_VIDEO_SECONDS+.001:
            raise EquipmentError(400, "请上传 10 秒以内的有效短视频")
        if 4*((len(clip)+2)//3) >= MAX_ENCODED_BYTES:
            raise EquipmentError(400, "视频超过接口大小限制")
        payload = self._predict(clip, {"top_num": 2}, timeout=(3, 15), media_field="video")
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list) or not payload["results"]:
            raise EquipmentError(502, "视频模型没有返回有效分类结果")
        scores = {}
        allowed = {self.code+"_error", self.code+"_noerror"}
        for item in payload["results"]:
            if not isinstance(item, dict):
                raise EquipmentError(502, "视频模型返回格式不正确")
            label, score = item.get("name"), number(item.get("score"))
            if isinstance(label, str) and label not in allowed:
                raise VideoLabelMismatch(502, "视频服务返回的类别与当前检查项不符")
            if not isinstance(label, str) or label in scores or score is None or not 0 <= score <= 1:
                raise EquipmentError(502, "视频模型标签或分数不匹配，请核对对应接口")
            scores[label] = score
        label = max(scores, key=scores.get)
        finding = self.uncertain("模型置信度不足")
        score = scores[label]
        finding.update(confidence=score, scores=scores)
        if score >= self.threshold and list(scores.values()).count(score) == 1:
            error = label.endswith("_error")
            finding.update(status="error_detected" if error else "no_error_detected",
                           title=ADVICE[self.code][1] if error else ADVICE[self.code][0]+"：本段未检出此项错误",
                           advice=ADVICE[self.code][2] if error else "", reason="", evidence_count=1,
                           segments=[{"start_seconds": 0., "end_seconds": round(duration, 3)}])
        return finding
