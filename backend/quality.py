"""Route image and video evidence by exercise; never report an overall score."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from . import metric_tiers as tiers
from .equipment import EquipmentDetector, EquipmentError, number, prepare_image, valid_service_url
from .video_quality import VIDEO_TASKS, MAX_VIDEO_SECONDS, VideoLabelMismatch, VideoQualityModel, prepare_video

EXERCISES = {"squat": "杠铃深蹲", "barbell_row": "杠铃划船", "overhead_press": "肩上推举"}
TASKS = {"squat": ("SS",), "barbell_row": ("TorsoAngle", "Lumbar")}
ADVICE = {
    "SS": ("可能下蹲深度不足", "对照训练目标检查下蹲幅度，在动作可控的前提下练习。"),
    "TorsoAngle": ("躯干角度可能存在问题", "检查划船时的身体倾斜姿态及其稳定性。"),
    "Lumbar": ("下背部姿态需要检查", "检查拉起和下放时下背部姿态是否稳定。"),
}
LABELS = {f"{code}_{suffix}" for code in ADVICE for suffix in ("error", "noerror")}
MAX_FRAMES = 12


def summarize(exercise, observations, version, threshold, video):
    minimum = 2 if video else 1
    findings = []
    for code in TASKS.get(exercise, ()):
        positive = [o for o in observations if o["label"] == code+"_error" and o["confidence"] >= threshold]
        negative = [o for o in observations if o["label"] == code+"_noerror" and o["confidence"] >= threshold]
        status = "error_detected" if len(positive) >= minimum else (
            "no_error_detected" if not positive and len(negative) >= minimum else "uncertain")
        title, advice = ADVICE[code]
        findings.append({"code": code, "status": status,
            "title": title if status == "error_detected" else (
                "抽样画面未发现此类错误" if status == "no_error_detected" else "此项证据不足，暂时无法判断"),
            "advice": advice if status == "error_detected" else "",
            "timestamps": [o["timestamp"] for o in positive],
            "evidence_count": len(positive) if positive else len(negative)})
    return {"provider": "easydl", "model_version": version, "findings": findings,
        "status": "complete" if all(f["status"] != "uncertain" for f in findings) else "uncertain",
        "frame_predictions": [dict(o) for o in observations],
        "frames_analyzed": len(observations), "threshold": threshold,
        "calibrated": False,
        "notice": "仅评价抽样画面中的当前三类错误，不代表整套动作正确；测试阈值尚待真实样本验证。"}


class QualityClassifier(EquipmentDetector):
    def __init__(self):
        super().__init__()
        self.key = os.environ.get("EASYDL_QUALITY_API_KEY", "").strip()
        self.secret = os.environ.get("EASYDL_QUALITY_SECRET_KEY", "").strip()
        self.endpoint = os.environ.get("EASYDL_QUALITY_API_URL", "").strip().rstrip("/")
        self.valid_endpoint = valid_service_url(self.endpoint)
        self.model = os.environ.get("EASYDL_QUALITY_MODEL_VERSION", "unversioned").strip()
        threshold = number(os.environ.get("EASYDL_QUALITY_THRESHOLD", "0.8"))
        if threshold is None or not 0 < threshold <= 1:
            raise RuntimeError("EASYDL_QUALITY_THRESHOLD 必须在 0 到 1 之间")
        self.threshold = threshold
        self.video_models = {code: VideoQualityModel(code) for codes in VIDEO_TASKS.values() for code in codes}

    def image_configured(self):
        return bool(self.key and self.secret and self.valid_endpoint and self.valid_auth_url)

    def status(self):
        models = {code: model.status() for code, model in self.video_models.items()}
        configured = self.image_configured() or any(m['configured'] for m in models.values())
        return {"configured": configured, "provider": "easydl", "model_version": self.model,
            "image_configured": self.image_configured(), "video_models": models,
            "supported_exercises": EXERCISES, "threshold": self.threshold, "calibrated": False,
            "message": "动作服务已部分或全部配置，实际可用性待调用验证" if configured else "动作模型尚未配置"}

    def require_configured(self, exercise=None, video=False):
        if exercise is not None and exercise not in EXERCISES:
            raise EquipmentError(400, "请选择支持的评价动作")
        available = self.image_configured() and (exercise is None or exercise in TASKS)
        if video:
            available |= any(self.video_models[c].status()['configured'] for c in VIDEO_TASKS.get(exercise, ()))
        if not available:
            raise EquipmentError(503, "所选动作的模型尚未配置，请先完成后端接口配置")

    def classify(self, jpeg, timestamp, exercise):
        if exercise not in TASKS:
            raise EquipmentError(400, "此动作暂未支持质量评价")
        self.require_configured()
        payload = self._predict(jpeg, {"top_num": 6}, timeout=(3, 8))
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list) or not payload["results"]:
            raise EquipmentError(502, "动作模型未返回有效分类结果，请确认图像分类接口")
        predictions = []
        for item in payload["results"]:
            if not isinstance(item, dict):
                raise EquipmentError(502, "动作模型返回格式不正确")
            label, score = item.get("name"), number(item.get("score"))
            if label not in LABELS or score is None or not 0 <= score <= 1:
                raise EquipmentError(502, "动作模型标签或分数与约定不一致，请检查模型版本")
            predictions.append((score, label))
        global_score, global_label = max(predictions)
        allowed = {f"{code}_{suffix}" for code in TASKS[exercise] for suffix in ("error", "noerror")}
        candidates = [(score, label) for score, label in predictions if label in allowed]
        # Restrict labels, but keep raw scores: renormalizing would inflate weak evidence.
        score, label = max(candidates) if candidates else (0., None)
        return {"label": label, "confidence": score, "timestamp": round(timestamp, 3),
                "global_label": global_label, "global_confidence": global_score}

    def result(self, exercise, observations, duration=0, video=False):
        quality = summarize(exercise, observations, self.model, self.threshold, video)
        return {"exercise": exercise, "exercise_name": EXERCISES[exercise], "detected": bool(observations),
            "repetitions": None, "duration_seconds": round(duration, 2), "quality": quality,
            "feedback_summary": tiers.feedback(quality["findings"])}

    def video(self, path, exercise):
        self.require_configured(exercise, video=True)
        cap = cv2.VideoCapture(str(path))
        try:
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if not cap.isOpened() or not np.isfinite([fps, count]).all() or fps <= 0 or count < 1:
                raise EquipmentError(400, "无法可靠读取视频时长，请转换成 MP4 后重试")
            duration = count / fps
            if duration > 90.1:
                raise EquipmentError(400, "视频最多 90 秒，请先裁剪")
            if exercise in VIDEO_TASKS and duration > MAX_VIDEO_SECONDS+.001:
                raise EquipmentError(400, "深蹲和肩上推举请上传 10 秒以内、包含完整动作的短视频")
            width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if not np.isfinite([width, height]).all() or width*height > 20_000_000:
                raise EquipmentError(400, "视频分辨率过大，请压缩后重试")
            # shortcut: uniform samples can miss short errors; validate before phase-aware sampling.
            indices = np.unique(np.linspace(0, int(count)-1, min(MAX_FRAMES, int(count)), dtype=int))
            observations = []
            started = time.monotonic()
            codes = VIDEO_TASKS.get(exercise, ())
            active = [c for c in codes if self.video_models[c].status()['configured']]
            research = []
            image_issue = False
            if exercise in TASKS:
                try:
                    for index in indices:
                        if time.monotonic()-started > 110:
                            raise EquipmentError(504, "视频分析超时，请裁剪为更短的视频重试")
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                        ok, frame = cap.read()
                        if not ok:
                            continue
                        ok, encoded = cv2.imencode(".jpg", frame)
                        if not ok:
                            continue
                        jpeg, _ = prepare_image(encoded.tobytes())
                        if observations:
                            time.sleep(1)
                        observations.append(self.classify(jpeg, float(index)/fps, exercise))
                except EquipmentError:
                    if not active:
                        raise
                    image_issue = True
            cap.release()
            if not observations and not active:
                raise EquipmentError(400, "视频中没有可读取的画面")
            result = self.result(exercise, observations, duration, video=True)
            quality = result['quality']
            versions = {'image': self.model} if exercise in TASKS else {}
            completed = len(observations)
            clip = None
            if active:
                with tempfile.TemporaryDirectory(prefix='fitguide-video-') as temporary:
                    clip = prepare_video(path, Path(temporary)/'short.mp4', duration)
            for code in codes:
                model = self.video_models[code]
                versions[code] = model.model
                finding = model.uncertain('此项视频服务尚未配置')
                if code in active:
                    try:
                        finding = model.classify_video(clip, duration)
                        completed += 1
                    except VideoLabelMismatch:
                        finding = model.uncertain('此项需更新为对应动作错误模型')
                        finding['title'] += '（模型待更新）'
                        finding.update(model_state='pending_replacement', diagnostic_code='label_mismatch')
                    except EquipmentError as exc:
                        finding = model.uncertain('此项视频服务暂时不可用，请稍后重试')
                        finding['provider_status'] = exc.status
                # A downgraded metric still runs, but its verdict is research
                # data instead of a finding: it must not reach the user.
                (quality['findings'] if tiers.surface(code) else research).append(tiers.downgrade(finding))
            if not completed:
                raise EquipmentError(503, "动作模型暂时不可用，请稍后重试")
            notice = '测试版：仅检查所选动作中已接入的错误类型，模型和阈值尚未完成效果验收；未检出错误不代表整套动作正确。'
            if research:
                quality['research_findings'] = research
                notice += ' 本版暂不判断：' + '、'.join(tiers.name(f['code']) for f in research) + '。'
            quality.update(status='complete' if all(f['status'] != 'uncertain' for f in quality['findings']) else 'uncertain',
                           model_version=' / '.join(code+':'+version for code,version in versions.items()),
                           model_versions=versions, clips_analyzed=1 if active else 0, image_service_issue=image_issue,
                           notice=notice)
            result['detected'] = True
            result['feedback_summary'] = tiers.feedback(quality['findings'])
            return result
        finally:
            cap.release()
