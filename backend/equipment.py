"""Baidu EasyDL hosted object detection, called only by the Python service."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import threading
import time
from urllib.parse import urlparse

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

DEFAULT_MODEL = "EasyDL自定义物体检测"
DEFAULT_AUTH_URL = "https://aip.baidubce.com/oauth/2.0/token"
ALIASES = {
    "杠铃": ("barbell", "barbells", "bar bell", "杠铃"),
    "哑铃": ("dumbbell", "dumbbells", "dumbell", "dumbells", "dumb bell", "哑铃"),
    "卧推凳": ("bench", "weight bench", "flat bench", "adjustable bench", "workout bench",
               "bench press bench", "bench press", "卧推凳", "训练凳"),
    "深蹲架": ("squat rack", "squat_rack", "squart rack", "squart-rack", "power rack",
               "power cage", "squat cage", "深蹲架"),
    "单杠": ("pull up bar", "pullup bar", "pullup_bar", "pullupbar", "chin up bar",
             "chinup bar", "单杠"),
}


def normalize(label):
    return re.sub(r"[\s_-]+", " ", str(label).strip().lower())


LOOKUP = {normalize(alias): name for name, aliases in ALIASES.items() for alias in aliases}


class EquipmentError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def valid_service_url(value):
    try:
        parsed = urlparse(value)
        valid = bool(parsed.hostname) and (parsed.scheme == "https" or
                (parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}))
        return valid and not (parsed.username or parsed.password or parsed.query or parsed.fragment)
    except ValueError:
        return False


def prepare_image(data):
    """Validate, orient and downsize an upload; do not send metadata to the provider."""
    if not data:
        raise EquipmentError(400, "请选择一张 JPG、PNG 或 WebP 图片")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise EquipmentError(400, "请使用 JPG、PNG 或 WebP 图片，其他格式请先转换")
            width, height = source.size
            if min(width, height) < 32 or width*height > 20_000_000:
                raise EquipmentError(400, "图片尺寸不合适，请选择 2000 万像素以内的清晰照片")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=88)
            return buffer.getvalue(), image.size
    except EquipmentError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise EquipmentError(400, "无法读取图片，请重新选择或拍摄") from None


def normalize_predictions(payload, image_size, threshold):
    """Convert EasyDL results into FitGuide's provider-independent response."""
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        preview = json.dumps(payload, ensure_ascii=False)[:500]
        raise EquipmentError(502, f"EasyDL 返回的数据格式不正确，请确认接口为矩形框物体检测模型（原始返回: {preview}）")
    width, height = image_size
    detections, others = [], {}
    for prediction in payload["results"][:300]:
        if not isinstance(prediction, dict):
            continue
        confidence = number(prediction.get("score"))
        label = str(prediction.get("name", "")).strip()[:80]
        location = prediction.get("location")
        location = location if isinstance(location, dict) else {}
        if confidence is None or not threshold <= confidence <= 1 or not label:
            continue
        name = LOOKUP.get(normalize(label))
        if not name:
            others[label] = max(confidence, others.get(label, 0))
            continue
        left, top, w, h = (number(location.get(key)) for key in ("left", "top", "width", "height"))
        if None in (left, top, w, h) or w <= 0 or h <= 0:
            continue
        x1, y1 = max(0, left/width), max(0, top/height)
        x2, y2 = min(1, (left+w)/width), min(1, (top+h)/height)
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append({"equipment": name, "label": label, "confidence": round(confidence, 4),
                           "box": {"x": round(x1, 6), "y": round(y1, 6),
                                   "width": round(x2-x1, 6), "height": round(y2-y1, 6)}})
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return {"detected": bool(detections), "detections": detections[:30],
            "equipment": list(dict.fromkeys(d["equipment"] for d in detections)),
            "other_labels": [{"label": label, "confidence": round(value, 4)}
                             for label, value in sorted(others.items(), key=lambda p: -p[1])[:8]]}


class EquipmentDetector:
    def __init__(self):
        self.key = os.environ.get("EASYDL_API_KEY", "").strip()
        self.secret = os.environ.get("EASYDL_SECRET_KEY", "").strip()
        self.model = os.environ.get("FITGUIDE_EQUIPMENT_MODEL", DEFAULT_MODEL).strip()
        self.endpoint = os.environ.get("EASYDL_API_URL",
                        os.environ.get("FITGUIDE_EQUIPMENT_API_URL", "")).strip().rstrip("/")
        self.auth_url = os.environ.get("EASYDL_AUTH_URL", DEFAULT_AUTH_URL).strip().rstrip("/")
        self.valid_endpoint = valid_service_url(self.endpoint)
        self.valid_auth_url = valid_service_url(self.auth_url)
        self.gate = threading.BoundedSemaphore(1)
        self.token_lock = threading.Lock()
        self.access_token = ""
        self.token_expires_at = 0.0
        self.threshold = .4

    def status(self):
        configured = bool(self.key and self.secret and self.valid_endpoint and self.valid_auth_url)
        if not self.key or not self.secret or not self.endpoint:
            message = "器材模型尚未配置，请在后端设置 EASYDL_API_URL、EASYDL_API_KEY 和 EASYDL_SECRET_KEY；也可先手动选器材"
        elif not configured:
            message = "EasyDL 配置格式不正确，请检查模型接口地址和鉴权配置"
        else:
            message = "已配置 EasyDL 在线模型，实际可用性将在首次识别时验证"
        return {"provider": "easydl", "configured": configured,
                "model_id": self.model if configured else None, "message": message,
                "remote_processing": True, "confidence_threshold": self.threshold}

    def _access_token(self, force_refresh=False):
        with self.token_lock:
            now = time.time()
            if not force_refresh and self.access_token and now < self.token_expires_at:
                return self.access_token
            try:
                response = requests.get(self.auth_url, params={
                    "grant_type": "client_credentials", "client_id": self.key,
                    "client_secret": self.secret}, timeout=(5, 12))
                payload = response.json()
            except (requests.exceptions.RequestException, ValueError):
                raise EquipmentError(502, "无法获取 EasyDL 调用凭证，请检查后端网络") from None
            if response.status_code != 200 or not isinstance(payload, dict) or not payload.get("access_token"):
                detail = str(payload.get("error_description", ""))[:120] if isinstance(payload, dict) else ""
                raise EquipmentError(502, "EasyDL API Key 或 Secret Key 无效，请检查应用配置" +
                                     (f"（{detail}）" if detail else ""))
            self.access_token = str(payload["access_token"])
            expires_in = number(payload.get("expires_in")) or 2592000
            self.token_expires_at = now + max(60, expires_in-300)
            return self.access_token

    @staticmethod
    def _raise_api_error(payload):
        code = payload.get("error_code")
        message = str(payload.get("error_msg", "未知错误"))[:160]
        if code in {4, 17, 18, 19}:
            raise EquipmentError(429, f"EasyDL 调用额度不足或请求过于频繁（{code}: {message}）")
        if code in {1, 2, 13, 336000, 336100}:
            raise EquipmentError(503, f"EasyDL 模型暂时不可用，请稍后重试（{code}: {message}）")
        if code in {6, 14, 15, 100, 110, 111}:
            raise EquipmentError(502, f"EasyDL 鉴权或接口权限校验失败（{code}: {message}）")
        raise EquipmentError(502, f"EasyDL 未能处理媒体（{code}: {message}），请检查模型接口和上线状态")

    def _predict(self, jpeg, parameters=None, timeout=(5, 25), *, media_field="image"):
        if media_field not in {"image", "video"}:
            raise ValueError("Unsupported EasyDL media field")
        for attempt in range(2):
            token = self._access_token(force_refresh=attempt > 0)
            try:
                response = requests.post(self.endpoint, params={"access_token": token},
                    json={media_field: base64.b64encode(jpeg).decode(), **(
                        {"threshold": self.threshold} if parameters is None else parameters)},
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    timeout=timeout)
                raw = response.content
            except requests.exceptions.Timeout:
                raise EquipmentError(504, "EasyDL 模型响应超时，请稍后重试") from None
            except requests.exceptions.RequestException:
                raise EquipmentError(502, "后端无法连接 EasyDL，请检查服务器网络") from None
            if len(raw) > 2*1024*1024:
                raise EquipmentError(502, "EasyDL 返回的数据过大，请稍后重试")
            if response.status_code == 429:
                raise EquipmentError(429, "EasyDL 调用额度不足或请求过于频繁，请稍后再试")
            if response.status_code in {401, 403}:
                raise EquipmentError(502, "EasyDL 鉴权失败或应用没有该模型接口权限")
            if response.status_code == 404:
                raise EquipmentError(502, "未找到 EasyDL 模型接口，请检查接口地址和发布状态")
            if response.status_code >= 500:
                raise EquipmentError(503, "EasyDL 服务暂时不可用，请稍后重试")
            try:
                payload = json.loads(raw)
            except (ValueError, UnicodeError):
                raise EquipmentError(502, "EasyDL 返回了无法解析的数据") from None
            if isinstance(payload, dict) and payload.get("error_code") in {110, 111} and attempt == 0:
                continue
            if isinstance(payload, dict) and payload.get("error_code") is not None:
                self._raise_api_error(payload)
            if response.status_code >= 400:
                raise EquipmentError(502, "EasyDL 拒绝了本次请求，请检查模型接口和媒体参数")
            return payload
        raise EquipmentError(502, "EasyDL 调用凭证刷新后仍无效，请重新检查应用配置")

    def detect(self, data):
        state = self.status()
        if not state["configured"]:
            raise EquipmentError(503, state["message"])
        if not self.gate.acquire(blocking=False):
            raise EquipmentError(429, "正在识别另一张器材照片，请稍后重试")
        try:
            started = time.monotonic()
            jpeg, size = prepare_image(data)
            payload = self._predict(jpeg)
            result = normalize_predictions(payload, size, self.threshold)
            return {**result, "provider": "easydl", "model_id": self.model,
                    "image": {"width": size[0], "height": size[1]},
                    "elapsed_ms": round((time.monotonic()-started)*1000)}
        finally:
            self.gate.release()
