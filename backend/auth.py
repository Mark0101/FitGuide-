"""WeChat login and signed FitGuide session tokens for production."""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import time

import requests
from fastapi import HTTPException, Request


TOKEN_LIFETIME = 24 * 60 * 60
WECHAT_SESSION_URL = "https://api.weixin.qq.com/sns/jscode2session"


def _placeholder(value: str) -> bool:
    upper = value.upper()
    return upper.startswith(("CHANGE_ME", "REPLACE", "YOUR_", "WX_YOUR", "PLACEHOLDER", "<", "${")) or "填写" in value or "替换" in value


def _encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


class AuthService:
    def __init__(self):
        mode = os.environ.get("FITGUIDE_ENV", "").strip().lower()
        if mode not in {"", "local", "development", "production"}:
            raise RuntimeError("FITGUIDE_ENV 只能是 production 或 development")
        self.production = mode == "production"
        self.local_key = os.environ.get("FITGUIDE_ACCESS_KEY", "")
        self.app_id = os.environ.get("FITGUIDE_WECHAT_APP_ID", "").strip()
        self.app_secret = os.environ.get("FITGUIDE_WECHAT_APP_SECRET", "").strip()
        session_secret = os.environ.get("FITGUIDE_SESSION_SECRET", "")
        self.session_secret = session_secret.encode("utf-8")
        missing = not (self.app_id and self.app_secret and len(self.session_secret) >= 32)
        placeholder = any(_placeholder(value) for value in (self.app_id, self.app_secret, session_secret))
        if self.production and (missing or placeholder):
            raise RuntimeError("生产模式需要 FITGUIDE_WECHAT_APP_ID、FITGUIDE_WECHAT_APP_SECRET 和至少 32 字节的 FITGUIDE_SESSION_SECRET")

    def owner(self, request: Request) -> str:
        key = request.headers.get("x-fitguide-key", "")
        if not self.production:
            if self.local_key and not secrets_equal(self.local_key, key):
                raise HTTPException(401, "连接密钥不正确，请在小程序中检查设置")
            return "local"
        try:
            version, payload_b64, signature_b64 = key.split(".")
            if version != "v1" or len(key) > 2048:
                raise ValueError
            signed = (version + "." + payload_b64).encode("ascii")
            signature = _decode(signature_b64)
            if not hmac.compare_digest(signature, hmac.new(self.session_secret, signed, hashlib.sha256).digest()):
                raise ValueError
            payload = json.loads(_decode(payload_b64))
            owner = payload["sub"]
            expiry = payload["exp"]
            if not isinstance(owner, str) or not 1 <= len(owner) <= 128 or type(expiry) is not int or expiry <= time.time():
                raise ValueError
            return owner
        except (ValueError, KeyError, UnicodeError, TypeError, binascii.Error):
            raise HTTPException(401, "登录已失效，请重新登录") from None

    def exchange_code(self, code: str) -> dict:
        if not self.production:
            raise HTTPException(503, "本地模式无需微信登录")
        try:
            response = requests.get(WECHAT_SESSION_URL, params={
                "appid": self.app_id, "secret": self.app_secret,
                "js_code": code, "grant_type": "authorization_code",
            }, timeout=(5, 10))
            payload = response.json()
        except (requests.RequestException, ValueError):
            raise HTTPException(502, "微信登录服务暂时不可用") from None
        if response.status_code != 200 or not isinstance(payload, dict) or payload.get("errcode"):
            raise HTTPException(401, "微信登录失败，请重试")
        openid = payload.get("openid")
        if not isinstance(openid, str) or not 1 <= len(openid) <= 128:
            raise HTTPException(502, "微信登录返回的数据不完整")
        expires_at = int(time.time()) + TOKEN_LIFETIME
        signed = "v1." + _encode(json.dumps({"sub": openid, "exp": expires_at}, separators=(",", ":")).encode())
        signature = _encode(hmac.new(self.session_secret, signed.encode(), hashlib.sha256).digest())
        return {"token": signed + "." + signature, "expires_in": TOKEN_LIFETIME}


def secrets_equal(expected: str, actual: str) -> bool:
    return hmac.compare_digest(expected.encode(), actual.encode())
