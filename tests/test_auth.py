import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from PIL import Image
from starlette.requests import Request

from backend.auth import AuthService, TOKEN_LIFETIME


PRODUCTION = {
    "FITGUIDE_ENV": "production",
    "FITGUIDE_WECHAT_APP_ID": "wx-test-app",
    "FITGUIDE_WECHAT_APP_SECRET": "wechat-secret",
    "FITGUIDE_SESSION_SECRET": "x" * 32,
}


def request(token=""):
    return Request({"type": "http", "headers": [(b"x-fitguide-key", token.encode())]})


class AuthTests(unittest.TestCase):
    def test_production_requires_complete_credentials(self):
        with patch.dict(os.environ, {"FITGUIDE_ENV": "production"}, clear=True):
            with self.assertRaises(RuntimeError):
                AuthService()
        with patch.dict(os.environ, {"FITGUIDE_ENV": "prodution"}, clear=True):
            with self.assertRaises(RuntimeError):
                AuthService()
        with patch.dict(os.environ, {**PRODUCTION, "FITGUIDE_SESSION_SECRET": "replace_with_a_secure_random_secret_32_chars"}, clear=True):
            with self.assertRaises(RuntimeError):
                AuthService()

    def test_wechat_code_becomes_expiring_signed_user_token(self):
        with patch.dict(os.environ, PRODUCTION, clear=True):
            service = AuthService()
        response = SimpleNamespace(status_code=200, json=lambda: {"openid": "openid-a"})
        with patch("backend.auth.requests.get", return_value=response) as get, \
             patch("backend.auth.time.time", return_value=1000):
            result = service.exchange_code("one-use-code")
        self.assertEqual(result["expires_in"], TOKEN_LIFETIME)
        self.assertEqual(get.call_args.kwargs["params"]["js_code"], "one-use-code")
        with patch("backend.auth.time.time", return_value=1001):
            self.assertEqual(service.owner(request(result["token"])), "openid-a")
            parts = result["token"].split(".")
            parts[1] = "f" + parts[1][1:]
            with self.assertRaises(HTTPException) as tampered:
                service.owner(request(".".join(parts)))
            self.assertEqual(tampered.exception.status_code, 401)
            with self.assertRaises(HTTPException):
                service.owner(request())
        with patch("backend.auth.time.time", return_value=1000 + TOKEN_LIFETIME + 1):
            with self.assertRaises(HTTPException) as expired:
                service.owner(request(result["token"]))
            self.assertEqual(expired.exception.status_code, 401)

    def test_data_and_in_memory_sessions_are_isolated(self):
        from backend import main

        with patch.dict(os.environ, PRODUCTION, clear=True), \
             tempfile.TemporaryDirectory() as folder, \
             patch.object(main, "auth", AuthService()), \
             patch.object(main, "DATA", Path(folder)):
            main.write("plans.json", {"name": "A"}, "openid-a")
            self.assertEqual(main.read("plans.json", {}, "openid-a"), {"name": "A"})
            self.assertEqual(main.read("plans.json", {}, "openid-b"), {})
            sid = main.engine.new("squat", owner="openid-a")
            try:
                self.assertIsNotNone(main.get_motion(sid, "openid-a"))
                with self.assertRaises(HTTPException) as other_user:
                    main.get_motion(sid, "openid-b")
                self.assertEqual(other_user.exception.status_code, 404)
            finally:
                with main.engine.sessions_lock:
                    main.engine.sessions.pop(sid, None)

    def test_image_pixel_limit_runs_before_opencv_decode(self):
        from backend import main

        large = MagicMock()
        large.__enter__.return_value.width = 5000
        large.__enter__.return_value.height = 5000
        with patch.object(main, "pose_required"), \
             patch.object(main.Image, "open", return_value=large), \
             patch.object(main.cv2, "imdecode", side_effect=AssertionError("decoded too early")):
            with self.assertRaises(HTTPException) as oversized:
                main.analyze_image(SimpleNamespace(file=io.BytesIO(b"image")), "squat")
        self.assertEqual(oversized.exception.status_code, 413)
        with patch.object(main, "pose_required"), \
             patch.object(main.Image, "open", side_effect=Image.DecompressionBombError), \
             patch.object(main.cv2, "imdecode", side_effect=AssertionError("decoded too early")):
            with self.assertRaises(HTTPException) as bomb:
                main.analyze_image(SimpleNamespace(file=io.BytesIO(b"image")), "squat")
        self.assertEqual(bomb.exception.status_code, 413)

    def test_public_probe_and_live_frame_authentication(self):
        from backend import main

        routes = {route.path: route for route in main.app.routes if hasattr(route, "dependant")}
        for path in ("/health", "/api/session/{sid}/frame"):
            self.assertIn(main.authenticate, [item.call for item in routes[path].dependant.dependencies])
        self.assertEqual(routes["/health/live"].dependant.dependencies, [])


if __name__ == "__main__":
    unittest.main()
