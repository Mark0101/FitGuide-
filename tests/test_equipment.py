import io
import json
import os
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from backend.equipment import EquipmentDetector, EquipmentError, normalize_predictions


class Response:
    def __init__(self, payload, status=200):
        self.status_code = status
        self.content = json.dumps(payload).encode()

    def json(self):
        return json.loads(self.content)


def photo():
    output = io.BytesIO()
    Image.new("RGB", (100, 80), "white").save(output, "JPEG")
    return output.getvalue()


class EquipmentTests(unittest.TestCase):
    def test_easydl_response_mapping_and_boxes(self):
        result = normalize_predictions({"results": [
            {"name": "barbell", "score": .92, "location": {"left": 10, "top": 20, "width": 50, "height": 40}},
            {"name": "pullup_bar", "score": .81, "location": {"left": 0, "top": 0, "width": 20, "height": 20}},
            {"name": "squart-rack", "score": .77, "location": {"left": 20, "top": 10, "width": 40, "height": 40}},
            {"name": "dumbbell", "score": .39, "location": {"left": 0, "top": 0, "width": 20, "height": 20}},
            {"name": "smith_machine", "score": .88, "location": {"left": 0, "top": 0, "width": 20, "height": 20}},
        ]}, (100, 80), .4)
        self.assertEqual(result["equipment"], ["杠铃", "单杠", "深蹲架"])
        self.assertEqual(result["detections"][0]["box"],
                         {"x": .1, "y": .25, "width": .5, "height": .5})
        self.assertEqual(result["other_labels"][0]["label"], "smith_machine")

    def test_detector_caches_token_and_preserves_contract(self):
        env = {"EASYDL_API_KEY": "ak", "EASYDL_SECRET_KEY": "sk",
               "EASYDL_API_URL": "https://example.com/model",
               "EASYDL_AUTH_URL": "https://example.com/token"}
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.equipment.requests.get", return_value=Response({"access_token": "token", "expires_in": 3600})) as get, \
             patch("backend.equipment.requests.post", return_value=Response({"results": [
                 {"name": "pullup_bar", "score": .9,
                  "location": {"left": 10, "top": 10, "width": 30, "height": 20}}]})) as post:
            detector = EquipmentDetector()
            first = detector.detect(photo())
            second = detector.detect(photo())
        self.assertEqual(first["provider"], "easydl")
        self.assertEqual(first["equipment"], ["单杠"])
        self.assertEqual(first["image"], {"width": 100, "height": 80})
        self.assertTrue(first["detected"] and second["detected"])
        self.assertEqual(get.call_count, 1)
        self.assertEqual(post.call_count, 2)
        body = post.call_args.kwargs["json"]
        self.assertNotIn("data:", body["image"])
        self.assertEqual(body["threshold"], .4)

    def test_expired_token_is_refreshed_once(self):
        env = {"EASYDL_API_KEY": "ak", "EASYDL_SECRET_KEY": "sk",
               "EASYDL_API_URL": "https://example.com/model",
               "EASYDL_AUTH_URL": "https://example.com/token"}
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.equipment.requests.get", side_effect=[
                 Response({"access_token": "old"}), Response({"access_token": "new"})]) as get, \
             patch("backend.equipment.requests.post", side_effect=[
                 Response({"error_code": 111, "error_msg": "expired"}),
                 Response({"results": []})]) as post:
            result = EquipmentDetector().detect(photo())
        self.assertFalse(result["detected"])
        self.assertEqual(get.call_count, 2)
        self.assertEqual(post.call_args.kwargs["params"], {"access_token": "new"})

    def test_quota_error_and_missing_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(EquipmentDetector().status()["configured"])
        env = {"EASYDL_API_KEY": "ak", "EASYDL_SECRET_KEY": "sk",
               "EASYDL_API_URL": "https://example.com/model",
               "EASYDL_AUTH_URL": "https://example.com/token"}
        with patch.dict(os.environ, env, clear=True), \
             patch("backend.equipment.requests.get", return_value=Response({"access_token": "token"})), \
             patch("backend.equipment.requests.post", return_value=Response({"error_code": 18, "error_msg": "qps"})):
            with self.assertRaises(EquipmentError) as caught:
                EquipmentDetector().detect(photo())
        self.assertEqual(caught.exception.status, 429)


if __name__ == "__main__":
    unittest.main()
