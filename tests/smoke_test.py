"""Start an isolated FitGuide service and exercise the real HTTP and inference paths."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2


def exercise_server(photo, folder):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    token = "local-smoke-test"
    env = {**os.environ, "FITGUIDE_ACCESS_KEY": token,
           "FITGUIDE_DATA_DIR": str(folder/"data"), "MPLCONFIGDIR": str(folder/"mpl"),
           "PYTHONIOENCODING": "utf-8"}

    def request(path, method="GET", data=None, content="application/json", expected=200, auth=True):
        headers = {"Content-Type": content}
        if auth:
            headers["X-FitGuide-Key"] = token
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        req = Request(base+path, data=data, method=method, headers=headers)
        try:
            response = urlopen(req, timeout=20)
        except HTTPError as exc:
            response = exc
        with response:
            body = json.loads(response.read())
            assert response.code == expected, (path, response.code, body)
            return body

    def upload(kind, name, data, mime, expected=200):
        boundary = "fitguide-test-boundary"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"exercise\"\r\n\r\nsquat\r\n"
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{kind}\"; filename=\"{name}\"\r\n"
                f"Content-Type: {mime}\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
        return request("/api/analyze/"+kind, "POST", body, "multipart/form-data; boundary="+boundary, expected)

    log = folder/"service.log"
    with log.open("wb") as out:
        process = subprocess.Popen([sys.executable, "run_fitguide.py", "--lan", "--port", str(port)],
                                   cwd=Path(__file__).resolve().parents[1], env=env, stdout=out, stderr=out)
        try:
            deadline = time.monotonic()+30
            while True:
                try:
                    health = request("/health")
                    break
                except URLError:
                    if time.monotonic() >= deadline or process.poll() is not None:
                        raise
                    time.sleep(.2)
            assert health["pose_engine_available"], health
            request("/health", expected=401, auth=False)
            ids = {x["id"] for x in request("/api/exercises")}
            assert ids == {"squat","deadlift","bench_press","dumbbell_lateral_raise","pull_up"}
            demos = request("/api/demo-videos")["items"]
            assert 5 <= len(demos) <= 15 and {d["exercise"] for d in demos} == ids
            gear = request("/api/equipment/candidates?"+urlencode({"equipment":"杠铃,卧推凳"}))
            assert set(gear["candidates"]) == {"deadlift","bench_press"}
            plan = {"name":"复测计划","exercises":["squat","pull_up"],"sets":2,
                    "target_repetitions":6,"rest_seconds":30}
            assert request("/api/plan","PUT",plan) == request("/api/plan") == plan
            assert (folder/"data"/"plans.json").is_file()
            print("Health, LAN key, exercise catalog, demos, equipment and plan: OK")

            image = upload("image","test.jpg",photo.read_bytes(),"image/jpeg")
            assert image["detected"] and image["angle"] is not None and image["repetitions"] is None, image
            upload("image","invalid.jpg",b"not a photo","image/jpeg",400)
            sid = request("/api/session/start","POST",{"exercise":"squat"})["session_id"]
            src = cv2.imread(str(photo))
            h,w = src.shape[:2]
            src = cv2.resize(src,(round(w*384/max(w,h))//2*2,round(h*384/max(w,h))//2*2))

            def frame(img, ms, rotation=0, expected=200, truncated=False):
                raw = cv2.cvtColor(img,cv2.COLOR_BGR2RGBA).tobytes()
                query = urlencode(dict(width=img.shape[1],height=img.shape[0],ms=ms,rotation=rotation))
                return request(f"/api/session/{sid}/frame?{query}","POST",raw[:-1] if truncated else raw,
                               "application/octet-stream",expected)

            a = frame(src,100)
            b = frame(cv2.rotate(src,cv2.ROTATE_90_COUNTERCLOCKWISE),250,90)
            assert a["detected"] and b["detected"] and a["angle"] == b["angle"], (a,b)
            frame(src,200,expected=409)
            frame(src,300,expected=400,truncated=True)
            live = request(f"/api/session/{sid}/finish","POST")
            assert live["source"]=="live" and live["valid_frames"]==2
            assert request(f"/api/session/{sid}/finish","POST") == live
            frame(src,400,expected=409)
            print("Real pose photo, phone-format RGBA, 90-degree correction, stale and invalid frames: OK")

            path = folder/"fixture.mp4"
            h,w = src.shape[:2]
            writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),15,(w,h))
            assert writer.isOpened()
            try:
                for i in range(21):
                    affine = cv2.getRotationMatrix2D((w/2,h/2),(i-10)*.55,1)
                    writer.write(cv2.warpAffine(src,affine,(w,h),borderMode=cv2.BORDER_REPLICATE))
            finally:
                writer.release()
            clip = upload("video",path.name,path.read_bytes(),"video/mp4")
            assert clip["detected"] and clip["valid_frames"] > 1 and clip["duration_seconds"]==1.4, clip
            saved = request(f"/api/session/{clip['session_id']}/finish","POST")
            assert saved["source"]=="video" and request("/api/sessions")==[saved,live]
            assert len(list((folder/"data").iterdir())) == 2
            print("MP4 decode and pose inference, live/video review, idempotent history and upload cleanup: OK")
        except BaseException:
            print(log.read_text(encoding="utf-8",errors="replace"), file=sys.stderr)
            raise
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", type=Path, help="Path to the upright MediaPipe pose.jpg test image")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fitguide-smoke-") as tmp:
        exercise_server(args.photo, Path(tmp))
