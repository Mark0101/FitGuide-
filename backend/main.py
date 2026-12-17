from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .pose_engine import EXERCISES, PoseEngine
from . import learned_coach_manager as learned_coach
from .equipment import EquipmentDetector, EquipmentError
from .auth import AuthService
from .quality import QualityClassifier, EXERCISES as QUALITY_EXERCISES, TASKS as IMAGE_QUALITY_EXERCISES
from .video_review import review_video

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FITGUIDE_DATA_DIR", ROOT/"data"))
DATA.mkdir(parents=True, exist_ok=True)
DEMOS = ROOT/"data"/"demo_videos.json"
auth = AuthService()
IMAGE_MAX = 10*1024*1024
VIDEO_MAX = 40*1024*1024
EQUIPMENT = ["杠铃", "深蹲架", "卧推凳", "哑铃", "单杠"]
store_lock = threading.RLock()
video_gate = threading.BoundedSemaphore(1)

app = FastAPI(title="FitGuide", version="0.6.0",
              docs_url=None if auth.production else "/docs",
              redoc_url=None if auth.production else "/redoc",
              openapi_url=None if auth.production else "/openapi.json")
engine = PoseEngine()
equipment_detector = EquipmentDetector()
quality_classifier = QualityClassifier()
quality_sessions = {}


def quality_session(summary, owner):
    sid = uuid.uuid4().hex
    with store_lock:
        now = time.monotonic()
        for key in list(quality_sessions):
            if now-quality_sessions[key][2] > 1800:
                quality_sessions.pop(key)
        if len(quality_sessions) >= 256:
            quality_sessions.pop(next(iter(quality_sessions)))
        quality_sessions[sid] = (owner, summary, now)
    return {**summary, "session_id": sid}


def authenticate(request: Request):
    return auth.owner(request)


def exercise_id(value):
    if value not in EXERCISES:
        raise HTTPException(400, "请选择支持的动作")
    return value


def pose_required():
    if not engine.available:
        raise HTTPException(503, "分析服务的姿态模型没有启动")


def data_path(name, owner=None):
    directory = DATA
    if auth.production:
        directory = DATA/"users"/hashlib.sha256(owner.encode()).hexdigest()
        directory.mkdir(parents=True, exist_ok=True)
    return directory/name


def read(name, default, owner=None):
    path = data_path(name, owner)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def write(name, value, owner=None):
    path = data_path(name, owner)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def get_motion(sid, owner):
    motion = engine.session(sid, owner)
    if not motion:
        raise HTTPException(404, "训练已过期，请开始新一组")
    return motion


def save_record(summary, sid, source, owner):
    with store_lock:
        rows = read("sessions.json", [], owner)
        for row in reversed(rows):
            if row.get("session_id") == sid:
                return row
        row = {**summary, "session_id": sid, "source": source, "created_at": time.time()}
        write("sessions.json", [*rows[-499:], row], owner)
        return row


class Start(BaseModel):
    exercise: str


class WechatLogin(BaseModel):
    code: str = Field(min_length=1, max_length=256)


class Plan(BaseModel):
    name: str = Field(default="我的训练计划", min_length=1, max_length=30)
    exercises: list[str] = Field(default_factory=list, max_length=5)
    target_repetitions: int = Field(default=8, ge=1, le=50)
    sets: int = Field(default=3, ge=1, le=12)
    rest_seconds: int = Field(default=60, ge=0, le=600)


@app.get("/health/live")
def live_health():
    return {"ok": True}


@app.post("/api/auth/wechat")
def wechat_login(body: WechatLogin):
    return auth.exchange_code(body.code)


@app.get("/health", dependencies=[Depends(authenticate)])
def health():
    return {"ok": True, "pose_engine_available": engine.available, "version": app.version,
            "realtime_coaching": {"available": engine.available, "provider": "local-pose-rules", "exercises": list(EXERCISES)},
            "equipment_model": equipment_detector.status(), "quality_model": quality_classifier.status()}


@app.get("/api/exercises", dependencies=[Depends(authenticate)])
def exercises():
    catalog = {**EXERCISES, "barbell_row": {"name": "杠铃划船", "equipment": ["杠铃"]},
               "overhead_press": {"name": "肩上推举", "equipment": ["杠铃"]}}
    return [{"id": k, "name": v["name"], "equipment": v["equipment"],
             "quality_supported": k in QUALITY_EXERCISES, "live_supported": k in EXERCISES,
             "local_review_supported": k in EXERCISES, "realtime_coaching_supported": k in EXERCISES}
            for k,v in catalog.items()]


@app.get("/api/demo-videos", dependencies=[Depends(authenticate)])
def demos():
    return json.loads(DEMOS.read_text(encoding="utf-8-sig"))


@app.get("/api/equipment/candidates", dependencies=[Depends(authenticate)])
def candidates(equipment: str = ""):
    labels = set(equipment.split(",")) & set(EQUIPMENT)
    return {"confirmed_equipment": sorted(labels), "candidates": [
        k for k,v in EXERCISES.items() if set(v["equipment"]) <= labels]}


@app.get("/api/equipment/status", dependencies=[Depends(authenticate)])
def equipment_status():
    return equipment_detector.status()


@app.post("/api/equipment/detect", dependencies=[Depends(authenticate)])
def detect_equipment(image: UploadFile = File(...)):
    data = image.file.read(IMAGE_MAX+1)
    if len(data) > IMAGE_MAX:
        raise HTTPException(413, "图片超过 10 MB，请先压缩")
    try:
        result = equipment_detector.detect(data)
    except EquipmentError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    result["candidates"] = [k for k,v in EXERCISES.items()
                            if set(v["equipment"]) <= set(result["equipment"])]
    return result


@app.post("/api/session/start")
def start(body: Start, owner: str = Depends(authenticate)):
    pose_required()
    return {"session_id": engine.new(exercise_id(body.exercise), owner=owner)}


@app.post("/api/session/{sid}/frame")
async def live_frame(sid: str, request: Request, width: int, height: int, ms: int,
                     rotation: int = 0, reset: bool = False, owner: str = Depends(authenticate)):
    pose_required()
    motion = get_motion(sid, owner)
    if motion.source != "live":
        raise HTTPException(409, "这是视频分析会话")
    if not (64 <= width <= 480 and 64 <= height <= 480 and 0 <= ms <= 7_200_000 and rotation in (0,90,180,270)):
        raise HTTPException(400, "摄像头帧尺寸、方向或时间无效")
    size = width*height*4
    data = bytearray()
    async for chunk in request.stream():
        if len(data)+len(chunk)>size:
            raise HTTPException(413, "摄像头帧过大")
        data.extend(chunk)
    if len(data) != size:
        raise HTTPException(400, "摄像头帧不完整")
    frame = cv2.cvtColor(np.frombuffer(data, np.uint8).reshape(height,width,4), cv2.COLOR_RGBA2BGR)
    result = await run_in_threadpool(engine.analyze, frame, motion.exercise, motion, ms/1000, rotation, reset)
    if result is None:
        return JSONResponse({"detail":"训练已结束或该帧已过期"}, status_code=409)
    # Optional learned 3D coach (FITGUIDE_LEARNED_COACH=1). Additive only:
    # the rule coach still owns "form"; the mini-program needs no UI change.
    if reset:
        learned_coach.reset(sid)
    pose = result.get("pose") or {}
    if pose.get("landmarks"):
        extra = learned_coach.update(sid, motion.exercise, pose["landmarks"], None, ms/1000,
                                     view=result.get("view"))
        if extra:
            result["form_learned"] = extra
    return result


@app.post("/api/session/{sid}/finish")
def finish(sid: str, owner: str = Depends(authenticate)):
    with store_lock:
        for row in reversed(read("sessions.json", [], owner)):
            if row.get("session_id") == sid:
                return row
        pending = quality_sessions.get(sid)
        if pending and pending[0] == owner and time.monotonic()-pending[2] <= 1800:
            result = save_record(pending[1], sid, "video", owner)
            quality_sessions.pop(sid, None)
            return result
    motion = get_motion(sid, owner)
    with motion.lock:
        motion.ended = True
        motion.coach.interrupt(motion.last_input or 0., "训练结束时本次动作尚未完整还原")
        return save_record(motion.summary(), sid, motion.source, owner)


@app.post("/api/analyze/image", dependencies=[Depends(authenticate)])
def analyze_image(image: UploadFile = File(...), exercise: str = Form(...)):
    if exercise not in IMAGE_QUALITY_EXERCISES:
        raise HTTPException(400, "图片评价支持深蹲深度和划船姿态；肩上推举请上传短视频")
    data = image.file.read(IMAGE_MAX+1)
    if len(data)>IMAGE_MAX:
        raise HTTPException(413, "图片超过 10 MB")
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > 20_000_000:
                raise HTTPException(413, "图片超过 2000 万像素，请先缩小")
    except Image.DecompressionBombError:
        raise HTTPException(413, "图片超过 2000 万像素，请先缩小") from None
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "无法读取图片，请使用 JPG 或 PNG") from None
    if not video_gate.acquire(blocking=False):
        raise HTTPException(429, "正在分析另一份媒体，请稍后再试")
    try:
        from .equipment import prepare_image
        jpeg, _ = prepare_image(data)
        return quality_classifier.result(exercise, [quality_classifier.classify(jpeg, 0, exercise)])
    except EquipmentError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    finally:
        video_gate.release()


@app.post("/api/analyze/video")
def analyze_video(video: UploadFile = File(...), exercise: str = Form(...),
                  owner: str = Depends(authenticate)):
    if exercise not in QUALITY_EXERCISES:
        raise HTTPException(400, "上传评价支持杠铃深蹲、杠铃划船和肩上推举")
    try:
        quality_classifier.require_configured(exercise, video=True)
    except EquipmentError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    suffix = Path(video.filename or "").suffix.lower()
    if suffix not in (".mp4", ".mov", ".m4v"):
        suffix = ".mp4"
    if not video_gate.acquire(blocking=False):
        raise HTTPException(429, "正在分析另一个视频，请稍后再试")
    try:
        with tempfile.TemporaryDirectory(dir=DATA) as directory:
            path = Path(directory)/("clip"+suffix)
            with path.open("wb") as output:
                total = 0
                while chunk := video.file.read(1024*1024):
                    total += len(chunk)
                    if total>VIDEO_MAX:
                        raise HTTPException(413, "视频超过 40 MB，请先裁剪")
                    output.write(chunk)
            try:
                summary = quality_classifier.video(path, exercise)
                return quality_session(summary, owner)
            except EquipmentError as exc:
                raise HTTPException(exc.status, str(exc)) from None
    finally:
        video_gate.release()


@app.get("/api/sessions")
def sessions(owner: str = Depends(authenticate)):
    with store_lock:
        return list(reversed(read("sessions.json", [], owner)[-100:]))


@app.get("/api/plan")
def get_plan(owner: str = Depends(authenticate)):
    with store_lock:
        return read("plans.json", Plan().model_dump(), owner)


@app.put("/api/plan")
def set_plan(plan: Plan, owner: str = Depends(authenticate)):
    for item in plan.exercises:
        exercise_id(item)
    result = plan.model_dump()
    result["exercises"] = list(dict.fromkeys(result["exercises"]))
    with store_lock:
        write("plans.json", result, owner)
    return result


@app.post("/api/analyze/video-review")
def analyze_video_review(video: UploadFile = File(...), exercise: str = Form(...),
                         rotation: int = Form(0), owner: str = Depends(authenticate)):
    pose_required()
    exercise_id(exercise)
    if rotation not in (0,90,180,270):
        raise HTTPException(400, "视频方向只支持 0、90、180、270 度")
    if not video_gate.acquire(blocking=False):
        raise HTTPException(429, "正在分析另一份媒体，请稍后再试；实时训练仍可继续")
    try:
        with tempfile.TemporaryDirectory(dir=DATA) as directory:
            path = Path(directory)/"upload.mp4"
            total = 0
            with path.open("wb") as output:
                while chunk := video.file.read(1024*1024):
                    total += len(chunk)
                    if total > VIDEO_MAX:
                        raise HTTPException(413, "视频超过 40 MB，请先裁剪")
                    output.write(chunk)
            if not total:
                raise HTTPException(400, "上传的视频为空")
            try:
                summary = review_video(path, exercise, engine, owner, rotation)
                return quality_session(summary, owner) if summary["detected"] else {**summary, "session_id": None}
            except EquipmentError as exc:
                raise HTTPException(exc.status, str(exc)) from None
    finally:
        video_gate.release()
