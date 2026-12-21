"""Use the exact live inference/coach for uploaded videos, without cloud calls."""
from __future__ import annotations

import math
import time

import cv2

from .equipment import EquipmentError
from .pose_engine import EXERCISES, Motion
from .realtime_coach import RealtimeCoach


def review_video(path, exercise, engine, owner="local", rotation=0):
    if exercise not in EXERCISES:
        raise EquipmentError(400, "本地逐次评价支持深蹲、硬拉、卧推、侧平举和引体向上")
    if not engine.available:
        raise EquipmentError(503, "本地姿态模型尚未启动")
    cap = cv2.VideoCapture(str(path))
    try:
        fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not cap.isOpened() or not all(math.isfinite(v) and v > 0 for v in (fps,count,width,height)):
            raise EquipmentError(400, "无法读取视频，请转换为 MP4 后重试")
        if fps > 240 or width*height > 20_000_000:
            raise EquipmentError(413, "视频帧率或分辨率过大，请先压缩")
        if count/fps > 90.1:
            raise EquipmentError(400, "本地视频评价最多 90 秒，请先裁剪")
        motion = Motion(exercise, "video", owner)
        motion.realtime = RealtimeCoach(exercise, EXERCISES[exercise])
        next_sample = 0.
        frame_no = 0
        started = time.monotonic()
        # Decode sequentially, preserving short actions rather than uniform 12-frame sampling.
        while frame_no/fps <= 90:
            if time.monotonic()-started > 110:
                raise EquipmentError(504, "本地分析超时，请裁剪更短的视频")
            ok, frame = cap.read()
            if not ok:
                break
            at = frame_no/fps
            if at+1e-6 >= next_sample:
                engine.analyze(frame, exercise, motion, at, rotation)
                next_sample = at+.1
            frame_no += 1
        if frame_no/fps > 90.1:
            raise EquipmentError(400, "实际解码视频超过 90 秒，请先裁剪")
        if not frame_no:
            raise EquipmentError(400, "视频中没有可读取画面")
        duration = frame_no/fps
        motion.duration_override = duration
        motion.realtime.interrupt(duration, "视频在本次动作完成前结束")
        summary = motion.summary()
        quality = summary["coaching"]
        if not quality["findings"]:
            quality["findings"] = [{"code": "observation", "status": "uncertain", "title":
                "本段未观察到完整动作" if not quality["complete_attempts"] else "已检查项目未触发提示，请结合逐次记录复核",
                "advice": "请确认所选动作正确，并从起始姿势录到还原。" if not quality["complete_attempts"] else "", "timestamps": []}]
        quality["status"] = "complete" if quality["complete_attempts"] and not quality["uncertain_attempts"] else "uncertain"
        return {**summary, "quality": quality, "detected": motion.realtime.visible > 0,
                "frames_analyzed": motion.sampled, "analysis_mode": "local"}
    finally:
        cap.release()
