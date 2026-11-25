"""MediaPipe pose extraction and exercise-independent temporal features."""
from __future__ import annotations

import hashlib
import math
import re
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from .fitness_aqa import image_files

JOINTS = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}
ANGLE_CHAINS = {
    "left_elbow_angle": (11, 13, 15), "right_elbow_angle": (12, 14, 16),
    "left_knee_angle": (23, 25, 27), "right_knee_angle": (24, 26, 28),
    "left_hip_angle": (11, 23, 25), "right_hip_angle": (12, 24, 26),
    "left_shoulder_angle": (23, 11, 13), "right_shoulder_angle": (24, 12, 14),
}
BASE_NAMES = [f"{name}_{axis}" for name in JOINTS for axis in ("x", "y", "z")]
BASE_NAMES += [f"{name}_visibility" for name in JOINTS]
BASE_NAMES += list(ANGLE_CHAINS) + ["trunk_inclination"]
SEQUENCE_NAMES = BASE_NAMES + [f"{name}_velocity" for name in BASE_NAMES]
STATISTICS = ("mean", "std", "min", "max", "q25", "q75")
QUALITY_MIN = .45


def task_coverage(visibility, error_code):
    """Fraction of original frames with the joints needed by this error visible."""
    visible = np.asarray(visibility) >= .5
    if error_code == "KIE":
        chains = [(23, 24, 25, 26, 27, 28)]
    elif error_code in {"KFE", "SS", "Knees"}:
        chains = [(23, 25, 27), (24, 26, 28)]
    elif error_code == "Elbow":
        chains = [(11, 12, 13, 14, 15, 16)]
    else:
        chains = [(11, 23, 25), (12, 24, 26)]
    return float(np.mean(np.any([visible[:, chain].all(axis=1) for chain in chains], axis=0)))


def cache_name(sample_id):
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", sample_id)[:60].strip("._") or "sample"
    return f"{stem}_{digest}.npz"


def _angle(points, a, b, c):
    u, v = points[:, a]-points[:, b], points[:, c]-points[:, b]
    denominator = np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1)
    cosine = np.sum(u*v, axis=-1)/np.where(denominator > 1e-8, denominator, np.nan)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _interpolate(values):
    result = values.copy()
    x = np.arange(len(result))
    for joint in range(result.shape[1]):
        for axis in range(3):
            series = result[:, joint, axis]
            valid = np.isfinite(series)
            if valid.sum() >= 2:
                result[:, joint, axis] = np.interp(x, x[valid], series[valid])
            elif valid.sum() == 1:
                result[:, joint, axis] = series[valid][0]
            else:
                result[:, joint, axis] = 0
    return result


def build_sequence(raw, target_length=32, visibility_threshold=.5):
    positions = np.asarray(raw["positions"], dtype=np.float64)
    visibility = np.asarray(raw["visibility"], dtype=np.float64)
    if positions.ndim != 3 or positions.shape[1:] != (33, 3) or visibility.shape != positions.shape[:2]:
        raise ValueError("原始姿态必须为 T×33×3 坐标和 T×33 可见度")
    if len(positions) < 2:
        raise ValueError("至少需要两帧有效姿态")
    old_x = np.linspace(0, 1, len(positions))
    new_x = np.linspace(0, 1, target_length)
    positions = np.stack([np.interp(new_x, old_x, positions[:, j, a])
                          for j in range(33) for a in range(3)], axis=1).reshape(target_length, 33, 3)
    visibility = np.stack([np.interp(new_x, old_x, visibility[:, j]) for j in range(33)], axis=1)
    positions[visibility < visibility_threshold] = np.nan
    left_hip, right_hip = positions[:, 23], positions[:, 24]
    left_shoulder, right_shoulder = positions[:, 11], positions[:, 12]
    center = np.nanmean(np.stack([left_hip, right_hip]), axis=0)
    torso = np.linalg.norm(np.nanmean(np.stack([left_shoulder, right_shoulder]), axis=0)-center, axis=-1)
    fallback = np.nanmedian(torso)
    if not np.isfinite(fallback) or fallback < 1e-6:
        fallback = 1
    torso = np.where(np.isfinite(torso) & (torso > 1e-6), torso, fallback)
    center = np.where(np.isfinite(center), center, 0)
    positions = _interpolate((positions-center[:, None, :])/torso[:, None, None])
    visibility = np.clip(visibility, 0, 1)
    base = [positions[:, idx, :] for idx in JOINTS.values()]
    selected = np.concatenate(base, axis=1)
    base_features = [selected, visibility[:, list(JOINTS.values())]]
    for chain in ANGLE_CHAINS.values():
        base_features.append(_angle(positions, *chain)[:, None])
    mid_hip = (positions[:, 23]+positions[:, 24])/2
    mid_shoulder = (positions[:, 11]+positions[:, 12])/2
    trunk = mid_shoulder-mid_hip
    inclination = np.degrees(np.arctan2(np.linalg.norm(trunk[:, [0, 2]], axis=1), np.abs(trunk[:, 1])+1e-8))
    base_features.append(inclination[:, None])
    base_array = np.concatenate(base_features, axis=1)
    base_array = np.nan_to_num(base_array, nan=0, posinf=0, neginf=0)
    velocity = np.gradient(base_array, new_x, axis=0)
    sequence = np.concatenate([base_array, velocity], axis=1).astype(np.float32)
    if sequence.shape[1] != len(SEQUENCE_NAMES):
        raise AssertionError("特征名称与特征维度不一致")
    coverage = float(np.mean(visibility[:, list(JOINTS.values())] >= visibility_threshold))
    return sequence, coverage


def summarize(sequence):
    values = np.asarray(sequence, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(SEQUENCE_NAMES) or len(values) < 2:
        raise ValueError("时序特征形状不正确")
    stats = [np.mean(values, axis=0), np.std(values, axis=0), np.min(values, axis=0),
             np.max(values, axis=0), np.quantile(values, .25, axis=0), np.quantile(values, .75, axis=0)]
    summary = np.concatenate(stats).astype(np.float32)
    names = [f"{name}_{stat}" for stat in STATISTICS for name in SEQUENCE_NAMES]
    return summary, names


def _resize(frame, longest=768):
    height, width = frame.shape[:2]
    if max(height, width) <= longest:
        return frame
    scale = longest/max(height, width)
    return cv2.resize(frame, (max(1, round(width*scale)), max(1, round(height*scale))), interpolation=cv2.INTER_AREA)


def read_frames(path, source_type, max_frames=96):
    path = Path(path)
    if source_type == "image":
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"无法读取图片: {path}")
        yield frame
        return
    if source_type == "frames":
        files = image_files(path)
        if len(files) < 2:
            raise ValueError(f"动作目录至少需要两张图片: {path}")
        indices = np.linspace(0, len(files)-1, min(max_frames, len(files))).round().astype(int)
        for index in dict.fromkeys(indices.tolist()):
            frame = cv2.imread(str(files[index]))
            if frame is not None:
                yield frame
        return
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"无法读取视频: {path}")
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if count < 2 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"视频帧数或帧率无效: {path}")
        wanted = set(np.linspace(0, count-1, min(max_frames, count)).round().astype(int).tolist())
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index in wanted:
                yield frame
            index += 1
    finally:
        capture.release()


def extract_pose(path, source_type, max_frames=96, pose_context=None):
    import mediapipe as mp

    rows, visible = [], []
    try:
        context = nullcontext(pose_context) if pose_context is not None else mp.solutions.pose.Pose(
            static_image_mode=source_type in {"frames", "image"}, model_complexity=1,
            min_detection_confidence=.5, min_tracking_confidence=.5)
    except FileNotFoundError as exc:
        package_path = str(Path(mp.__file__).resolve())
        if not package_path.isascii():
            raise RuntimeError("MediaPipe 无法从中文目录加载模型。请将训练环境放到纯英文路径（例如 C:\\FitGuide），或使用 Linux 云平台的 /workspace 目录。") from exc
        raise
    with context as pose:
        if pose_context is not None and source_type == "video":
            pose.reset()  # Do not carry tracking state between independent clips.
        for frame in read_frames(path, source_type, max_frames=max_frames):
            result = pose.process(cv2.cvtColor(_resize(frame), cv2.COLOR_BGR2RGB))
            if result.pose_world_landmarks and result.pose_landmarks:
                rows.append([(p.x, p.y, p.z) for p in result.pose_world_landmarks.landmark])
                current = []
                for image_point in result.pose_landmarks.landmark:
                    inside = .01 < image_point.x < .99 and .01 < image_point.y < .99
                    current.append(image_point.visibility if inside else 0)
                visible.append(current)
            else:
                rows.append(np.zeros((33, 3)))
                visible.append(np.zeros(33))
    if len(rows) < 1 or max(np.mean(row) for row in visible) <= 0:
        raise ValueError(f"未检测到足够的人体姿态: {path}")
    return {"positions": np.asarray(rows, dtype=np.float32), "visibility": np.asarray(visible, dtype=np.float32)}


def extract_file(path, source_type, target_length=32, max_frames=96):
    raw = extract_pose(path, source_type, max_frames=max_frames)
    if len(raw["positions"]) == 1:
        raw = {key: np.repeat(value, 2, axis=0) for key, value in raw.items()}
    sequence, coverage = build_sequence(raw, target_length=target_length)
    summary, names = summarize(sequence)
    return sequence, summary, coverage, names
