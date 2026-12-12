"""回放一段视频，打印机位预检的逐秒判断。

用法:
    python tools/view_guide_demo.py "某段深蹲.mp4" --exercise squat
    python tools/view_guide_demo.py faqa/poses/33245_2.npz        # 免推理，直接读姿态

输出的是"如果这个人现在就站在镜头前，App 会说什么"：
角度、要转多少、哪些指标此刻算数。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import view_guide as vg  # noqa: E402


def frames_from_npz(path):
    blob = np.load(path, allow_pickle=True)
    for t, world, vis in zip(blob["t"], blob["world"], blob["vis"]):
        yield float(t), world, vis


def frames_from_video(path, max_seconds=60.):
    import cv2
    from backend.pose_engine import PoseEngine
    engine = PoseEngine()
    if not engine.available:
        raise SystemExit("姿态模型不可用：请先 pip install -r requirements.txt")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    step = max(1, int(round(fps / 7.)))          # 和小程序 145ms 取帧节奏对齐
    index, count = 0, 0
    try:
        while True:
            for _ in range(step):
                ok, frame = cap.read()
                if not ok:
                    return
                index += 1
            observation = engine.infer(frame)
            t = index / fps
            count += 1
            if t > max_seconds:
                return
            yield t, observation.world, observation.visibility
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="mp4/mov 视频，或 faqa/poses 下的 .npz")
    parser.add_argument("--exercise", default="squat")
    parser.add_argument("--max-seconds", type=float, default=60.)
    args = parser.parse_args()

    path = Path(args.source)
    if not path.exists():
        raise SystemExit(f"找不到 {path}")
    stream = frames_from_npz(path) if path.suffix == ".npz" else frames_from_video(path, args.max_seconds)

    guide = vg.CameraGuide(args.exercise)
    target = guide.target
    print(f"动作用户机位目标 facing ∈ {target[0]}°–{target[1]}°（0° 正对镜头，90° 完全侧身）\n")
    last = None
    locked_at = None
    for t, world, vis in stream:
        ratio = vg.axis_ratio(world, vis) if world is not None else None
        state = guide.observe(ratio, t)
        if state["phase"] == "ready" and locked_at is None:
            locked_at = t
        line = (state["phase"], state["hint"], tuple(state["muted"]))
        if line != last:
            visible = [c for c, ok in state["metrics"].items() if ok]
            print(f"{t:6.2f}s [{state['phase']:9s}] {state['hint']}")
            print(f"        可评：{'、'.join(visible) or '无'}"
                  f"　不评：{'、'.join(state['muted']) or '无'}")
        last = line
    print(f"\n{'锁定于 %.2fs' % locked_at if locked_at is not None else '全程未锁定'}"
          f"，重校 {guide.recalibrations} 次，最终 {guide.phase}"
          f"{'（已降级放行）' if guide.degraded else ''}")


if __name__ == "__main__":
    main()
