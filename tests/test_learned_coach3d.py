"""Smoke test: learned 3D squat coach runs on real extracted MediaPipe frames."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.learned_coach3d import LearnedSquatCoach, COCO, map_full33_to_coco17  # noqa: E402

CF = Path("C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/squatdata/mediapipe/squat_side_m1_12_0.npz")


def test_runs_on_real_frames():
    assert CF.exists(), CF
    data = np.load(CF, allow_pickle=True)
    xy = data["xy"][:, 0, 0].copy().astype(np.float32)  # [T,17,3] in ~720x560 px
    xy[..., 0] /= 720.0  # to normalised [0,1], like real MediaPipe landmarks
    xy[..., 1] /= 560.0
    coach = LearnedSquatCoach(window_seconds=4, update_every=2)
    last = None
    for i in range(len(xy)):
        lm = np.zeros((33, 3), np.float32)
        for j, src in enumerate(COCO):
            lm[src] = np.clip(xy[i, j], 0, 0.9999)
        last = coach.update(lm, np.zeros((33, 3), np.float32), i / 20.0, view=0.2)
    assert last is not None
    assert coach.updates > 0, "expected at least one rolling inference"
    assert last["version"].startswith("focus3d")
    assert last["calibrated"] is False
    assert last["learned"] is True
    assert "notice" in last
    # Common-error issues must be structured and honestly labelled.
    for issue in last["issues"]:
        assert "code" in issue and "title" in issue and "text" in issue
        assert issue["review"] is True
        assert "common_error" in issue and "view_required" in issue
    print("OK updates=", coach.updates,
          "infer_ms_med=", round(float(np.median(coach.infer_ms)), 2),
          "action=", coach._action_name(),
          "geo=", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in coach._last_geo.items()},
          "issues=", last["issues"],
          "reps=", len(coach._reps))


def test_map_coco_indices():
    from backend.learned_coach3d import REF_W, REF_H
    lm = np.zeros((33, 3), np.float32)
    for j, src in enumerate(COCO):
        lm[src] = [0.5, 0.6, 0.9]
    out = map_full33_to_coco17(lm)
    assert out.shape == (17, 3)
    assert abs(out[0, 0] - 0.5 * REF_W) < 0.1
    assert abs(out[0, 1] - 0.6 * REF_H) < 0.1
    assert abs(out[0, 2] - 0.9) < 1e-5 and abs(out[11, 2] - 0.9) < 1e-5


if __name__ == "__main__":
    test_map_coco_indices()
    test_runs_on_real_frames()
