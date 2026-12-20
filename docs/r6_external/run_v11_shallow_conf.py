# -*- coding: utf-8 -*-
"""Run v11 config on 3 user-labelled shallow-positive internal clips to inspect confidence of shallow TPs."""
import subprocess, json, os, time
PY = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_py312/rt/python.exe"
HERE = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review"
RUNNER = HERE + "/run_monitor_v5.py"
VID = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib/videos_squat/"
CLIPS = [("subject_022_squat_bad_diagonal", "diagonal", 0.482, 0.535),
         ("subject_009_squat_bad_side", "side", 0.451, 0.576),
         ("subject_021_squat_bad_side", "side", 0.623, 0.565)]
env = dict(os.environ); env["R6_GATE"] = "1"; env["R6_ADAPT"] = "1"; env["R6_DROP"] = "1"; env["R6_LOOK_CAP"] = "0.85"
os.makedirs(HERE + "/ext/internal_reg", exist_ok=True)
for clip, view, px, py in CLIPS:
    rep = HERE + "/ext/internal_reg/v11conf_%s.json" % clip
    if os.path.exists(rep): os.remove(rep)
    t0 = time.time()
    p = subprocess.run([PY, RUNNER, VID + clip + ".mp4", view, str(px), str(py), rep], env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    open(HERE + "/ext/internal_reg/v11conf_%s.log" % clip, "w", encoding="utf-8").write(p.stdout or "")
    print(clip, "rc", p.returncode, "wall", round(time.time() - t0, 1), flush=True)
    if p.returncode != 0:
        print((p.stderr or "")[-400:])
