# -*- coding: utf-8 -*-
"""Regression: run v0/unpatched, v2 (dedupe+seed), v3 (+sim floor .55) on internal videos."""
import subprocess, json, os
PY = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_py312/rt/python.exe"
HERE = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review"
VIDDIR = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib/videos_squat"
CLIPS = {"subject_026_squat_good_diagonal": (0.49, 0.52), "subject_026_squat_bad_diagonal": (0.436, 0.696)}
os.makedirs(HERE + "/ext/internal_reg", exist_ok=True)
env3 = dict(os.environ); env3["R6_SIM_FLOOR"] = "0.55"
env8 = dict(os.environ); env8["R6_GATE"] = "1"; env8["R6_ADAPT"] = "1"
ONLY = os.environ.get("R6_ONLY")
for tag, runner, env in [("v0", "/run_monitor.py", None), ("v2", "/run_monitor_v2.py", None), ("v3", "/run_monitor_v2.py", env3), ("v8", "/run_monitor_v5.py", env8)]:
    if ONLY and tag != ONLY: continue
    for clip, (px, py) in CLIPS.items():
        rep = HERE + "/ext/internal_reg/%s_%s.json" % (tag, clip)
        if os.path.exists(rep): os.remove(rep)
        p = subprocess.run([PY, HERE + runner, VIDDIR + "/" + clip + ".mp4", "diagonal", str(px), str(py), rep], env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        summ = None; n_ev = 0; hits = {"forward_lean": 0, "shallow_depth": 0}
        for line in p.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"): continue
            try: obj = json.loads(line)
            except Exception: continue
            if "bottom_s" in obj:
                n_ev += 1
                for k, v in obj.get("results", {}).items():
                    if v.get("hit"): hits[k] = hits.get(k, 0) + 1
            elif "samples" in obj:
                summ = obj
        s = summ or {}
        print("%s %-34s rc=%d samples=%s events=%s hits=%s status=%s" % (
            tag, clip, p.returncode, s.get("samples"), s.get("events"), hits, s.get("status_counts")), flush=True)
        if p.returncode != 0:
            print("   ERR:", p.stderr[-200:])
