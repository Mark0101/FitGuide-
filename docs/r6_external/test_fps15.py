# -*- coding: utf-8 -*-
import subprocess, json, os
PY = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_py312/rt/python.exe"
HERE = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review"
VID = HERE + "/ext/squat_repo/squat_dataset_publication-main/data/raw/side/side_person%d.mp4"
PTS = {14: (0.493, 0.364), 16: (0.530, 0.344), 17: (0.523, 0.368)}
env = dict(os.environ); env["R6_SIM_FLOOR"] = "0.55"; env["R6_FPS"] = "15"
for i, (px, py) in PTS.items():
    rep = HERE + "/ext/reports_v4/p%d.json" % i
    os.makedirs(HERE + "/ext/reports_v4", exist_ok=True)
    if os.path.exists(rep): os.remove(rep)
    p = subprocess.run([PY, HERE + "/run_monitor_v4.py", VID % i, "side", str(px), str(py), rep], env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    ev = {}; summ = None; n_ev = 0
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try: o = json.loads(line)
            except Exception: continue
            if "bottom_s" in o and "results" in o: n_ev += 1
            if "samples" in o: summ = o
    s = summ or {}
    print(i, "rc", p.returncode, "samples", s.get("samples"), "event_lines", n_ev, "events", s.get("events"),
          "p50/p95", [round(x, 1) for x in s.get("compute_ms_p50_p95", [])], flush=True)
