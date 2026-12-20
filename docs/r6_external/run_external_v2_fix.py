# -*- coding: utf-8 -*-
"""Re-run v2 for persons 1 and 17 after weak-array column fix; merge into external_r6_side_v2.json."""
import subprocess, json, os, time

PY = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_py312/rt/python.exe"
HERE = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review"
RUNNER = HERE + "/run_monitor_v2.py"
VID = HERE + "/ext/squat_repo/squat_dataset_publication-main/data/raw/side/side_person%d.mp4"
REP = HERE + "/ext/reports_v2/side_person%d.json"
OUT = HERE + "/ext/external_r6_side_v2.json"
PTS = {1: (0.547, 0.409), 17: (0.523, 0.368)}

d = json.load(open(OUT, encoding="utf-8"))
for i, (px, py) in PTS.items():
    rep = REP % i
    if os.path.exists(rep):
        os.remove(rep)
    p = subprocess.run([PY, RUNNER, VID % i, "side", str(px), str(py), rep],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    events, summary = [], None
    for line in p.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        if "bottom_s" in obj:
            events.append(obj)
        elif "samples" in obj:
            summary = obj
    d["side_person%d" % i] = {"events": events, "summary": summary, "rc": p.returncode,
                              "wall_s": 0, "stderr_tail": p.stderr[-300:] if p.stderr else ""}
    print(i, "rc", p.returncode, "events", (summary or {}).get("events"), (summary or {}).get("samples"), flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
print("merged")
