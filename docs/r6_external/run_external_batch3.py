# -*- coding: utf-8 -*-
"""Run remaining 4 side videos with unique-box points and merge into external_r6_side.json."""
import subprocess, json, os, time

PY = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_py312/rt/python.exe"
HERE = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review"
RUNNER = HERE + "/run_monitor.py"
VID = HERE + "/ext/squat_repo/squat_dataset_publication-main/data/raw/side/side_person%d.mp4"
REP = HERE + "/ext/reports/side_person%d.json"
OUT = HERE + "/ext/external_r6_side.json"

d = json.load(open(OUT, encoding="utf-8"))
TODO = {2: (0.30, 0.40), 5: (0.30, 0.40), 11: (0.33, 0.30), 14: (0.30, 0.30)}
for i, (px, py) in TODO.items():
    t0 = time.time()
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
                              "wall_s": round(time.time() - t0, 1),
                              "stderr_tail": p.stderr[-300:] if p.stderr else ""}
    s = summary or {}
    print(i, "rc", p.returncode, "samples", s.get("samples"), "events", s.get("events"), flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
print("merged")
