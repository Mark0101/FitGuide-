# -*- coding: utf-8 -*-
"""v11 config, adaptive-rate sweep: R6_ADAPT_HZ in {12, 10} on 20 public side videos (sequential for clean latency)."""
import subprocess, json, os, time

PY = "C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_py312/rt/python.exe"
HERE = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review"
RUNNER = HERE + "/run_monitor_v5.py"
VID = HERE + "/ext/squat_repo/squat_dataset_publication-main/data/raw/side/side_person%d.mp4"




PTS = {1: (0.547, 0.409), 2: (0.503, 0.421), 3: (0.509, 0.335), 4: (0.524, 0.371), 5: (0.502, 0.410),
       6: (0.512, 0.414), 7: (0.496, 0.440), 8: (0.487, 0.376), 9: (0.506, 0.461), 10: (0.508, 0.378),
       11: (0.512, 0.388), 12: (0.515, 0.337), 13: (0.490, 0.376), 14: (0.493, 0.364), 15: (0.488, 0.344),
       16: (0.530, 0.344), 17: (0.523, 0.368), 18: (0.499, 0.342), 19: (0.508, 0.369), 20: (0.471, 0.449)}


for HZ in ("12", "10"):
    out = HERE + "/ext/external_r6_side_v11_hz%s.json" % HZ
    repdir = HERE + "/ext/reports_v11_hz" + HZ
    os.makedirs(repdir, exist_ok=True)
    env = dict(os.environ); env["R6_GATE"] = "1"; env["R6_ADAPT"] = "1"; env["R6_DROP"] = "1"; env["R6_LOOK_CAP"] = "0.85"; env["R6_ADAPT_HZ"] = HZ
    all_res = {}
    for i in range(1, 21):
        t0 = time.time()
        rep = repdir + "/side_person%d.json" % i
        if os.path.exists(rep):
            os.remove(rep)
        px, py = PTS[i]
        p = subprocess.run([PY, RUNNER, VID % i, "side", str(px), str(py), rep], env=env,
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
        all_res["side_person%d" % i] = {"events": events, "summary": summary, "rc": p.returncode,
                                        "wall_s": round(time.time() - t0, 1),
                                        "stderr_tail": p.stderr[-300:] if p.stderr else ""}
        s2 = summary or {}
        print("hz", HZ, i, "rc", p.returncode, "events", s2.get("events"), "locked", s2.get("status_counts", {}).get("locked"), "n", s2.get("samples"), flush=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(all_res, f, ensure_ascii=False, indent=1)
print("all done")
