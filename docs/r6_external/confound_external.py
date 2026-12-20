# -*- coding: utf-8 -*-
"""External cohort: how much do the two heads' scores align with standing posture vs relative/depth-only quantities."""
import json, csv, statistics as st
feat = {}
for r in csv.DictReader(open("ext/squat_repo/squat_dataset_publication-main/data/processed/features/side_features.csv", encoding="utf-8-sig")):
    feat[(r["participant"], int(r["rep_id"]))] = r
D = json.load(open("ext/external_r6_side_v11.json", encoding="utf-8"))
def pear(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = (sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys)) ** .5
    return num / den if den else float("nan")
def resid(y, x):
    n = len(x); mx = sum(x) / n; my = sum(y) / n
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return [c - (my + b * (a - mx)) for a, c in zip(x, y)]
pts = []
for i in range(1, 21):
    v = D["side_person%d" % i]
    ev = {}
    for e in v["events"]:
        if "bottom_s" in e and "results" in e:
            r = e["results"]
            if "shallow_depth" in r or "forward_lean" in r:
                d = ev.setdefault(round(e["bottom_s"], 2), {})
                for k, val in r.items():
                    d[k] = val
    seg = list(csv.DictReader(open("ext/squat_repo/squat_dataset_publication-main/data/processed/segments/side/side_person%d_repetitions.csv" % i, encoding="utf-8-sig")))
    mids = [(int(s["rep_id"]), float(s["bottom_timestamp_ms"]) / 1000.) for s in seg]
    for t, e in sorted(ev.items()):
        rep = min(mids, key=lambda m: abs(m[1] - t))[0]
        r = feat.get(("side_person%d" % i, rep))
        if not r: continue
        if "forward_lean" not in e or "shallow_depth" not in e: continue
        lean = e["forward_lean"]["score"]; sh = e["shallow_depth"]["score"]
        pts.append(dict(p=i, rep=rep, lean=lean, shallow=sh,
                        trunk_bot=float(r["trunk_bottom_angle_deg"]), trunk_min=float(r["trunk_min_deg"]),
                        dtrunk=float(r["trunk_bottom_angle_deg"]) - float(r["trunk_min_deg"]),
                        knee=float(r["left_knee_bottom_angle_deg"])))
print("reps", len(pts))
for name, key in [("lean_head", "lean"), ("shallow_head", "shallow")]:
    S = [p[key] for p in pts]
    print(name,
          "| r with trunk_bot %.2f  with dtrunk %.2f  with trunk_min(standing) %.2f  with knee %.2f" % (
              pear(S, [p["trunk_bot"] for p in pts]), pear(S, [p["dtrunk"] for p in pts]),
              pear(S, [p["trunk_min"] for p in pts]), pear(S, [p["knee"] for p in pts])))
    # partial with trunk_bot controlling knee
    print("   partial ~trunk_bot|knee %.2f   partial ~knee|trunk_bot %.2f" % (
        pear(resid(S, [p["knee"] for p in pts]), resid([p["trunk_bot"] for p in pts], [p["knee"] for p in pts])),
        pear(resid(S, [p["trunk_bot"] for p in pts]), resid([p["knee"] for p in pts], [p["trunk_bot"] for p in pts]))))
# per-person medians
pm = []
for i in range(1, 21):
    q = [p for p in pts if p["p"] == i]
    pm.append(dict(lean=st.median([p["lean"] for p in q]), shallow=st.median([p["shallow"] for p in q]),
                   trunk_bot=st.median([p["trunk_bot"] for p in q]), dtrunk=st.median([p["dtrunk"] for p in q]),
                   trunk_min=st.median([p["trunk_min"] for p in q]), knee=st.median([p["knee"] for p in q])))
for name, key in [("lean_head", "lean"), ("shallow_head", "shallow")]:
    S = [p[key] for p in pm]
    print("per-person", name, "| ~trunk_min %.2f  ~dtrunk %.2f  ~knee %.2f" % (
        pear(S, [p["trunk_min"] for p in pm]), pear(S, [p["dtrunk"] for p in pm]), pear(S, [p["knee"] for p in pm])))
json.dump(dict(reps=pts, person_medians=pm), open("ext/confound_external.json", "w"), ensure_ascii=False, indent=1)
