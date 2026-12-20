# -*- coding: utf-8 -*-
"""Match v2 R6 shallow events to the public dataset's per-rep knee angles to see what the shallow score tracks."""
import csv, json, glob, os, statistics as st, math
from pathlib import Path

ROOT = Path(r"C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/squat_repo/squat_dataset_publication-main")
V2 = Path(r"C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/external_r6_side_v2.json")
d = json.load(open(V2, encoding="utf-8"))

feat = {}
for r in csv.DictReader(open(ROOT / "data/processed/features/side_features.csv", encoding="utf-8-sig")):
    feat[(r["participant"], int(r["rep_id"]))] = r

recs = []
for i in range(1, 21):
    part = "side_person%d" % i
    reps = {}
    p = ROOT / ("data/processed/segments/side/side_person%d_repetitions.csv" % i)
    if not p.exists():
        print("missing seg", part); continue
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        reps[int(r["rep_id"])] = float(r["bottom_timestamp_ms"]) / 1000.0
    ev = d[part]["events"]
    for e in ev:
        if "shallow_depth" not in e.get("results", {}):
            continue
        tb = e["bottom_s"]
        rid = min(reps, key=lambda k: abs(reps[k] - tb))
        if abs(reps[rid] - tb) > 0.8:
            continue
        f = feat.get((part, rid))
        if f is None:
            continue
        kb = (float(f["left_knee_bottom_angle_deg"]) + float(f["right_knee_bottom_angle_deg"])) / 2
        tb_deg = float(f["trunk_bottom_angle_deg"])
        sh = e["results"]["shallow_depth"]
        recs.append({"part": part, "rep": rid, "t": tb, "score": sh["score"], "hit": sh["hit"],
                     "knee": kb, "trunk": tb_deg, "knee_range": float(f["left_knee_range_deg"])})

print("matched events:", len(recs))
def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    num = sum((u - ma) * (v - mb) for u, v in zip(a, b))
    den = math.sqrt(sum((u - ma) ** 2 for u in a) * sum((v - mb) ** 2 for v in b))
    return num / den if den else 0.0
xs = [r["score"] for r in recs]; ks = [r["knee"] for r in recs]; ts = [r["trunk"] for r in recs]
print("corr(score, knee_bottom)=%.2f  corr(score, trunk_bottom)=%.2f" % (corr(xs, ks), corr(xs, ts)))
print("\nhits:")
for r in recs:
    if r["hit"]:
        print("  %-13s rep%d t=%.2f score=%.3f knee=%.1f trunk=%.1f" % (r["part"], r["rep"], r["t"], r["score"], r["knee"], r["trunk"]))
print("\nper-person matched: n, median score, median knee, max score, n hits")
by = {}
for r in recs:
    by.setdefault(r["part"], []).append(r)
for p in sorted(by, key=lambda s: int(s.replace("side_person", ""))):
    v = by[p]
    print("  %-13s n=%d  score med %.2f max %.2f | knee med %.1f | hits %d" % (
        p, len(v), st.median([x["score"] for x in v]), max(x["score"] for x in v),
        st.median([x["knee"] for x in v]), sum(x["hit"] for x in v)))
json.dump(recs, open(r"C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/shallow_match_v2.json", "w"), indent=1)
