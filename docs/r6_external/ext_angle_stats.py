# -*- coding: utf-8 -*-
"""Summarize external cohort side-view bottom angles from the public dataset features."""
import csv, statistics as st

CSV = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/squat_repo/squat_dataset_publication-main/data/processed/features/side_features.csv"
rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
print("n reps", len(rows), "participants", len(set(r["participant"] for r in rows)))

def pct(v, q):
    v = sorted(v); k = (len(v) - 1) * q; f = int(k); c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)

for col in ["trunk_bottom_angle_deg", "left_knee_bottom_angle_deg", "right_knee_bottom_angle_deg",
            "trunk_max_deg", "trunk_min_deg", "trunk_range_deg"]:
    v = [float(r[col]) for r in rows]
    print(col, "min %.1f p10 %.1f med %.1f p90 %.1f max %.1f" % (min(v), pct(v, .1), st.median(v), pct(v, .9), max(v)))

print("\nper participant (trunk bottom median, knee bottom median, n):")
for p in sorted(set(r["participant"] for r in rows), key=lambda s: int(s.replace("side_person", ""))):
    sub = [r for r in rows if r["participant"] == p]
    tb = [float(r["trunk_bottom_angle_deg"]) for r in sub]
    kb = [(float(r["left_knee_bottom_angle_deg"]) + float(r["right_knee_bottom_angle_deg"])) / 2 for r in sub]
    print("  %-12s n=%d trunk med %.1f (%.1f-%.1f)  knee med %.1f (%.1f-%.1f)" % (
        p, len(sub), st.median(tb), min(tb), max(tb), st.median(kb), min(kb), max(kb)))
