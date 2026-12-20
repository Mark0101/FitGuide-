# -*- coding: utf-8 -*-
"""Depth-conditioned trunk-lean residual on the public 20-subject side cohort (100 standard squats)."""
import csv, statistics as st, math

CSV = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/squat_repo/squat_dataset_publication-main/data/processed/features/side_features.csv"
rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
y = [float(r["trunk_bottom_angle_deg"]) for r in rows]
x1 = [(float(r["left_knee_bottom_angle_deg"]) + float(r["right_knee_bottom_angle_deg"])) / 2 for r in rows]  # mean
x2 = [float(r["left_knee_bottom_angle_deg"]) for r in rows]  # front-facing leg in side view (left)
x3 = [float(r["right_knee_bottom_angle_deg"]) for r in rows]

def corr(a, b):
    ma, mb = st.mean(a), st.mean(b)
    num = sum((u - ma) * (v - mb) for u, v in zip(a, b))
    den = math.sqrt(sum((u - ma) ** 2 for u in a) * sum((v - mb) ** 2 for v in b))
    return num / den if den else 0.0

def ols(x, y):
    mx, my = st.mean(x), st.mean(y)
    b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sum((u - mx) ** 2 for u in x)
    a = my - b * mx
    res = [v - (a + b * u) for u, v in zip(x, y)]
    sd = st.stdev(res)
    return a, b, res, sd

for name, x in [("knee_mean", x1), ("knee_left", x2), ("knee_right", x3)]:
    a, b, res, sd = ols(x, y)
    print("%s: r=%.2f  trunk = %.1f + %.3f*knee  resid_sd=%.1f" % (name, corr(x, y), a, b, sd))

a, b, res, sd = ols(x1, y)
z = [r / sd for r in res]
print("\nresiduals (trunk - expected|knee_mean): sd %.1f, |z|>1.5: %d/100, z>1.5: %d/100" % (
    sd, sum(abs(v) > 1.5 for v in z), sum(v > 1.5 for v in z)))

# participant-level: median residual per participant, to see inter-person offsets
by = {}
for r, row in zip(res, rows):
    by.setdefault(row["participant"], []).append(r)
print("\nper-participant median residual (deg):")
for p in sorted(by, key=lambda s: int(s.replace("side_person", ""))):
    print("  %-12s %+5.1f" % (p, st.median(by[p])))

# what knee angle corresponds to median lean
print("\nmedian trunk %.1f, median knee_mean %.1f" % (st.median(y), st.median(x1)))
