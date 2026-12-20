# -*- coding: utf-8 -*-
"""Build a blind-ish audit worksheet: dataset good clips ranked by bottom trunk lean, per-rep rows with blank human verdict columns."""
import json, csv, statistics as st
D = json.load(open("ext/fl_label_features.json", encoding="utf-8"))
good = {}
for r in D:
    if r["tag"] == "dataset":
        good.setdefault(r["clip"], []).append(r)
rows = []
clip_stats = []
for clip, rs in good.items():
    le = [x["lean"] for x in rs if x.get("lean") is not None]
    if not le:
        continue
    med = st.median(le)
    frac = sum(1 for v in le if v >= 34.9) / len(le)
    clip_stats.append((med, frac, clip, len(rs)))
clip_stats.sort(reverse=True)
with open("ext/audit_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["priority", "clip", "label_source", "n_reps_valid", "lean_median_deg", "frac_lean_ge_34.9",
                "rep", "lean_bottom_deg", "dlean_deg", "knee_bottom_deg", "human_forward_lean_0_or_1", "human_note_error_type"])
    for pr, (med, frac, clip, n) in enumerate(clip_stats, 1):
        rs = sorted(good[clip], key=lambda x: x.get("rep", 0) if isinstance(x.get("rep"), int) else str(x.get("rep", "")))
        for x in rs:
            w.writerow([pr, clip, "dataset", n, round(med, 1), round(frac, 2),
                        x.get("rep"), round(x["lean"], 1) if x.get("lean") is not None else "",
                        round(x.get("dlean", float("nan")), 1) if x.get("dlean") is not None else "",
                        round(x.get("knee", float("nan")), 1) if x.get("knee") is not None else "", "", ""])
print("clips", len(clip_stats), "rows", sum(n for _, _, _, n in clip_stats))
for med, frac, clip, n in clip_stats:
    print("%5.1f  %.2f  %-38s n=%d" % (med, frac, clip, n))
