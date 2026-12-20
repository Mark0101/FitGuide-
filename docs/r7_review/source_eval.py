# -*- coding: utf-8 -*-
"""Re-evaluate R7 adaptive/internal.json restricted to verified user-labelled actions (dataset default-zero rows treated as unknown)."""
import json, math
P = "C:/Users/L/WorkBuddy/2026-12-17-13-43-36/r7/FitGuide-Squat-R7-Lab/adaptive/internal.json"
d = json.load(open(P, encoding="utf-8"))
def f1(tp, fn, fp, extra=0):
    den = 2 * tp + fn + fp + extra
    return round(2 * tp / den, 3) if den else None
out = {}
print("%-4s %-8s %-13s | %-28s | %-24s" % ("split", "mode", "task", "all (tp/fp/fn/f1)", "user-only (tp/fp/fn/f1)"))
for split in ("val", "test"):
    out[split] = {}
    for mode in ("r6", "safe12", "carry12", "file12", "file15"):
        out[split][mode] = {}
        for task in ("shallow_depth", "forward_lean"):
            s = d[split][mode][task]
            a = s["audit"]["matched_sources"]
            u = a.get("user", {"n": 0, "positives": 0, "tp": 0, "fp": 0})
            ds = a.get("dataset", {"n": 0, "positives": 0, "tp": 0, "fp": 0})
            all_row = (s["tp"], s["fp"], s["fn"], round(s["strict_f1"], 3))
            fn_u = u["positives"] - u["tp"]
            user_row = (u["tp"], u["fp"], fn_u, f1(u["tp"], fn_u, u["fp"]))
            out[split][mode][task] = {"all": all_row, "user_only": user_row,
                                      "dataset_rows": ds.get("n"), "dataset_fp": ds.get("fp", 0),
                                      "user_rows": u.get("n"), "user_pos": u.get("positives")}
            print("%-4s %-8s %-13s | %-28s | %-24s ds_rows=%d ds_fp=%d user_rows=%d user_pos=%d" % (
                split, mode, task, str(all_row), str(user_row), ds.get("n", 0), ds.get("fp", 0), u.get("n", 0), u.get("positives", 0)))
json.dump(out, open("r7work/source_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
