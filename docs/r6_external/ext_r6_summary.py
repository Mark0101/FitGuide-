# -*- coding: utf-8 -*-
"""Aggregate R6 monitor results on the 20 public side-view videos."""
import json, statistics as st

D = json.load(open("C:/Users/L/WorkBuddy/2026-12-17-13-43-36/review/ext/external_r6_side.json", encoding="utf-8"))
ok = {k: v for k, v in D.items() if v["rc"] == 0}
print("processed", len(ok), "/", len(D))
tot_ev = {}; lean_scores = []; shallow_scores = []; lean_hits = 0; sh_hits = 0; p95 = []
for k in sorted(ok, key=lambda s: int(s.replace("side_person", ""))):
    v = ok[k]; s = v["summary"]; ev = s["events"] or {}
    fe = ev.get("forward_lean_events", 0); se = ev.get("shallow_depth_events", 0)
    fa = ev.get("forward_lean_alerts", 0); sa = ev.get("shallow_depth_alerts", 0)
    p95 += s["compute_ms_p50_p95"] and [s["compute_ms_p50_p95"][1]]
    # event-level scores
    ls = [e["results"]["forward_lean"]["score"] for e in v["events"] if "forward_lean" in e.get("results", {})]
    ss = [e["results"]["shallow_depth"]["score"] for e in v["events"] if "shallow_depth" in e.get("results", {})]
    lean_scores += ls; shallow_scores += ss
    print("%-14s samples %3d locked %3d%%  lean_ev %d (max %.2f) alerts %d | shallow_ev %d (max %.2f) alerts %d | p50/p95 %.0f/%.0f" % (
        k, s["samples"], round(100 * s["status_counts"].get("locked", 0) / max(1, s["samples"])),
        fe, max(ls) if ls else float("nan"), fa, se, max(ss) if ss else float("nan"), sa,
        s["compute_ms_p50_p95"][0], s["compute_ms_p50_p95"][1]))
print("\nTOTAL forward_lean: events %d, alerts %d | shallow: events %d, alerts %d" % (
    sum((v["summary"]["events"] or {}).get("forward_lean_events", 0) for v in ok.values()),
    sum((v["summary"]["events"] or {}).get("forward_lean_alerts", 0) for v in ok.values()),
    sum((v["summary"]["events"] or {}).get("shallow_depth_events", 0) for v in ok.values()),
    sum((v["summary"]["events"] or {}).get("shallow_depth_alerts", 0) for v in ok.values())))
print("forward_lean scores (n=%d): max %.3f p90 %.3f median %.3f" % (len(lean_scores), max(lean_scores), sorted(lean_scores)[int(.9 * len(lean_scores))], st.median(lean_scores)))
print("shallow scores (n=%d): max %.3f p90 %.3f median %.3f" % (len(shallow_scores), max(shallow_scores), sorted(shallow_scores)[int(.9 * len(shallow_scores))], st.median(shallow_scores)))
print("compute p95 across videos: median %.0f ms, max %.0f ms" % (st.median(p95), max(p95)))
print("failed:", [k for k, v in D.items() if v["rc"] != 0])
