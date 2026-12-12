"""Metric tier policy: which observations may become user-facing conclusions.

A metric that has not cleared validation must not speak to the user, even when
the provider happily returns a confident label. This module is the single gate
in front of every user-visible finding, so a downgrade is a data change
(``metric_tiers.json``) rather than a code change.

Unknown codes fail open on purpose: the table is a downgrade list, and a new
upstream code must keep working until someone deliberately classifies it. The
test suite pins every known code, so a new one cannot slip in unnoticed.
"""
from __future__ import annotations

import json
from pathlib import Path

SPEC = Path(__file__).with_name("metric_tiers.json")
_research_title = "本版不给出结论"
_cache = None


def policy():
    global _cache
    if _cache is None:
        try:
            blob = json.loads(SPEC.read_text(encoding="utf-8-sig"))
            if not isinstance(blob, dict) or not isinstance(blob.get("codes"), dict):
                raise ValueError("metric_tiers.json 结构不正确")
            _cache = blob
        except (OSError, ValueError):
            _cache = {"tiers": {}, "codes": {}}
    return _cache


def entry(code):
    return (policy().get("codes") or {}).get(code) or {}


def tier(code):
    name = entry(code).get("tier")
    return name if name in (policy().get("tiers") or {}) else "review"


def rule(code):
    return (policy().get("tiers") or {}).get(tier(code)) or {}


def surface(code):
    """May this code ever appear in front of the user?"""
    return bool(rule(code).get("surface", True))


def scored(code):
    return bool(rule(code).get("scored", False))


def name(code):
    return entry(code).get("name") or str(code)


def downgrade(finding):
    """Strip a non-surfaced finding down to a research record.

    The original provider score is kept so offline analysis still works; only
    the conclusion, the advice and the user-facing title are removed.
    """
    if not isinstance(finding, dict):
        return finding
    code = finding.get("code")
    if not code or surface(code):
        return finding
    out = dict(finding)
    text = (entry(code).get("downgrade") or {}).get("title") or f"{name(code)}：{_research_title}"
    out.update(status="research_only", surface=False, tier=tier(code),
               title=text, advice="", timestamps=[], segments=[], evidence_count=0,
               reason=finding.get("reason") or "未通过验证门槛，仅记录用于研究")
    return out


def feedback(findings):
    """The user-facing feedback list: only surfaced errors survive."""
    return [{"code": f["code"], "text": f["title"] + "。" + f.get("advice", "")}
            for f in findings
            if isinstance(f, dict) and f.get("status") == "error_detected"
            and surface(f.get("code"))]


def audible(code):
    """Voice prompts are the strongest claim; they need a live tier."""
    return surface(code) and bool(rule(code).get("voice"))
