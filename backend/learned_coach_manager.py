"""Session-scoped registry for the optional learned 3D coach.

Enabled only when FITGUIDE_LEARNED_COACH=1. Keeps the rule-based coaches as the
owner of ``form``; the learned payload is additive under ``form_learned`` so the
mini-program needs no UI change. Never raises into the request path.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

from .learned_coach3d import LearnedSquatCoach

ENABLED = os.environ.get("FITGUIDE_LEARNED_COACH", "") == "1"
MODEL = os.environ.get("FITGUIDE_LEARNED_MODEL", "")
STANDARD = os.environ.get("FITGUIDE_LEARNED_STANDARD", "")
ONLY_SQUAT = os.environ.get("FITGUIDE_LEARNED_ONLY_SQUAT", "1") == "1"
MAX_SESSIONS = 64  # cap learned sessions; evict oldest (live path owns its own lifecycle)

_lock = threading.Lock()
_sessions = {}


def _new():
    kwargs = {}
    if MODEL:
        kwargs["model"] = Path(MODEL)
    if STANDARD:
        kwargs["standard"] = Path(STANDARD)
    return LearnedSquatCoach(**kwargs)


_VIEW_TO_FRONTAL = {"正向": 0.9, "斜向": 0.6, "侧向": 0.2}


def update(sid, exercise, landmarks, world, t, view=None):
    """Return a learned payload dict, or {} when disabled/unavailable.

    ``view`` is the backend's coarse label (正向/斜向/侧向); mapped to the
    frontal score the coach uses for view-gated checks.
    """
    if not ENABLED or (ONLY_SQUAT and exercise != "squat"):
        return {}
    if landmarks is None:
        return {}
    frontal = _VIEW_TO_FRONTAL.get(view) if isinstance(view, str) else view
    try:
        with _lock:
            coach = _sessions.get(sid)
            if coach is None:
                if len(_sessions) >= MAX_SESSIONS:
                    _sessions.pop(next(iter(_sessions)))
                coach = _sessions[sid] = _new()
        return coach.update(landmarks, world, t, view=frontal)
    except Exception:
        # Optional feature must never break the main rule-based live path.
        return {}


def reset(sid):
    with _lock:
        coach = _sessions.get(sid)
        if coach:
            coach.reset()


def drop(sid):
    with _lock:
        _sessions.pop(sid, None)


def summary(sid):
    with _lock:
        coach = _sessions.get(sid)
        return coach.summary() if coach else None
