"""Prototype coaching references shared by live and uploaded-video analysis.

These values describe observable motion; they are not medical limits or
personalized training prescriptions. Keep threshold changes out of UI code.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CoachRules:
    visibility: float = .65
    gap_seconds: float = .75
    smoothing_seconds: float = .1
    coverage: float = .8
    assessment_gap: float = .5
    tempo_gap: float = .3
    fast_lowering_seconds: float = .4
    arm_difference: float = 28.
    arm_hold_seconds: float = .45
    torso_change: float = 18.
    torso_hold_seconds: float = .55
    view_window_seconds: float = .65
    view_change_degrees: float = 38.
    view_drift_degrees: float = 5.
    view_settle_seconds: float = .55


RULES = CoachRules()
