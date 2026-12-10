"""Per-session camera/body orientation continuity, using 3D shoulder direction.

Angles are rotation invariant, but monocular estimates may jump during a pan.
Watch cumulative change as well as one-frame jumps. Slow changes remain usable;
fast changes invalidate only the current partial movement and need settling.
"""
from collections import deque
import math

import numpy as np

from .coach_config import RULES


class ViewTracker:
    def __init__(self):
        self.samples = deque()
        self.unstable_until = -1.
        self.drifting = False

    def reset(self):
        self.samples.clear()
        self.unstable_until = -1.
        self.drifting = False

    def update(self, axis, t):
        if axis is None:
            self.samples.clear()
            self.drifting = False
            return t < self.unstable_until
        norm = np.linalg.norm(axis)
        if not math.isfinite(norm) or norm < 1e-7:
            self.samples.clear()
            self.drifting = False
            return t < self.unstable_until
        axis = np.asarray(axis) / norm
        while self.samples and t-self.samples[0][0] > RULES.view_window_seconds:
            self.samples.popleft()
        # The full window catches a fast pan split over several modest steps.
        change = max((float(np.degrees(np.arccos(np.clip(np.dot(old, axis), -1, 1))))
                      for _, old in self.samples), default=0.)
        # Camera tilt cannot be separated reliably from torso tilt in one view.
        # Moderate drift permits joint angles but invalidates that baseline.
        self.drifting = change > RULES.view_drift_degrees
        if change > RULES.view_change_degrees:
            self.unstable_until = t+RULES.view_settle_seconds
            self.samples.clear()
        self.samples.append((t, axis.copy()))
        return t < self.unstable_until
