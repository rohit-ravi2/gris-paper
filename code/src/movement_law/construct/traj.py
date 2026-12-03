"""Minimum-jerk joint-space segments and a timed Plan (waypoints + gripper commands)."""
import numpy as np


def minjerk(s):
    s = min(max(s, 0.0), 1.0); return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def minjerk_d(s, T):
    s = min(max(s, 0.0), 1.0); return (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T


class Plan:
    """Waypoints [(duration_s, q_target, grip)] executed in order from q_start; grip in {None, 'open', 'close'}."""
    def __init__(self, q_start, grip0="open"):
        self.q0 = np.asarray(q_start, float); self.segs = []; self.grip0 = grip0

    def add(self, dur, q, grip=None, label=""):
        self.segs.append((float(dur), np.asarray(q, float), grip, label)); return self

    @property
    def duration(self): return sum(s[0] for s in self.segs)

    def at(self, t):
        """(q_des, qd_des, grip, label) at time t."""
        q_prev = self.q0; grip = self.grip0; t0 = 0.0
        for dur, q, g, lab in self.segs:
            if g is not None and t >= t0: grip = g
            if t < t0 + dur:
                s = (t - t0) / dur if dur > 0 else 1.0
                return q_prev + (q - q_prev) * minjerk(s), (q - q_prev) * minjerk_d(s, dur), grip, lab
            q_prev = q; t0 += dur
        return q_prev, np.zeros_like(q_prev), grip, "hold"
