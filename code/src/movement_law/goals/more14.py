"""Effect goals, fourteenth set (toward 150 behaviours, strict-keep candidates only). New path. MIT licence."""
import numpy as np
from .base import Goal, contacts_between
from .more6 import _r


class SpinRate(Goal):
    """impart:angular_rate: a free bar on a world axle is left SPINNING. Over the last window_s its mean angular rate is >= rate
    (rad/s, either sense) and the robot touches it for at most touch_frac of that window. The end state is a sustained rate, not an
    angle (turn_lever/open_door end on an angle) and not a one-off impulse."""
    effect = "impart:angular_rate"

    def reset(self): self.h = []

    def monitor(self, m, d):
        import mujoco as mj
        P = self.params; j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, P["joint"]); a = float(d.qpos[m.jnt_qposadr[j]])
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[P["obj"]]); self.h.append((float(d.time), a, f > 0))

    def evaluate(self, m, d, trace):
        P = self.params; t1 = float(d.time); w = [(t, a, c) for t, a, c in self.h if t >= t1 - P["window_s"]]
        if len(w) < 2 or t1 < P["window_s"]: return False, dict(rate=0.0, touch_frac=1.0, turns=0.0), ["episode shorter than the window"]
        rate = abs(w[-1][1] - w[0][1]) / max(w[-1][0] - w[0][0], 1e-9); tf = sum(c for *_, c in w) / len(w)
        turns = abs(self.h[-1][1] - self.h[0][1]) / (2 * np.pi); why = []
        if rate < P["rate"]: why.append(f"mean rate {rate:.2f} rad/s over the last {P['window_s']} s (need >= {P['rate']})")
        if tf > P["touch_frac"]: why.append(f"robot touches the bar {tf:.2f} of the last window (max {P['touch_frac']})")
        return not why, dict(rate=_r(rate, 3), touch_frac=_r(tf, 3), turns=_r(turns, 2)), why
