"""Effect goals, twelfth set (toward 150 behaviours, strict-keep candidates only). New path. MIT licence."""
import numpy as np
from .base import Goal, contacts_between
from .more6 import _r


class SwingPumped(Goal):
    """excite:oscillation: a world-hinged pendulum (initially hanging at rest) is left SWINGING. Over the last window_s the swing
    angle (from its initial hanging angle) reaches >= amp on BOTH sides, and the robot touches it for at most touch_frac of that
    window. The end state is the object's energy/amplitude, not a pose; holding it tilted (one side only) or waving it while held
    (touching all the time) both fail."""
    effect = "excite:oscillation"

    def reset(self): self.h = []; self.a0 = None; self.peak = 0.0

    def monitor(self, m, d):
        import mujoco as mj
        P = self.params; j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, P["joint"]); a = float(d.qpos[m.jnt_qposadr[j]])
        if self.a0 is None: self.a0 = a
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[P["obj"]])
        phi = a - self.a0; self.peak = max(self.peak, abs(phi)); self.h.append((float(d.time), phi, f > 0))

    def evaluate(self, m, d, trace):
        P = self.params; t1 = float(d.time); w = [(t, p, c) for t, p, c in self.h if t >= t1 - P["window_s"]]
        if not w or t1 < P["window_s"]: return False, dict(amp_pos=0.0, amp_neg=0.0, touch_frac=1.0), ["episode shorter than the window"]
        hi = max(p for _, p, _ in w); lo = -min(p for _, p, _ in w); tf = sum(c for *_, c in w) / len(w)
        why = []
        if min(hi, lo) < P["amp"]: why.append(f"swing amplitude in the last {P['window_s']} s is +{hi:.3f}/-{lo:.3f} rad (need >= {P['amp']} both sides; peak ever {self.peak:.3f})")
        if tf > P["touch_frac"]: why.append(f"robot touches the pendulum {tf:.2f} of the last window (max {P['touch_frac']})")
        return not why, dict(amp_pos=_r(hi, 3), amp_neg=_r(lo, 3), touch_frac=_r(tf, 3), peak=_r(self.peak, 3)), why
