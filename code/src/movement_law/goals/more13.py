"""Effect goals, thirteenth set (toward 150 behaviours, strict-keep candidates only). New path. MIT licence."""
import numpy as np
from .base import Goal, contacts_between
from .more6 import _r


class SwingDamped(Goal):
    """absorb_momentum:oscillation: a world-hinged pendulum that STARTS swinging (peak >= amp0_min in the first start_s) is left AT
    REST and RELEASED. Over the last hold_s its swing angle stays within +-eps and the robot does not touch it at all. So it is not
    held still: its energy is gone. A passive, lightly damped swing keeps swinging and fails."""
    effect = "absorb_momentum:oscillation"

    def reset(self): self.h = []; self.a0 = None; self.peak0 = 0.0

    def monitor(self, m, d):
        import mujoco as mj
        P = self.params; j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, P["joint"]); a = float(d.qpos[m.jnt_qposadr[j]])
        if self.a0 is None: self.a0 = P.get("rest", 0.0)
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[P["obj"]])
        phi = a - self.a0; t = float(d.time)
        if t <= P["start_s"]: self.peak0 = max(self.peak0, abs(phi))
        self.h.append((t, phi, f > 0))

    def evaluate(self, m, d, trace):
        P = self.params; t1 = float(d.time); w = [(t, p, c) for t, p, c in self.h if t >= t1 - P["hold_s"]]
        if not w: return False, dict(final_amp=1.0, touch_s=0.0, start_peak=0.0), ["no samples"]
        amp = max(abs(p) for _, p, _ in w); touch = sum(c for *_, c in w) / len(w) * P["hold_s"]
        why = []
        if self.peak0 < P["amp0_min"]: why.append(f"the pendulum did not start swinging (peak {self.peak0:.3f} rad in the first {P['start_s']} s, need >= {P['amp0_min']})")
        if amp > P["eps"]: why.append(f"still swinging: |angle| up to {amp:.3f} rad in the last {P['hold_s']} s (max {P['eps']})")
        if touch > 0: why.append(f"the robot touches the pendulum {touch:.2f} s of the last {P['hold_s']} s (it must be released)")
        return not why, dict(final_amp=_r(amp, 4), touch_s=_r(touch, 3), start_peak=_r(self.peak0, 3)), why

