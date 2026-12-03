"""Effect goals, ninth set (widened forms, toward 150 behaviours). New path. MIT licence."""
import numpy as np
from .base import Goal, contacts_between
from .more6 import _r


def _obj_R(ctx, d, name):
    import mujoco as mj
    b = mj.mj_name2id(ctx.m, mj.mjtObj.mjOBJ_BODY, name); return d.xmat[b].reshape(3, 3)


class ObjectYawedHeld(Goal):
    """reorient:object:bimanual: the object ends turned about the vertical by `angle` (within tol) about its own start position
    (centre moved <= pos_tol), upright, at rest and released; while it turned it was off the ground (>= lift above its start)
    for >= lifted_s, so it was carried round rather than dragged or pushed round on the support."""
    effect = "reorient:object:bimanual"

    def reset(self): self.y0 = None; self.p0 = None; self.prev = None; self.turn = 0.0; self.lifted = 0.0; self.t = None; self.min_up = 1.0

    def monitor(self, m, d):
        P = self.params; R = _obj_R(self.ctx, d, P["obj"]); y = float(np.arctan2(R[1, 0], R[0, 0])); p = np.asarray(self.ctx.obj_pos(d, P["obj"]), float)
        if self.y0 is None: self.y0 = y; self.p0 = p; self.prev = y
        self.turn += float(np.angle(np.exp(1j * (y - self.prev)))); self.prev = y; self.min_up = min(self.min_up, float(R[2, 2]))
        t = float(d.time)
        if self.t is not None and p[2] - self.p0[2] >= P.get("lift", 0.02): self.lifted += t - self.t
        self.t = t

    def evaluate(self, m, d, trace):
        P = self.params; p = np.asarray(self.ctx.obj_pos(d, P["obj"]), float); why = []
        e = abs(self.turn - P["angle"]); dp = float(np.linalg.norm(p[:2] - self.p0[:2]))
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[P["obj"]]); v = float(np.linalg.norm(self.ctx.obj_vel(d, P["obj"])))
        if e > P["tol"]: why.append(f"turned {self.turn:.3f} rad (need {P['angle']:.3f} +- {P['tol']})")
        if dp > P["pos_tol"]: why.append(f"centre moved {dp:.3f} m (tol {P['pos_tol']})")
        if self.lifted < P["lifted_s"]: why.append(f"off the ground {self.lifted:.2f} s (need {P['lifted_s']})")
        if self.min_up < 0.95: why.append("tipped")
        if f > 0.05: why.append("robot still touching the object")
        if v > 0.02: why.append("object still moving")
        return not why, dict(turn_rad=_r(self.turn), centre_moved_m=_r(dp), lifted_s=_r(self.lifted, 3)), why
