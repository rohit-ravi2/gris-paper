"""Effect goals, eleventh set (toward 150 behaviours, strong distinctness only). New path. MIT licence."""
import numpy as np
from .base import Goal, contacts_between
from .more6 import _r


class PinnedAloft(Goal):
    """relocate:object:pinned_lift: for the last hold_s the object is >= lift above its start, touching the robot and the named wall
    and NO other world geometry (table, floor): it is held up only by being pressed against the wall (friction), never grasped and
    never resting on anything. Nothing about the object is grasped: the effector's jaws stay closed (checked by the skill)."""
    effect = "relocate:object:pinned_lift"

    def reset(self): self.z0 = None; self.since = None; self.best = 0.0; self.rise = 0.0

    def monitor(self, m, d):
        import mujoco as mj
        P = self.params; n = P["obj"]; G = self.ctx.object_geoms[n]; z = float(self.ctx.obj_pos(d, n)[2])
        if self.z0 is None: self.z0 = z
        w = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, P["wall"])
        fr, _ = contacts_between(m, d, self.ctx.robot_geoms, G); fwall, _ = contacts_between(m, d, {w}, G)
        fother, _ = contacts_between(m, d, set(self.ctx.world_geoms) - {w}, G)
        floor = 0.0
        for c in d.contact[:d.ncon]:                                   # the floor plane may not be in world_geoms: check it directly
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in G and m.geom_bodyid[g2] == 0 and g2 != w) or (g2 in G and m.geom_bodyid[g1] == 0 and g1 != w): floor = 1.0
        self.rise = max(self.rise, z - self.z0)
        ok = z - self.z0 >= P["lift"] and fr > 0 and fwall > 0 and fother == 0 and floor == 0
        t = float(d.time)
        if ok:
            if self.since is None: self.since = t
            self.best = max(self.best, t - self.since)
        else: self.since = None

    def evaluate(self, m, d, trace):
        P = self.params; cur = (float(d.time) - self.since) if self.since is not None else 0.0
        why = [] if cur >= P["hold_s"] else [f"pinned aloft {cur:.2f} s at the end (need {P['hold_s']} s; max rise {self.rise:.3f} m, lift {P['lift']})"]
        return not why, dict(pinned_s=_r(cur, 3), longest_s=_r(self.best, 3), rise_max_m=_r(self.rise)), why
