"""Effect predicates, fourth set (step 5, legged whole-body postures). New file so parallel branches do not conflict on more3."""
import numpy as np
from .base import Goal, contacts_between


def _r(x, n=4): return None if x is None else round(float(x), n)


class Sitting(Goal):
    """support:posture:sit: for the last hold_s the seat (robot geoms that are not support feet: trunk, haunches) rests on the
    ground carrying >= load_frac of the robot's weight, >= min_feet support geoms still touch the ground, the base is pitched
    rear-down by >= rear_down_min (rad, relative to pitch0, the settled stance) with |roll| <= roll_max, and the base is at rest.
    A collapse is level (fails the pitch) and a stance carries nothing on the seat."""
    effect = "support:posture:sit"

    def reset(self): self.since = None; self.bad = set(); self.last = None; self._T = None

    def monitor(self, m, d):
        c = self.ctx
        if self._T is None:
            self._T = {g for g in c.robot_geoms if g not in c.support_geoms}
            self._W = float(sum(m.body_mass[b] for b in range(1, m.nbody) if _in_robot(m, c, b))) * float(-m.opt.gravity[2])
        ft, _ = contacts_between(m, d, self._T, c.world_geoms)
        nf = len({g for i in range(d.ncon) for g in (int(d.contact[i].geom1), int(d.contact[i].geom2))
                  if g in c.support_geoms and g not in self._T and ({int(d.contact[i].geom1), int(d.contact[i].geom2)} - {g}) <= c.world_geoms})
        R = d.xmat[c.attitude].reshape(3, 3); pitch = float(np.arcsin(np.clip(-R[2, 0], -1, 1))); roll = abs(float(np.arctan2(R[2, 1], R[2, 2])))
        rear = self.params.get("pitch0", 0.0) - pitch; v = float(np.linalg.norm(d.qvel[c.base_dof:c.base_dof + 3])) if c.base_dof is not None else 0.0
        load = ft / max(self._W, 1e-9); self.last = (load, nf, rear, v)
        ok = load >= self.params.get("load_frac", 0.2) and nf >= self.params.get("min_feet", 2) and rear >= self.params.get("rear_down_min", 0.15) \
            and roll <= self.params.get("roll_max", 0.15) and v <= self.params.get("v_tol", 0.05)
        if ok:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0; why = []
        load, nf, rear, v = self.last or (0, 0, 0, 0)
        if cur < h: why.append(f"sat {cur:.2f} s at the end (need {h}; seat load {load:.2f} W, feet {nf}, rear-down {rear:.2f} rad, speed {v:.3f})")
        return not why, dict(sat_s=_r(cur, 3), seat_load_frac=_r(load, 3), feet_down=nf, rear_down_rad=_r(rear, 3), base_speed=_r(v)), why


def _in_robot(m, ctx, b):
    r = ctx.root
    while b > 0:
        if b == r: return True
        b = int(m.body_parentid[b])
    return False


class StoodUp(Goal):
    """support:posture:stand_up: starting from a sit (or lying), for the last hold_s the base COM height is >= z_stand - tol,
    pitch / roll within att_tol of the standing attitude, only support geoms touch the world, and the base is at rest. Only the
    final window is judged (the start is seated by construction)."""
    effect = "support:posture:stand_up"

    def reset(self): self.since = None; self.last = None

    def monitor(self, m, d):
        c = self.ctx; z = float(d.subtree_com[c.root][2]); R = d.xmat[c.attitude].reshape(3, 3)
        pitch = float(np.arcsin(np.clip(-R[2, 0], -1, 1))); roll = float(np.arctan2(R[2, 1], R[2, 2]))
        ea = max(abs(pitch - self.params.get("pitch", 0.0)), abs(roll - self.params.get("roll", 0.0)))
        other = 0
        for i in range(d.ncon):
            g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
            for r_, o in ((g1, g2), (g2, g1)):
                if r_ in c.robot_geoms and o in c.world_geoms and r_ not in c.support_geoms: other += 1
        v = float(np.linalg.norm(d.qvel[c.base_dof:c.base_dof + 3])) if c.base_dof is not None else 0.0
        self.last = (z, ea, other, v)
        ok = z >= self.params["z_stand"] - self.params.get("tol", 0.015) and ea <= self.params.get("att_tol", 0.05) and other == 0 and v <= self.params.get("v_tol", 0.05)
        if ok:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0
        z, ea, other, v = self.last or (0, 0, 0, 0)
        why = [] if cur >= h else [f"stood {cur:.2f} s at the end (need {h}; COM z {z:.3f} vs {self.params['z_stand']:.3f}, attitude err {ea:.3f}, non-foot contacts {other}, speed {v:.3f})"]
        return not why, dict(stood_s=_r(cur, 3), com_z=_r(z), att_err=_r(ea), non_foot_contacts=other, base_speed=_r(v)), why
