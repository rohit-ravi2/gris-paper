"""The effect predicates. Thresholds are parameters of the goal (declared by the skill version), never fitted to results."""
import numpy as np
from .base import Goal, contacts_between, forbidden_contacts


def _r(x, n=4): return None if x is None else round(float(x), n)


class AllOf(Goal):
    effect = "composite"

    def __init__(self, *goals): super().__init__(); self.goals = goals

    def bind(self, ctx): self.ctx = ctx; [g.bind(ctx) for g in self.goals]; return self

    def monitor(self, m, d): [g.monitor(m, d) for g in self.goals]

    def evaluate(self, m, d, trace):
        ok = True; met = {}; why = []
        for g in self.goals:
            o, mt, w = g.evaluate(m, d, trace); ok &= o; met.update(mt); why += w
        return ok, met, why

    def describe(self): return dict(effect="all_of", goals=[g.describe() for g in self.goals])


class NoForbiddenContact(Goal):
    """Shared check: no robot geom other than the support / allowed geoms touches the static world."""
    effect = "clean_contact"

    def reset(self): self.bad = set(); self.first_t = None

    def monitor(self, m, d):
        b = forbidden_contacts(m, d, self.ctx, self.params.get("allow", ()))
        if b and self.first_t is None: self.first_t = float(d.time)
        self.bad |= b

    def evaluate(self, m, d, trace):
        ok = not self.bad
        return ok, dict(forbidden_contact_geoms=len(self.bad), forbidden_contact_t=_r(self.first_t)), ([] if ok else [f"robot geoms {sorted(self.bad)[:6]} touched the world at t={self.first_t:.3f}"])


class EffectorAt(Goal):
    """relocate (effector): the effector point ends within tol of the target and is at rest."""
    effect = "relocate:effector"

    def evaluate(self, m, d, trace):
        p = self.ctx.effector_point(d); t = np.asarray(self.params["target"], float); e = float(np.linalg.norm(p - t))
        v = float(np.linalg.norm(trace.qvel[-1])) if len(trace.qvel) else 0.0
        tol = self.params.get("tol", 0.01); vt = self.params.get("v_tol", 0.05)
        ok = e <= tol and v <= vt
        return ok, dict(effector_err_m=_r(e), final_joint_speed=_r(v)), ([] if ok else [f"effector error {e:.4f} m (tol {tol})" if e > tol else f"not settled (|qvel| {v:.3f})"])


class ObjectAt(Goal):
    """relocate (object, 'on'): the object ends within tol (xy) of the target, at the target height, at rest, released."""
    effect = "relocate:object"

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; p = self.ctx.obj_pos(d, n); t = np.asarray(self.params["target"], float)
        exy = float(np.linalg.norm(p[:2] - t[:2])); ez = abs(float(p[2] - t[2])); v = float(np.linalg.norm(self.ctx.obj_vel(d, n)))
        f, _ = contacts_between(m, d, self.ctx.effector_geoms or self.ctx.robot_geoms, self.ctx.object_geoms[n])
        tol = self.params.get("tol", 0.03); why = []
        if exy > tol: why.append(f"object {exy:.3f} m from target (tol {tol})")
        if ez > self.params.get("z_tol", 0.015): why.append(f"object height off by {ez:.3f} m (not resting on the target surface)")
        if v > self.params.get("v_tol", 0.05): why.append(f"object still moving ({v:.3f} m/s)")
        if self.params.get("released", True) and f > 0.05: why.append(f"robot still touching the object ({f:.2f} N)")
        return not why, dict(object_err_xy_m=_r(exy), object_err_z_m=_r(ez), object_speed=_r(v), release_force_n=_r(f, 3)), why


class ObjectHeld(Goal):
    """contact/grasp: for the last hold_s the object is above its start by >= lift, touched only by the effector."""
    effect = "contact:grasp"

    def reset(self): self.z0 = None; self.ok_since = None; self.max_held = 0.0

    def monitor(self, m, d):
        n = self.params["obj"]; z = float(self.ctx.obj_pos(d, n)[2])
        if self.z0 is None: self.z0 = z
        f, k = contacts_between(m, d, self.ctx.effector_geoms, self.ctx.object_geoms[n])
        fw, _ = contacts_between(m, d, self.ctx.world_geoms, self.ctx.object_geoms[n])
        held = z - self.z0 >= self.params.get("lift", 0.05) and k >= 2 and fw == 0.0
        if held:
            if self.ok_since is None: self.ok_since = float(d.time)
            self.max_held = max(self.max_held, float(d.time) - self.ok_since)
        else: self.ok_since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.ok_since) if self.ok_since is not None else 0.0
        ok = cur >= h
        return ok, dict(held_at_end_s=_r(cur, 3), longest_hold_s=_r(self.max_held, 3)), ([] if ok else [f"held {cur:.2f} s at the end (need {h} s)"])


class ObjectSpeed(Goal):
    """impulse: after contact the object reaches >= v_min m/s within the direction cone."""
    effect = "impulse"

    def reset(self): self.best = 0.0; self.best_dir = None

    def monitor(self, m, d):
        v = self.ctx.obj_vel(d, self.params["obj"]); s = float(np.linalg.norm(v[:2]))
        dirn = np.asarray(self.params.get("direction", (1, 0, 0)), float)[:2]; dirn = dirn / np.linalg.norm(dirn)
        if s > 1e-6:
            c = float(v[:2] @ dirn) / s
            if c >= np.cos(np.radians(self.params.get("cone_deg", 30))) and s > self.best: self.best = s; self.best_dir = c

    def evaluate(self, m, d, trace):
        vmin = self.params.get("v_min", 0.5); ok = self.best >= vmin
        return ok, dict(peak_object_speed=_r(self.best)), ([] if ok else [f"peak speed in the cone {self.best:.3f} m/s (need {vmin})"])


class SustainedForce(Goal):
    """sustained force: effector-to-target normal force >= f_min continuously for hold_s, and <= f_max (no crushing)."""
    effect = "sustained_force"

    def reset(self): self.since = None; self.best = 0.0; self.peak = 0.0

    def monitor(self, m, d):
        tgt = self.ctx.object_geoms.get(self.params["target"]) or {g for g in self.ctx.world_geoms if self.ctx.m.geom(g).name == self.params["target"]}
        f, _ = contacts_between(m, d, self.ctx.effector_geoms or self.ctx.robot_geoms, tgt); self.peak = max(self.peak, f)
        if self.params.get("f_min", 5.0) <= f <= self.params.get("f_max", 1e9):
            if self.since is None: self.since = float(d.time)
            self.best = max(self.best, float(d.time) - self.since)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); ok = self.best >= h
        return ok, dict(longest_force_window_s=_r(self.best, 3), peak_force_n=_r(self.peak, 2)), ([] if ok else [f"force in [{self.params.get('f_min', 5.0)}, {self.params.get('f_max', 1e9):g}] N held {self.best:.2f} s (need {h})"])


class Upright(Goal):
    """support maintained / absorb momentum: attitude up > up_min throughout, no forbidden contact, base settles (speed <
    v_end) within max_drift of its start."""
    effect = "support:maintain"

    def reset(self): self.min_up = 1.0; self.p0 = None; self.bad = set(); self.t_bad = None

    def monitor(self, m, d):
        self.min_up = min(self.min_up, self.ctx.up(d))
        if self.p0 is None: self.p0 = np.array(d.xpos[self.ctx.root])
        b = forbidden_contacts(m, d, self.ctx)
        if b and self.t_bad is None: self.t_bad = float(d.time)
        self.bad |= b

    def evaluate(self, m, d, trace):
        why = []; up_min = self.params.get("up_min", 0.85)
        drift = float(np.linalg.norm(d.xpos[self.ctx.root][:2] - self.p0[:2])); v = float(np.linalg.norm(self.ctx.base_vel(d)))
        if self.min_up < up_min: why.append(f"attitude dropped to up={self.min_up:.3f} (< {up_min})")
        if self.bad: why.append(f"non-support contact with the world at t={self.t_bad:.3f}")
        if drift > self.params.get("max_drift", 0.25): why.append(f"base drifted {drift:.3f} m")
        if v > self.params.get("v_end", 0.1): why.append(f"base still moving ({v:.3f} m/s)")
        return not why, dict(min_up=_r(self.min_up), drift_m=_r(drift), base_speed_end=_r(v), forbidden_contact=bool(self.bad)), why


class BaseAt(Goal):
    """locomotion / relocate base: the base ends within tol of the target (xy, and z if given), upright and at rest."""
    effect = "relocate:base"

    def reset(self): self.min_up = 1.0; self.bad = set()

    def monitor(self, m, d):
        self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)

    def evaluate(self, m, d, trace):
        p = np.array(d.subtree_com[self.ctx.root]); t = np.asarray(self.params["target"], float); why = []
        e = float(np.linalg.norm(p[:len(t)] - t)) if len(t) == 3 else float(np.linalg.norm(p[:2] - t[:2]))
        v = float(np.linalg.norm(self.ctx.base_vel(d)))
        if e > self.params.get("tol", 0.05): why.append(f"base {e:.3f} m from target")
        if v > self.params.get("v_end", 0.1): why.append(f"base still moving ({v:.3f} m/s)")
        if self.min_up < self.params.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world")
        return not why, dict(base_err_m=_r(e), base_speed_end=_r(v), min_up=_r(self.min_up)), why


class Hover(Goal):
    """aerial hold: for the final hold_s the base stays within tol of the target, upright above up_min."""
    effect = "support:hover"

    def reset(self): self.since = None; self.best = 0.0; self.max_err = 0.0

    def monitor(self, m, d):
        e = float(np.linalg.norm(d.subtree_com[self.ctx.root] - np.asarray(self.params["target"], float)))
        if d.time >= self.params.get("t_start", 0.0): self.max_err = max(self.max_err, e)
        if e <= self.params.get("tol", 0.05) and self.ctx.up(d) >= self.params.get("up_min", 0.9):
            if self.since is None: self.since = float(d.time)
            self.best = max(self.best, float(d.time) - self.since)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 2.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0; ok = cur >= h
        return ok, dict(hold_at_end_s=_r(cur, 3), max_err_after_start_m=_r(self.max_err)), ([] if ok else [f"in tolerance {cur:.2f} s at the end (need {h})"])


class JointRotated(Goal):
    """constrained rotation: a hinged object's joint ends rotated by >= angle (rad) in the given sense."""
    effect = "constrained_rotation"

    def evaluate(self, m, d, trace):
        import mujoco as mj
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, self.params["joint"]); q = float(d.qpos[m.jnt_qposadr[j]]) * self.params.get("sense", 1)
        a = self.params.get("angle", 0.5); ok = q >= a
        return ok, dict(rotation_rad=_r(q)), ([] if ok else [f"rotated {q:.3f} rad (need {a})"])


class Stacked(Goal):
    """join: object `top` rests on object `bottom` (xy within tol, z = bottom + half heights), released and at rest."""
    effect = "join"

    def evaluate(self, m, d, trace):
        a = self.ctx.obj_pos(d, self.params["top"]); b = self.ctx.obj_pos(d, self.params["bottom"])
        exy = float(np.linalg.norm(a[:2] - b[:2])); dz = float(a[2] - b[2]); want = self.params["dz"]
        v = float(np.linalg.norm(self.ctx.obj_vel(d, self.params["top"])))
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[self.params["top"]]); why = []
        if exy > self.params.get("tol", 0.02): why.append(f"top {exy:.3f} m off the bottom's centre")
        if abs(dz - want) > 0.01: why.append(f"top not resting on bottom (dz {dz:.3f}, want {want:.3f})")
        if v > 0.05: why.append("top still moving")
        if f > 0.05: why.append("robot still touching the top object")
        return not why, dict(stack_err_xy_m=_r(exy), stack_dz_m=_r(dz)), why


class Separated(Goal):
    """separate: two objects that started in contact end >= gap apart."""
    effect = "separate"

    def evaluate(self, m, d, trace):
        a = self.ctx.obj_pos(d, self.params["a"]); b = self.ctx.obj_pos(d, self.params["b"]); g = float(np.linalg.norm(a[:2] - b[:2]))
        ok = g >= self.params.get("gap", 0.1)
        return ok, dict(separation_m=_r(g)), ([] if ok else [f"objects {g:.3f} m apart (need {self.params.get('gap', 0.1)})"])


class Landed(Goal):
    """absorb momentum (aerial): be airborne (base risen >= air_h above its start with no world contact), then touch down with
    vertical speed <= v_touch, end at rest and upright. Touchdown before ever being airborne does not count (a body that never
    leaves the ground has absorbed no momentum: vacuity fix, land v2)."""
    effect = "absorb_momentum"

    def reset(self): self.touch_v = None; self.min_up = 1.0; self.airborne = False; self.z0 = None; self.zmax = 0.0

    def monitor(self, m, d):
        self.min_up = min(self.min_up, self.ctx.up(d)); z = float(d.xpos[self.ctx.root][2])
        if self.z0 is None: self.z0 = z
        self.zmax = max(self.zmax, z - self.z0)
        if self.touch_v is None:
            f, n = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.world_geoms)
            if not n and z - self.z0 >= self.params.get("air_h", 0.3): self.airborne = True
            if n and self.airborne: self.touch_v = abs(float(self.ctx.base_vel(d)[2]))

    def evaluate(self, m, d, trace):
        why = []; v = float(np.linalg.norm(self.ctx.base_vel(d)))
        if not self.airborne: why.append(f"never airborne (rose {self.zmax:.3f} m, need {self.params.get('air_h', 0.3)} m clear of the ground)")
        elif self.touch_v is None: why.append("never touched down")
        elif self.touch_v > self.params.get("v_touch", 0.3): why.append(f"touchdown at {self.touch_v:.3f} m/s (max {self.params.get('v_touch', 0.3)})")
        if v > 0.05: why.append(f"not at rest ({v:.3f} m/s)")
        if self.min_up < self.params.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        return not why, dict(touchdown_speed=_r(self.touch_v), min_up=_r(self.min_up), max_rise=_r(self.zmax)), why


class ObjectPoseAt(Goal):
    """relocate+reorient (object, planar SE(2)): the object's frame ends within tol_xy of the target xy and within tol_yaw of the target yaw, at rest."""
    effect = "relocate:object:pose"

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; p = self.ctx.obj_pos(d, n); t = np.asarray(self.params["target"], float)
        R = d.xmat[self.ctx.objects[n]].reshape(3, 3); yaw = float(np.arctan2(R[1, 0], R[0, 0])); eyaw = abs(float((yaw - t[2] + np.pi) % (2 * np.pi) - np.pi))
        exy = float(np.linalg.norm(p[:2] - t[:2])); v = float(np.linalg.norm(self.ctx.obj_vel(d, n)))
        tx, ty = self.params.get("tol_xy", 0.02), self.params.get("tol_yaw", 0.2); why = []
        if exy > tx: why.append(f"object {exy:.3f} m from the target position (tol {tx})")
        if eyaw > ty: why.append(f"object yaw off by {eyaw:.2f} rad (tol {ty})")
        if v > self.params.get("v_tol", 0.05): why.append(f"object still moving ({v:.3f} m/s)")
        return not why, dict(object_err_xy_m=_r(exy), object_err_yaw_rad=_r(eyaw), object_speed=_r(v)), why
