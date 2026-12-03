"""Second batch of effect predicates: reorient (object, base), constrained translation, sliding force, paths, posture."""
import numpy as np
from .base import Goal, contacts_between, forbidden_contacts


def _r(x, n=4): return None if x is None else round(float(x), n)


def _yaw(d, b):
    R = d.xmat[b].reshape(3, 3); return float(np.arctan2(R[1, 0], R[0, 0]))


def _wrap(a): return float((a + np.pi) % (2 * np.pi) - np.pi)


class Toppled(Goal):
    """reorient (object, by toppling): the object's own z axis ends tilted >= angle from vertical, the object at rest, released."""
    effect = "reorient:object"

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; b = self.ctx.objects[n]; zc = float(d.xmat[b].reshape(3, 3)[2, 2])
        tilt = float(np.degrees(np.arccos(np.clip(abs(zc), -1, 1)))); v = float(np.linalg.norm(self.ctx.obj_vel(d, n)))
        f, _ = contacts_between(m, d, self.ctx.effector_geoms or self.ctx.robot_geoms, self.ctx.object_geoms[n]); why = []
        if tilt < self.params.get("angle_deg", 60): why.append(f"object tilted {tilt:.1f} deg (need {self.params.get('angle_deg', 60)})")
        if v > self.params.get("v_tol", 0.05): why.append(f"object still moving ({v:.3f} m/s)")
        if f > 0.05: why.append(f"robot still touching the object ({f:.2f} N)")
        return not why, dict(tilt_deg=_r(tilt, 2), object_speed=_r(v), release_force_n=_r(f, 3)), why


class JointTranslated(Goal):
    """constrained translation: a slider joint ends displaced >= distance in the given sense, at rest, released."""
    effect = "constrained_translation"

    def evaluate(self, m, d, trace):
        import mujoco as mj
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, self.params["joint"]); q = float(d.qpos[m.jnt_qposadr[j]]) * self.params.get("sense", 1)
        v = abs(float(d.qvel[m.jnt_dofadr[j]])); why = []
        if q < self.params["distance"]: why.append(f"slid {q:.3f} m (need {self.params['distance']})")
        if v > self.params.get("v_tol", 0.05): why.append(f"slider still moving ({v:.3f} m/s)")
        return not why, dict(displacement_m=_r(q), slider_speed=_r(v)), why


class SlidingForce(Goal):
    """sustained force while sliding (wiping): normal force on the target stays in [f_min, f_max] while the effector point moves
    >= min_travel (straight-line, horizontal) along the surface, in one continuous window."""
    effect = "sustained_force:sliding"

    def reset(self): self.win = 0.0; self.best = 0.0; self.last = None; self.start = None; self.peak = 0.0

    def _tgt(self):
        return self.ctx.object_geoms.get(self.params["target"]) or {g for g in self.ctx.world_geoms if self.ctx.m.geom(g).name == self.params["target"]}

    def monitor(self, m, d):
        T = self._tgt(); A = self.ctx.effector_geoms or self.ctx.robot_geoms
        f, n = contacts_between(m, d, A, T); self.peak = max(self.peak, f)
        if self.params.get("f_min", 1.0) <= f <= self.params.get("f_max", 1e9):
            # travel of the effector point (not of the contact centroid, which jitters between contact points)
            c = self.ctx.effector_point(d) if self.ctx.effector is not None else None
            if c is None:
                ps = [np.array(d.contact[i].pos) for i in range(d.ncon) if (int(d.contact[i].geom1) in T) != (int(d.contact[i].geom2) in T)]
                c = np.mean(ps, axis=0) if ps else None
            if c is not None:
                if self.last is None: self.start = np.array(c)
                self.last = np.array(c); self.win = float(np.linalg.norm((self.last - self.start)[:2])); self.best = max(self.best, self.win); return
        self.win = 0.0; self.last = None

    def evaluate(self, m, d, trace):
        need = self.params.get("min_travel", 0.05); ok = self.best >= need
        return ok, dict(travel_under_force_m=_r(self.best), peak_force_n=_r(self.peak, 2)), ([] if ok else [f"slid {self.best:.3f} m under force in range (need {need})"])


class EffectorVisited(Goal):
    """relocate along a path (effector): passes within tol of each waypoint, in order."""
    effect = "relocate:effector_path"

    def reset(self): self.k = 0; self.closest = [np.inf] * len(self.params["waypoints"])

    def monitor(self, m, d):
        w = self.params["waypoints"]
        if self.k >= len(w): return
        e = float(np.linalg.norm(self.ctx.effector_point(d) - np.asarray(w[self.k], float))); self.closest[self.k] = min(self.closest[self.k], e)
        if e <= self.params.get("tol", 0.01): self.k += 1

    def evaluate(self, m, d, trace):
        n = len(self.params["waypoints"]); ok = self.k == n
        return ok, dict(visited=self.k, of=n, closest_m=[_r(x) for x in self.closest]), ([] if ok else [f"visited {self.k}/{n} waypoints in order"])


class BaseVisited(Goal):
    """relocate along a path (base): the base COM passes within tol of each waypoint in order (xy, or xyz if 3-D), upright, no
    forbidden contact, and ends at rest."""
    effect = "relocate:base_path"

    def reset(self): self.k = 0; self.min_up = 1.0; self.bad = set(); self.closest = [np.inf] * len(self.params["waypoints"])

    def monitor(self, m, d):
        self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)
        w = self.params["waypoints"]
        if self.k >= len(w): return
        t = np.asarray(w[self.k], float); p = np.array(d.subtree_com[self.ctx.root])[:len(t)]
        e = float(np.linalg.norm(p - t)); self.closest[self.k] = min(self.closest[self.k], e)
        if e <= self.params.get("tol", 0.08): self.k += 1

    def evaluate(self, m, d, trace):
        n = len(self.params["waypoints"]); v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if self.k < n: why.append(f"visited {self.k}/{n} waypoints in order")
        if v > self.params.get("v_end", 0.1): why.append(f"base still moving ({v:.3f} m/s)")
        if self.min_up < self.params.get("up_min", 0.8): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world")
        return not why, dict(visited=self.k, of=n, closest_m=[_r(x) for x in self.closest], base_speed_end=_r(v), min_up=_r(self.min_up)), why


class BaseYaw(Goal):
    """reorient (base): heading ends within tol of start + angle, position within drift of its start, upright, at rest."""
    effect = "reorient:base"

    def reset(self): self.y0 = None; self.p0 = None; self.min_up = 1.0; self.bad = set()

    def monitor(self, m, d):
        if self.y0 is None: self.y0 = _yaw(d, self.ctx.attitude); self.p0 = np.array(d.subtree_com[self.ctx.root])
        self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)

    def evaluate(self, m, d, trace):
        e = abs(_wrap(_yaw(d, self.ctx.attitude) - self.y0 - self.params["angle"]))
        p = np.array(d.subtree_com[self.ctx.root]); ref = np.asarray(self.params.get("center", self.p0), float)
        drift = float(np.linalg.norm((p - ref)[:2])); v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if e > self.params.get("tol", 0.05): why.append(f"heading off by {e:.3f} rad")
        if drift > self.params.get("max_drift", 0.1): why.append(f"base drifted {drift:.3f} m")
        if v > self.params.get("v_end", 0.1): why.append(f"base still moving ({v:.3f} m/s)")
        if self.min_up < self.params.get("up_min", 0.8): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world")
        return not why, dict(heading_err_rad=_r(e), drift_m=_r(drift), base_speed_end=_r(v), min_up=_r(self.min_up)), why


class BasePosture(Goal):
    """posture change on the support (legged): for the final hold_s the base COM height is within tol of z_target and the
    attitude's pitch/roll within att_tol of the targets; feet only on the ground; at rest."""
    effect = "support:posture"

    def reset(self): self.since = None; self.bad = set(); self.err = None

    def _errs(self, d):
        R = d.xmat[self.ctx.attitude].reshape(3, 3)
        pitch = float(np.arcsin(np.clip(-R[2, 0], -1, 1))); roll = float(np.arctan2(R[2, 1], R[2, 2]))
        ez = abs(float(d.subtree_com[self.ctx.root][2]) - self.params["z_target"]) if self.params.get("z_target") is not None else 0.0
        ea = max(abs(pitch - self.params.get("pitch", 0.0)), abs(roll - self.params.get("roll", 0.0)))
        if self.params.get("yaw") is not None: ea = max(ea, abs(_wrap(float(np.arctan2(R[1, 0], R[0, 0])) - self.params["yaw"])))
        return ez, ea

    def monitor(self, m, d):
        self.bad |= forbidden_contacts(m, d, self.ctx)
        ez, ea = self._errs(d); self.err = (ez, ea)
        if ez <= self.params.get("tol", 0.01) and ea <= self.params.get("att_tol", 0.03):
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); held = (float(d.time) - self.since) if self.since is not None else 0.0
        v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if held < h: why.append(f"posture held {held:.2f} s at the end (need {h}; height err {self.err[0]:.3f} m, attitude err {self.err[1]:.3f} rad)")
        if self.bad: why.append("non-support contact with the world")
        if v > self.params.get("v_end", 0.05): why.append(f"base still moving ({v:.3f} m/s)")
        return not why, dict(held_s=_r(held, 3), height_err_m=_r(self.err[0]), attitude_err_rad=_r(self.err[1]), base_speed_end=_r(v)), why


class ComShift(Goal):
    """support (legged): for the final hold_s the whole-body COM's floor projection is within tol of the target, the attitude within
    att_tol of its start, feet only on the ground, at rest."""
    effect = "support:shift_com"

    def reset(self): self.since = None; self.bad = set(); self.err = None; self.R0 = None

    def monitor(self, m, d):
        self.bad |= forbidden_contacts(m, d, self.ctx)
        if self.R0 is None: self.R0 = d.xmat[self.ctx.attitude].reshape(3, 3).copy()
        e = float(np.linalg.norm(d.subtree_com[self.ctx.root][:2] - np.asarray(self.params["target"], float)))
        R = d.xmat[self.ctx.attitude].reshape(3, 3); ea = float(np.arccos(np.clip((np.trace(self.R0.T @ R) - 1) / 2, -1, 1)))
        self.err = (e, ea)
        if e <= self.params.get("tol", 0.01) and ea <= self.params.get("att_tol", 0.05):
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); held = (float(d.time) - self.since) if self.since is not None else 0.0
        v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if held < h: why.append(f"COM held {held:.2f} s at the end (need {h}; COM err {self.err[0]:.3f} m, attitude err {self.err[1]:.3f} rad)")
        if self.bad: why.append("non-support contact with the world")
        if v > self.params.get("v_end", 0.05): why.append(f"base still moving ({v:.3f} m/s)")
        return not why, dict(held_s=_r(held, 3), com_err_m=_r(self.err[0]), attitude_err_rad=_r(self.err[1]), base_speed_end=_r(v)), why


class ClimbTo(Goal):
    """relocate (vertical, aerial): reach the target and hold it within tol for hold_s, never exceeding v_max vertically after t_start."""
    effect = "relocate:base:vertical"

    def reset(self): self.since = None; self.vz_max = 0.0; self.err = None; self.min_up = 1.0

    def monitor(self, m, d):
        e = float(np.linalg.norm(d.subtree_com[self.ctx.root] - np.asarray(self.params["target"], float))); self.err = e
        if d.time >= self.params.get("t_start", 0.0): self.vz_max = max(self.vz_max, abs(float(self.ctx.base_vel(d)[2])))
        self.min_up = min(self.min_up, self.ctx.up(d))
        if e <= self.params.get("tol", 0.05):
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.5); held = (float(d.time) - self.since) if self.since is not None else 0.0; why = []
        if held < h: why.append(f"held the top {held:.2f} s (need {h}; error {self.err:.3f} m)")
        if self.vz_max > self.params["v_max"]: why.append(f"vertical speed {self.vz_max:.3f} m/s exceeded the limit {self.params['v_max']}")
        if self.min_up < self.params.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        return not why, dict(held_s=_r(held, 3), err_m=_r(self.err), vz_max=_r(self.vz_max), min_up=_r(self.min_up)), why
