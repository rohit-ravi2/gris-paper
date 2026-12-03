"""Fourth batch of effect predicates: an object left overhanging a table edge (relocate:object:edge), several objects swept
into a zone (relocate:objects:sweep), an object pivoted to lean on a wall (reorient:object:pivot) and an object carried balanced
on the effector (support:object). Thresholds are goal parameters declared by each skill version, never fitted."""
import numpy as np
from .base import Goal, contacts_between


def _r(x, n=4): return None if x is None else round(float(x), n)


def _resting(goal, m, d, n, z, why):
    """common rest checks: at the expected height (on the surface, not fallen), at rest, released."""
    p = goal.ctx.obj_pos(d, n); v = float(np.linalg.norm(goal.ctx.obj_vel(d, n)))
    f, _ = contacts_between(m, d, goal.ctx.effector_geoms or goal.ctx.robot_geoms, goal.ctx.object_geoms[n])
    ez = abs(float(p[2] - z))
    if ez > goal.params.get("z_tol", 0.01): why.append(f"{n} height off by {ez:.3f} m (fell or lifted)")
    if v > goal.params.get("v_tol", 0.05): why.append(f"{n} still moving ({v:.3f} m/s)")
    if goal.params.get("released", True) and f > 0.05: why.append(f"robot still touching {n} ({f:.2f} N)")
    return p, ez, v, f


class Overhang(Goal):
    """relocate:object:edge: a flat object ends overhanging a table edge by a fraction in [f_min, f_max] of its length along the
    edge normal u, still resting on the table top (height z), at rest, released. edge = a point on the edge line."""
    effect = "relocate:object:edge"

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; why = []
        p, ez, v, f = _resting(self, m, d, n, self.params["z"], why)
        u = np.asarray(self.params["u"], float); e = np.asarray(self.params["edge"], float); L = float(self.params["length"])
        frac = float((np.dot(p[:2] - e, u) + L / 2) / L)
        if frac < self.params["f_min"]: why.append(f"overhang {frac:.2f} of length (need >= {self.params['f_min']})")
        if frac > self.params.get("f_max", 0.5): why.append(f"overhang {frac:.2f} of length (max {self.params.get('f_max', 0.5)})")
        return not why, dict(overhang_frac=_r(frac, 3), object_err_z_m=_r(ez), object_speed=_r(v), release_force_n=_r(f, 3)), why


class ObjectsInZone(Goal):
    """relocate:objects:sweep: every listed object ends within radius (xy) of the zone centre, resting at its height, at rest,
    released."""
    effect = "relocate:objects:sweep"

    def evaluate(self, m, d, trace):
        c = np.asarray(self.params["center"], float); rad = float(self.params["radius"]); why = []; worst = 0.0; zs = self.params["z"]
        for i, n in enumerate(self.params["objs"]):
            p, _, _, _ = _resting(self, m, d, n, zs[i] if isinstance(zs, (list, tuple)) else zs, why)
            e = float(np.linalg.norm(p[:2] - c[:2])); worst = max(worst, e)
            if e > rad: why.append(f"{n} {e:.3f} m from zone centre (radius {rad})")
        return not why, dict(worst_err_xy_m=_r(worst)), why


class Leaning(Goal):
    """reorient:object:pivot: the object ends tilted in [a_min, a_max] deg from vertical, leaning on the named wall (contact force
    > f_min), at rest, released (the robot no longer touches it): it was pivoted about an edge up against the wall."""
    effect = "reorient:object:pivot"

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; b = self.ctx.objects[n]; zc = float(d.xmat[b].reshape(3, 3)[2, 2])
        tilt = float(np.degrees(np.arccos(np.clip(abs(zc), -1, 1)))); v = float(np.linalg.norm(self.ctx.obj_vel(d, n)))
        W = {g for g in range(m.ngeom) if m.geom(g).name == self.params["wall"]}
        fw, _ = contacts_between(m, d, self.ctx.object_geoms[n], W)
        fr, _ = contacts_between(m, d, self.ctx.effector_geoms or self.ctx.robot_geoms, self.ctx.object_geoms[n]); why = []
        if not self.params["a_min"] <= tilt <= self.params["a_max"]: why.append(f"tilt {tilt:.1f} deg (need {self.params['a_min']}..{self.params['a_max']})")
        if fw < self.params.get("f_min", 0.02): why.append(f"not leaning on {self.params['wall']} ({fw:.3f} N)")
        if v > self.params.get("v_tol", 0.05): why.append(f"object still moving ({v:.3f} m/s)")
        if fr > 0.05: why.append(f"robot still touching the object ({fr:.2f} N)")
        return not why, dict(tilt_deg=_r(tilt, 2), wall_force_n=_r(fw, 3), object_speed=_r(v), release_force_n=_r(fr, 3)), why


class Carried(Goal):
    """support:object: an object resting on the robot (no grasp) is carried >= distance (xy) and is still supported by the robot
    at the end; it never touches anything but the robot during the episode."""
    effect = "support:object"

    def reset(self): self.start = None; self.touched = None

    def monitor(self, m, d):
        n = self.params["obj"]; O = self.ctx.object_geoms[n]
        if self.start is None: self.start = self.ctx.obj_pos(d, n)
        if self.touched is None:
            R = self.ctx.robot_geoms
            for i in range(d.ncon):
                c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in O) != (g2 in O) and (g2 if g1 in O else g1) not in R: self.touched = round(float(d.time), 3); break

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; p = self.ctx.obj_pos(d, n); why = []
        moved = float(np.linalg.norm((p - self.start)[:2])) if self.start is not None else 0.0
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[n])
        if self.touched is not None: why.append(f"object touched the world at t={self.touched}")
        if moved < self.params["distance"]: why.append(f"carried {moved:.3f} m (need {self.params['distance']})")
        if f < self.params.get("f_min", 0.05): why.append(f"object no longer supported by the robot ({f:.3f} N)")
        return not why, dict(carried_m=_r(moved), support_force_n=_r(f, 3), touched_world_t=self.touched), why


class LandedBeyond(Goal):
    """impulse:release: a released object ends at rest beyond r_min (xy) from `origin` (the arm's own reach: it cannot have been
    placed there), within +-half_angle of the throw direction u, not touching the robot."""
    effect = "impulse:release"

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; p = self.ctx.obj_pos(d, n); o = np.asarray(self.params["origin"], float); u = np.asarray(self.params["u"], float)
        v = float(np.linalg.norm(self.ctx.obj_vel(d, n))); rel = p[:2] - o; r = float(np.linalg.norm(rel))
        ang = float(np.degrees(np.arccos(np.clip(np.dot(rel, u) / max(r, 1e-9), -1, 1))))
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[n]); why = []
        if r < self.params["r_min"]: why.append(f"object {r:.3f} m from the base (need >= {self.params['r_min']:.3f}, beyond reach)")
        if ang > self.params.get("half_angle_deg", 30): why.append(f"object {ang:.1f} deg off the throw direction (max {self.params.get('half_angle_deg', 30)})")
        if v > self.params.get("v_tol", 0.05): why.append(f"object still moving ({v:.3f} m/s)")
        if f > 0.05: why.append(f"robot still touching the object ({f:.2f} N)")
        return not why, dict(range_m=_r(r), off_axis_deg=_r(ang, 2), object_speed=_r(v), release_force_n=_r(f, 3)), why


class Flipped(Goal):
    """reorient:object:flip: the object's own z axis ends pointing down (angle from world up >= angle_deg, e.g. 150), the object at
    rest, released: it was turned over, not merely tipped onto a side (Toppled saturates at 90 deg)."""
    effect = "reorient:object:flip"

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; b = self.ctx.objects[n]; zc = float(d.xmat[b].reshape(3, 3)[2, 2])
        ang = float(np.degrees(np.arccos(np.clip(zc, -1, 1)))); v = float(np.linalg.norm(self.ctx.obj_vel(d, n)))
        f, _ = contacts_between(m, d, self.ctx.effector_geoms or self.ctx.robot_geoms, self.ctx.object_geoms[n]); why = []
        if ang < self.params.get("angle_deg", 150): why.append(f"object turned {ang:.1f} deg (need {self.params.get('angle_deg', 150)})")
        if v > self.params.get("v_tol", 0.05): why.append(f"object still moving ({v:.3f} m/s)")
        if f > 0.05: why.append(f"robot still touching the object ({f:.2f} N)")
        return not why, dict(turned_deg=_r(ang, 2), object_speed=_r(v), release_force_n=_r(f, 3)), why


class BimanualHeld(Goal):
    """contact:grasp:bimanual: for the last hold_s the object is above its start by >= lift, touched by EVERY listed effector
    (subtree of each effector body) and by nothing in the world."""
    effect = "contact:grasp:bimanual"

    def reset(self): self.z0 = None; self.ok_since = None; self.max_held = 0.0; self._E = None

    def _effs(self, m):
        if self._E is None:
            from movement_law.spec.derive import subtree
            self._E = []
            for bn in self.params["effector_bodies"]:
                sub = set(subtree(m, m.body(bn).id)); self._E.append({g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in sub})
        return self._E

    def monitor(self, m, d):
        n = self.params["obj"]; z = float(self.ctx.obj_pos(d, n)[2]); O = self.ctx.object_geoms[n]
        if self.z0 is None: self.z0 = z
        each = [contacts_between(m, d, E, O)[1] >= 1 for E in self._effs(m)]
        fw, _ = contacts_between(m, d, self.ctx.world_geoms, O)
        if z - self.z0 >= self.params.get("lift", 0.05) and all(each) and fw == 0.0:
            if self.ok_since is None: self.ok_since = float(d.time)
            self.max_held = max(self.max_held, float(d.time) - self.ok_since)
        else: self.ok_since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.ok_since) if self.ok_since is not None else 0.0
        if self.params.get("anytime"):                                    # transfer: a bimanual hold of >= hold_s at some point (then set down)
            return self.max_held >= h, dict(longest_hold_s=_r(self.max_held, 3)), ([] if self.max_held >= h else [f"longest hold by both {self.max_held:.2f} s (need {h} s)"])
        return cur >= h, dict(held_at_end_s=_r(cur, 3), longest_hold_s=_r(self.max_held, 3)), ([] if cur >= h else [f"held by both {cur:.2f} s at the end (need {h} s)"])


class GripForceBand(Goal):
    """contact:grasp:force: for the last hold_s the object is lifted >= lift above its start, touched by the effector (>= 2
    contacts) and by nothing in the world, and the grip force (half the total effector-object normal force: the squeeze each
    jaw applies) stays inside [f_lo, f_hi]; at no time after the first touch does it exceed f_crush (a crushing grip that then
    relaxes into the band fails)."""
    effect = "contact:grasp:force"

    def reset(self): self.z0 = None; self.ok_since = None; self.max_ok = 0.0; self.peak = 0.0; self.last = 0.0

    def monitor(self, m, d):
        n = self.params["obj"]; z = float(self.ctx.obj_pos(d, n)[2])
        if self.z0 is None: self.z0 = z
        f, k = contacts_between(m, d, self.ctx.effector_geoms or self.ctx.robot_geoms, self.ctx.object_geoms[n])
        fw, _ = contacts_between(m, d, self.ctx.world_geoms, self.ctx.object_geoms[n]); g = 0.5 * f
        self.peak = max(self.peak, g); self.last = g
        ok = z - self.z0 >= self.params.get("lift", 0.03) and k >= 2 and fw == 0.0 and self.params["f_lo"] <= g <= self.params["f_hi"]
        if ok:
            if self.ok_since is None: self.ok_since = float(d.time)
            self.max_ok = max(self.max_ok, float(d.time) - self.ok_since)
        else: self.ok_since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.5); cur = (float(d.time) - self.ok_since) if self.ok_since is not None else 0.0
        fc = self.params.get("f_crush", 1.5 * self.params["f_hi"]); why = []
        if cur < h: why.append(f"in-band hold {cur:.2f} s at the end (need {h} s; grip {self.last:.2f} N, band [{self.params['f_lo']}, {self.params['f_hi']}])")
        if self.peak > fc: why.append(f"grip peaked at {self.peak:.2f} N (crush limit {fc:.2f})")
        return not why, dict(band_hold_s=_r(cur, 3), longest_band_s=_r(self.max_ok, 3), grip_n=_r(self.last, 3), peak_grip_n=_r(self.peak, 3)), why


class Scooped(Goal):
    """relocate:object:scoop: for the last hold_s the object is >= lift above its start, touching the tool, and touching neither
    the robot nor the world (it rides on the held tool, it was never grasped); the tool itself touches no world geometry."""
    effect = "relocate:object:scoop"

    def reset(self): self.z0 = None; self.ok_since = None; self.max_ok = 0.0; self.robot_touch = 0.0

    def monitor(self, m, d):
        n, tl = self.params["obj"], self.params["tool"]; z = float(self.ctx.obj_pos(d, n)[2])
        if self.z0 is None: self.z0 = z
        G = self.ctx.object_geoms
        ft, kt = contacts_between(m, d, G[tl], G[n]); fr, _ = contacts_between(m, d, self.ctx.robot_geoms, G[n])
        fw, _ = contacts_between(m, d, self.ctx.world_geoms, G[n]); fwt, _ = contacts_between(m, d, self.ctx.world_geoms, G[tl])
        self.robot_touch = max(self.robot_touch, fr)
        ok = z - self.z0 >= self.params.get("lift", 0.03) and kt >= 1 and fr == 0.0 and fw == 0.0 and fwt == 0.0
        if ok:
            if self.ok_since is None: self.ok_since = float(d.time)
            self.max_ok = max(self.max_ok, float(d.time) - self.ok_since)
        else: self.ok_since = None
        self._z = z

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.ok_since) if self.ok_since is not None else 0.0
        why = [] if cur >= h else [f"carried on the tool {cur:.2f} s at the end (need {h} s; object {getattr(self, '_z', 0) - (self.z0 or 0):.3f} m above start)"]
        return not why, dict(scooped_s=_r(cur, 3), longest_s=_r(self.max_ok, 3), rise_m=_r(getattr(self, "_z", 0) - (self.z0 or 0)), max_robot_touch_n=_r(self.robot_touch, 3)), why


class Regrasped(Goal):
    """reorient:object:regrasp: the object is held (lifted >= lift, >= 2 effector contacts, no world contact) twice, and the grasp
    axis IN THE OBJECT'S OWN FRAME (principal direction of the effector-object contact normals, sign-free) differs by >= angle_deg
    between the first sustained hold (>= first_s) and the final hold (>= hold_s at the end). One continuous grasp cannot change
    it: the object has to be set down, released and grasped again another way."""
    effect = "reorient:object:regrasp"

    def reset(self): self.z0 = None; self.since = None; self.first = None; self.cur = None; self.acc = None

    def _axis(self, m, d, n):
        mj = __import__("mujoco"); E = self.ctx.effector_geoms or self.ctx.robot_geoms; O = self.ctx.object_geoms[n]
        R = d.xmat[self.ctx.objects[n]].reshape(3, 3); S = np.zeros((3, 3)); k = 0
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in E and g2 in O) or (g1 in O and g2 in E):
                nv = R.T @ np.asarray(c.frame[:3], float); S += np.outer(nv, nv); k += 1
        if k < 2: return None
        w, V = np.linalg.eigh(S); return V[:, -1]

    def monitor(self, m, d):
        n = self.params["obj"]; z = float(self.ctx.obj_pos(d, n)[2])
        if self.z0 is None: self.z0 = z
        fw, _ = contacts_between(m, d, self.ctx.world_geoms, self.ctx.object_geoms[n])
        a = self._axis(m, d, n) if (z - self.z0 >= self.params.get("lift", 0.03) and fw == 0.0) else None
        if a is None: self.since = None; self.acc = None; return
        if self.since is None: self.since = float(d.time); self.acc = np.zeros((3, 3))
        self.acc += np.outer(a, a); w, V = np.linalg.eigh(self.acc); ax = V[:, -1]
        held = float(d.time) - self.since
        if self.first is None and held >= self.params.get("first_s", 0.3): self.first = ax
        self.cur = (held, ax)

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); why = []
        held, ax = self.cur if self.cur is not None and self.since is not None else (0.0, None)
        ang = None
        if self.first is not None and ax is not None: ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(self.first, ax)), 0, 1))))
        if self.first is None: why.append("never held (first grasp)")
        if held < h: why.append(f"final hold {held:.2f} s (need {h} s)")
        if ang is None or ang < self.params.get("angle_deg", 60): why.append(f"grasp axis in the object frame changed {0 if ang is None else ang:.1f} deg (need {self.params.get('angle_deg', 60)})")
        return not why, dict(final_hold_s=_r(held, 3), grasp_change_deg=_r(ang, 2)), why
