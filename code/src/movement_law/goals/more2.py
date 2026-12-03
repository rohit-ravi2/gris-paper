"""Third batch of effect predicates: tracking a moving point, perching, base pose (position + heading), corridor following,
docking against a contact target, effector tracking and ordered strikes. Thresholds are goal parameters (declared by each
skill version), never fitted."""
import numpy as np
from .base import Goal, contacts_between, forbidden_contacts
from .more import _yaw, _wrap


def _r(x, n=4): return None if x is None else round(float(x), n)


def _interp(times, pts, t):
    times = np.asarray(times, float); pts = np.asarray(pts, float)
    return np.array([np.interp(t, times, pts[:, k]) for k in range(pts.shape[1])])


def _named(ctx, name):
    return ctx.object_geoms.get(name) or {g for g in ctx.world_geoms if ctx.m.geom(g).name == name}


class _Track(Goal):
    """shared: a point (base COM or effector) follows a sampled moving target over [t_start, t_end]: RMS and max error bounded."""
    def reset(self): self.se = 0.0; self.n = 0; self.emax = 0.0; self.min_up = 1.0; self.bad = set()

    def point(self, d): raise NotImplementedError

    def monitor(self, m, d):
        self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)
        t = float(d.time)
        if self.params["t_start"] <= t <= self.params["t_end"]:
            tgt = _interp(self.params["times"], self.params["points"], t); p = self.point(d)[:len(tgt)]
            e = float(np.linalg.norm(p - tgt)); self.se += e * e; self.n += 1; self.emax = max(self.emax, e)

    def evaluate(self, m, d, trace):
        rms = float(np.sqrt(self.se / max(self.n, 1))); why = []
        if self.n == 0: why.append("tracking window never reached")
        if rms > self.params["tol_rms"]: why.append(f"tracking RMS {rms:.3f} m (max {self.params['tol_rms']})")
        if self.emax > self.params["tol_max"]: why.append(f"tracking peak error {self.emax:.3f} m (max {self.params['tol_max']})")
        if self.min_up < self.params.get("up_min", 0.8): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world")
        return not why, dict(track_rms_m=_r(rms), track_max_m=_r(self.emax), samples=self.n, min_up=_r(self.min_up)), why


class BaseTracking(_Track):
    """relocate (base, tracking): the base COM follows a moving point."""
    effect = "relocate:base:tracking"
    def point(self, d): return np.array(d.subtree_com[self.ctx.root])


class EffectorTracking(_Track):
    """relocate (effector, tracking): the effector point follows a moving point."""
    effect = "relocate:effector:tracking"
    def point(self, d): return np.asarray(self.ctx.effector_point(d), float)


class Perched(Goal):
    """absorb momentum on a raised platform (aerial): airborne, then first touchdown is on the platform at <= v_touch, and the body
    ends resting on the platform (touching it, not the floor), upright and at rest."""
    effect = "absorb_momentum:perch"

    def reset(self): self.airborne = False; self.z0 = None; self.touch = None; self.min_up = 1.0

    def monitor(self, m, d):
        self.min_up = min(self.min_up, self.ctx.up(d)); z = float(d.xpos[self.ctx.root][2])
        if self.z0 is None: self.z0 = z
        if self.touch is None:
            f, n = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.world_geoms)
            if not n and z - self.z0 >= self.params.get("air_h", 0.3): self.airborne = True
            if n and self.airborne:
                fp, npl = contacts_between(m, d, self.ctx.robot_geoms, _named(self.ctx, self.params["platform"]))
                self.touch = (abs(float(self.ctx.base_vel(d)[2])), bool(npl))

    def evaluate(self, m, d, trace):
        why = []; v = float(np.linalg.norm(self.ctx.base_vel(d)))
        plat = _named(self.ctx, self.params["platform"]); other = set(self.ctx.world_geoms) - plat
        _, n_on = contacts_between(m, d, self.ctx.robot_geoms, plat); _, n_off = contacts_between(m, d, self.ctx.robot_geoms, other)
        if not self.airborne: why.append("never airborne")
        elif self.touch is None: why.append("never touched down")
        else:
            if not self.touch[1]: why.append("first touchdown was not on the platform")
            if self.touch[0] > self.params.get("v_touch", 0.4): why.append(f"touchdown at {self.touch[0]:.3f} m/s (max {self.params.get('v_touch', 0.4)})")
        if not n_on: why.append("not resting on the platform at the end")
        if n_off: why.append("touching something other than the platform at the end")
        if v > 0.05: why.append(f"not at rest ({v:.3f} m/s)")
        if self.min_up < self.params.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        return not why, dict(touchdown_speed=_r(self.touch[0] if self.touch else None), min_up=_r(self.min_up)), why


class BasePose(Goal):
    """relocate base to a pose: ends within tol of the target xy AND within yaw_tol of the target heading (absolute, rad), upright, at rest."""
    effect = "relocate:base:pose"

    def reset(self): self.min_up = 1.0; self.bad = set()

    def monitor(self, m, d):
        self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)

    def evaluate(self, m, d, trace):
        p = np.array(d.subtree_com[self.ctx.root][:2]); e = float(np.linalg.norm(p - np.asarray(self.params["target"], float)[:2]))
        ey = abs(_wrap(_yaw(d, self.ctx.attitude) - self.params["yaw"])); v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if e > self.params.get("tol", 0.05): why.append(f"base {e:.3f} m from the target")
        if ey > self.params.get("yaw_tol", 0.05): why.append(f"heading off by {ey:.3f} rad")
        if v > self.params.get("v_end", 0.05): why.append(f"base still moving ({v:.3f} m/s)")
        if self.min_up < self.params.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world")
        return not why, dict(base_err_m=_r(e), heading_err_rad=_r(ey), base_speed_end=_r(v)), why


class CorridorFollow(Goal):
    """relocate along a line (base): while between the endpoints, the base stays within half_width of the line a->b; it reaches b
    (end_tol) and stops."""
    effect = "relocate:base_path:track"

    def reset(self): self.dev = 0.0; self.smax = 0.0; self.min_up = 1.0; self.bad = set()

    def monitor(self, m, d):
        self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)
        a = np.asarray(self.params["a"], float); b = np.asarray(self.params["b"], float); u = b - a; L = float(np.linalg.norm(u)); u /= L
        p = np.array(d.subtree_com[self.ctx.root][:2]) - a; s = float(p @ u); lat = abs(float(p[0] * u[1] - p[1] * u[0]))
        self.smax = max(self.smax, s / L)
        if 0.0 <= s <= L: self.dev = max(self.dev, lat)

    def evaluate(self, m, d, trace):
        b = np.asarray(self.params["b"], float); e = float(np.linalg.norm(np.array(d.subtree_com[self.ctx.root][:2]) - b))
        v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if self.dev > self.params["half_width"]: why.append(f"left the corridor by {self.dev:.3f} m (half width {self.params['half_width']})")
        if e > self.params.get("end_tol", 0.05): why.append(f"ended {e:.3f} m from the line's end")
        if v > self.params.get("v_end", 0.05): why.append(f"base still moving ({v:.3f} m/s)")
        if self.min_up < self.params.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world")
        return not why, dict(max_lateral_m=_r(self.dev), end_err_m=_r(e), progress=_r(self.smax)), why


class Docked(Goal):
    """relocate base into contact: the robot touches the dock at an approach speed <= v_max, ends touching it, at rest; no other
    non-support world contact."""
    effect = "relocate:base:contact"

    def reset(self): self.v_touch = None; self.min_up = 1.0; self.bad = set()

    def monitor(self, m, d):
        dock = _named(self.ctx, self.params["dock"]); self.min_up = min(self.min_up, self.ctx.up(d))
        self.bad |= forbidden_contacts(m, d, self.ctx, allow=()) - self._dock_touchers(m, d, dock)
        if self.v_touch is None and contacts_between(m, d, self.ctx.robot_geoms, dock)[1]:
            self.v_touch = float(np.linalg.norm(self.ctx.base_vel(d)[:2]))

    def _dock_touchers(self, m, d, dock):
        out = set()
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in dock: out.add(g2)
            if g2 in dock: out.add(g1)
        return out

    def evaluate(self, m, d, trace):
        dock = _named(self.ctx, self.params["dock"]); _, n = contacts_between(m, d, self.ctx.robot_geoms, dock)
        v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if self.v_touch is None: why.append("never touched the dock")
        elif self.v_touch > self.params.get("v_max", 0.1): why.append(f"hit the dock at {self.v_touch:.3f} m/s (max {self.params.get('v_max', 0.1)})")
        if not n: why.append("not touching the dock at the end")
        if v > self.params.get("v_end", 0.05): why.append(f"base still moving ({v:.3f} m/s)")
        if self.min_up < self.params.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world (other than the dock)")
        return not why, dict(touch_speed=_r(self.v_touch), touching_end=bool(n), base_speed_end=_r(v)), why


class StruckInOrder(Goal):
    """impulse sequence: each named target receives a contact impulse (peak normal force >= f_min) in the listed order; a target hit
    out of order fails."""
    effect = "impulse:sequence"

    def reset(self): self.k = 0; self.order_err = False; self.peaks = [0.0] * len(self.params["targets"])

    def monitor(self, m, d):
        ts = self.params["targets"]
        for i, nme in enumerate(ts):
            f, _ = contacts_between(m, d, self.ctx.effector_geoms or self.ctx.robot_geoms, _named(self.ctx, nme)); self.peaks[i] = max(self.peaks[i], f)
            if f >= self.params.get("f_min", 2.0):
                if i == self.k: self.k += 1
                elif i > self.k: self.order_err = True

    def evaluate(self, m, d, trace):
        n = len(self.params["targets"]); why = []
        if self.k < n: why.append(f"struck {self.k}/{n} targets in order")
        if self.order_err: why.append("a target was struck out of order")
        return not why, dict(struck=self.k, of=n, peak_force_n=[_r(x, 2) for x in self.peaks]), why


class ButtonPressed(Goal):
    """actuate a spring button: its joint travels >= depth (pressed), and at the end it has returned to <= release_tol (let go)."""
    effect = "actuate:button"

    def reset(self): self.qmax = 0.0; self.adr = None

    def monitor(self, m, d):
        if self.adr is None:
            import mujoco as mj
            self.adr = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, self.params["joint"])])
        self.qmax = max(self.qmax, float(d.qpos[self.adr]))

    def evaluate(self, m, d, trace):
        q = float(d.qpos[self.adr]); why = []
        if self.qmax < self.params["depth"]: why.append(f"button travelled {self.qmax:.4f} m (need {self.params['depth']})")
        if q > self.params.get("release_tol", 0.002): why.append(f"button still pressed at the end ({q:.4f} m)")
        return not why, dict(max_travel_m=_r(self.qmax), end_travel_m=_r(q)), why


class EffectorLine(Goal):
    """draw a line: while the effector touches the target surface, its point stays within half_width of the line a->b (xy), and the
    in-contact progress along the line reaches >= min_frac of its length."""
    effect = "relocate:effector_path:surface"

    def reset(self): self.dev = 0.0; self.smin = None; self.smax = None

    def monitor(self, m, d):
        f, n = contacts_between(m, d, self.ctx.effector_geoms or self.ctx.robot_geoms, _named(self.ctx, self.params["target"]))
        if f < self.params.get("f_min", 0.5): return
        a = np.asarray(self.params["a"], float); b = np.asarray(self.params["b"], float); u = b - a; L = float(np.linalg.norm(u)); u /= L
        pnt = np.asarray(self.ctx.effector_point(d), float)[:2] - a; s = float(pnt @ u) / L
        self.dev = max(self.dev, abs(float(pnt[0] * u[1] - pnt[1] * u[0])))
        self.smin = s if self.smin is None else min(self.smin, s); self.smax = s if self.smax is None else max(self.smax, s)

    def evaluate(self, m, d, trace):
        cov = 0.0 if self.smin is None else max(0.0, min(self.smax, 1.0) - max(self.smin, 0.0)); why = []
        if cov < self.params.get("min_frac", 0.8): why.append(f"drew {cov:.2f} of the line in contact (need {self.params.get('min_frac', 0.8)})")
        if self.dev > self.params["half_width"]: why.append(f"strayed {self.dev:.4f} m from the line (max {self.params['half_width']})")
        return not why, dict(line_coverage=_r(cov), max_lateral_m=_r(self.dev)), why


class BaseHeld(Goal):
    """support (mobile base held): the root body's floor position stays within tol of its start for the whole episode (the base
    resists the arm's reaction), heading within yaw_tol."""
    effect = "support:base_hold"

    def reset(self): self.p0 = None; self.y0 = None; self.drift = 0.0; self.ydrift = 0.0

    def monitor(self, m, d):
        p = np.array(d.xpos[self.ctx.root][:2]); y = _yaw(d, self.ctx.root)
        if self.p0 is None: self.p0 = p; self.y0 = y
        self.drift = max(self.drift, float(np.linalg.norm(p - self.p0))); self.ydrift = max(self.ydrift, abs(_wrap(y - self.y0)))

    def evaluate(self, m, d, trace):
        why = []
        if self.drift > self.params.get("tol", 0.01): why.append(f"base drifted {self.drift:.4f} m (max {self.params.get('tol', 0.01)})")
        if self.ydrift > self.params.get("yaw_tol", 0.02): why.append(f"base heading drifted {self.ydrift:.4f} rad")
        return not why, dict(base_drift_m=_r(self.drift), base_yaw_drift_rad=_r(self.ydrift)), why


class BaseMoved(Goal):
    """the root body ended >= min_dist (floor) from its start: the task was done by moving the base, not the arm alone."""
    effect = "relocate:base"

    def reset(self): self.p0 = None

    def monitor(self, m, d):
        if self.p0 is None: self.p0 = np.array(d.xpos[self.ctx.root][:2])

    def evaluate(self, m, d, trace):
        dist = float(np.linalg.norm(np.array(d.xpos[self.ctx.root][:2]) - self.p0)); ok = dist >= self.params["min_dist"]
        return ok, dict(base_travel_m=_r(dist)), ([] if ok else [f"base moved {dist:.3f} m (need >= {self.params['min_dist']})"])


def _fp(d, f, locs):
    """world contact point of foot body f (its local contact offset from params['foot_local'], else the body origin)."""
    loc = (locs or {}).get(f) if isinstance(locs, dict) else None
    if loc is None: return np.array(d.xpos[f])
    return np.array(d.xpos[f]) + d.xmat[f].reshape(3, 3) @ np.asarray(loc, float)


def _foot_geoms(ctx, foot_body):
    return {g for g in ctx.robot_geoms if int(ctx.m.geom_bodyid[g]) == foot_body and (ctx.m.geom_contype[g] or ctx.m.geom_conaffinity[g])}


class FeetLifted(Goal):
    """reduced support / stepping: each listed foot body, in order, is clear of the world (no contact) and >= h_min above its start
    for >= t_min continuously; at the end every foot is back down (unless keep_up), the body is upright (up >= up_min) and no
    non-foot robot geom touched the world."""
    effect = "support:reduced"

    def reset(self): self.k = 0; self.since = None; self.z0 = None; self.min_up = 1.0; self.bad = set(); self.best = [0.0] * len(self.params["feet"])

    def _z(self, d, f): return float(_fp(d, f, self.params.get("foot_local"))[2])

    def monitor(self, m, d):
        feet = self.params["feet"]
        if self.z0 is None: self.z0 = {f: self._z(d, f) for f in set(feet)}
        self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)
        if self.k >= len(feet): return
        f = feet[self.k]; _, n = contacts_between(m, d, _foot_geoms(self.ctx, f), self.ctx.world_geoms)
        clear = n == 0 and self._z(d, f) - self.z0[f] >= self.params["h_min"]
        if clear:
            if self.since is None: self.since = float(d.time)
            self.best[self.k] = max(self.best[self.k], float(d.time) - self.since)
            if float(d.time) - self.since >= self.params["t_min"] and not self.params.get("keep_up"): self.k += 1; self.since = None
        else: self.since = None

    def evaluate(self, m, d, trace):
        feet = self.params["feet"]; why = []
        done = self.k if not self.params.get("keep_up") else (1 if self.since is not None and float(d.time) - self.since >= self.params["t_min"] else 0)
        if done < len(feet): why.append(f"lifted {done}/{len(feet)} feet clear for {self.params['t_min']} s (best {[round(b, 2) for b in self.best]})")
        if not self.params.get("keep_up"):
            down = [f for f in set(feet) if contacts_between(m, d, _foot_geoms(self.ctx, f), self.ctx.world_geoms)[1] == 0]
            if down: why.append(f"{len(down)} feet not back on the ground at the end")
        if self.min_up < self.params.get("up_min", 0.9): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-foot contact with the world")
        return not why, dict(feet_done=done, of=len(feet), best_clear_s=[_r(b, 3) for b in self.best], min_up=_r(self.min_up)), why


class LevelOnSlope(Goal):
    """stand level on an incline: for the final hold_s the body's up axis is within att_tol of the true vertical (-gravity), the feet
    have not slipped (each foot within slip_tol of its start), and nothing but the feet touches the world."""
    effect = "support:maintain:slope"

    def reset(self): self.since = None; self.best = 0.0; self.f0 = None; self.slip = 0.0; self.bad = set(); self.err = None

    def monitor(self, m, d):
        g = -np.asarray(m.opt.gravity, float); g /= np.linalg.norm(g)
        up = d.xmat[self.ctx.attitude].reshape(3, 3)[:, 2]; self.err = float(np.arccos(np.clip(up @ g, -1, 1)))
        feet = self.params["feet"]
        if d.time >= self.params.get("t0", 0.0):                 # slip is measured from t0 (after the drop from the keyframe has settled)
            L = self.params.get("foot_local")
            if self.f0 is None: self.f0 = {f: _fp(d, f, L) for f in feet}
            self.slip = max([self.slip] + [float(np.linalg.norm(_fp(d, f, L)[:2] - self.f0[f][:2])) for f in feet])
        self.bad |= forbidden_contacts(m, d, self.ctx)
        if self.err <= self.params["att_tol"]:
            if self.since is None: self.since = float(d.time)
            self.best = max(self.best, float(d.time) - self.since)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params["hold_s"]; cur = (float(d.time) - self.since) if self.since is not None else 0.0; why = []
        if cur < h: why.append(f"level within {self.params['att_tol']} rad for {cur:.2f} s at the end (need {h}; tilt now {self.err:.3f} rad)")
        if self.slip > self.params.get("slip_tol", 0.01): why.append(f"feet slipped {self.slip:.4f} m")
        if self.bad: why.append("non-foot contact with the world")
        return not why, dict(level_hold_s=_r(cur, 3), tilt_end_rad=_r(self.err), foot_slip_m=_r(self.slip)), why


class FingertipsAt(Goal):
    """relocate (fingertips): every listed tip (body, local point) is within tol of its target for the final hold_s."""
    effect = "relocate:effector:fingertip"

    def reset(self): self.since = None; self.err = {}

    def _errs(self, d):
        out = {}
        for t in self.params["tips"]:
            b = t["body"]; w = np.array(d.xpos[b]) + d.xmat[b].reshape(3, 3) @ np.asarray(t["local"], float); out[t["name"]] = float(np.linalg.norm(w - np.asarray(t["target"], float)))
        return out

    def monitor(self, m, d):
        self.err = self._errs(d)
        if max(self.err.values()) <= self.params["tol"]:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params["hold_s"]; cur = (float(d.time) - self.since) if self.since is not None else 0.0
        ok = cur >= h - 1e-9
        return ok, dict(tip_err_m={k: _r(v) for k, v in self.err.items()}, held_s=_r(cur, 3)), ([] if ok else [f"tips within {self.params['tol']} m for {cur:.2f} s (need {h}); errors {({k: round(v, 4) for k, v in self.err.items()})}"])
