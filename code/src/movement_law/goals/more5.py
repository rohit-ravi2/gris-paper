"""Effect predicates, fifth set (step 5, dynamic capture). New file so parallel branches do not conflict on more3/more4."""
import numpy as np
from .base import Goal, contacts_between


def _r(x, n=4): return None if x is None else round(float(x), n)


class Caught(Goal):
    """absorb_momentum:object: an object launched at t_launch (by the environment, from a pad) is caught in free flight: no robot
    geom touches it before the launch, nothing but the robot touches it after t_launch + grace (it never falls back onto the pad,
    a table or the floor), and for the last hold_s it is >= lift above its start with >= 2 effector contacts. Picking it off the
    pad before the launch touches it early; letting it fall lands it on the world; both fail."""
    effect = "absorb_momentum:object"

    def reset(self): self.z0 = None; self.since = None; self.pre = 0.0; self.post_world_t = None; self.max_ok = 0.0; self.peak_v = 0.0

    def monitor(self, m, d):
        n = self.params["obj"]; c = self.ctx; t = float(d.time); z = float(c.obj_pos(d, n)[2])
        if self.z0 is None: self.z0 = z
        E = c.effector_geoms or c.robot_geoms
        fr, _ = contacts_between(m, d, c.robot_geoms, c.object_geoms[n]); fe, k = contacts_between(m, d, E, c.object_geoms[n])
        fw, _ = contacts_between(m, d, c.world_geoms, c.object_geoms[n]); tl = self.params["t_launch"]
        if t < tl: self.pre = max(self.pre, fr)
        if t >= tl + self.params.get("grace_s", 0.03):
            if fw > 0.0 and self.post_world_t is None: self.post_world_t = t
            self.peak_v = max(self.peak_v, float(sum(v * v for v in c.obj_vel(d, n))) ** 0.5)
        ok = t >= tl and z - self.z0 >= self.params.get("lift", 0.05) and k >= 2 and fw == 0.0
        if ok:
            if self.since is None: self.since = t
            self.max_ok = max(self.max_ok, t - self.since)
        else: self.since = None

    def evaluate(self, m, d, trace):
        h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0; why = []
        if self.pre > 0.0: why.append(f"robot touched the object before the launch ({self.pre:.2f} N): not a catch")
        if self.post_world_t is not None: why.append(f"object touched the world at t={self.post_world_t:.3f} after the launch (dropped)")
        if cur < h: why.append(f"held {cur:.2f} s at the end (need {h} s)")
        return not why, dict(caught_hold_s=_r(cur, 3), longest_hold_s=_r(self.max_ok, 3), pre_launch_touch_n=_r(self.pre, 3),
                             world_touch_t=_r(self.post_world_t, 3), flight_peak_speed=_r(self.peak_v, 3)), why


class Kicked(Goal):
    """impulse:foot: the object ends at rest in a target zone, r_min <= r <= r_max (xy) from its start and within +-half_angle_deg
    of the kick direction u, not touching the robot. r_min is set by the skill above the distance contact alone can carry it (the foot's own reach past the
    object's face), so the object must have been launched: a push that stays in contact cannot get there."""
    effect = "impulse:foot"

    def evaluate(self, m, d, trace):
        n = self.params["obj"]; p = self.ctx.obj_pos(d, n); o = np.asarray(self.params["origin"], float); u = np.asarray(self.params["u"], float)
        v = float(np.linalg.norm(self.ctx.obj_vel(d, n))); rel = p[:2] - o; r = float(np.linalg.norm(rel))
        ang = float(np.degrees(np.arccos(np.clip(np.dot(rel, u) / max(r, 1e-9), -1, 1)))) if r > 1e-6 else 180.0
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[n]); why = []
        if r < self.params["r_min"]: why.append(f"object moved {r:.3f} m (need >= {self.params['r_min']:.3f}: beyond the foot's contact reach)")
        if self.params.get("r_max") is not None and r > self.params["r_max"]: why.append(f"object moved {r:.3f} m, past the zone's far edge {self.params['r_max']:.3f}")
        if ang > self.params.get("half_angle_deg", 30): why.append(f"object {ang:.1f} deg off the kick direction (max {self.params.get('half_angle_deg', 30)})")
        if v > self.params.get("v_tol", 0.05): why.append(f"object still moving ({v:.3f} m/s)")
        if f > 0.05: why.append(f"robot still touching the object ({f:.2f} N)")
        return not why, dict(kick_range_m=_r(r), off_axis_deg=_r(ang, 2), object_speed=_r(v), release_force_n=_r(f, 3)), why


class Jumped(Goal):
    """impulse:base: a flight phase (no robot geom touches the world) of >= flight_min s with the base rising >= rise_min above
    its start height during it, then a landing: for the last hold_s the base is upright (up >= up_min), within z_tol of its start
    height (standing again, not collapsed) and at rest. A slow rise (stand tall) never leaves the ground; a fall never stands."""
    effect = "impulse:base"

    def reset(self): self.z0 = None; self.air = 0.0; self.zair = -np.inf; self.best = (0.0, 0.0); self.since = None; self.last = None

    def monitor(self, m, d):
        c = self.ctx; z = float(d.xpos[c.root][2]); t = float(d.time)
        if self.z0 is None: self.z0 = z
        touching = any((int(k.geom1) in c.robot_geoms and int(k.geom2) in c.world_geoms) or (int(k.geom2) in c.robot_geoms and int(k.geom1) in c.world_geoms)
                       for k in d.contact[:d.ncon])
        if touching: self.air = 0.0; self.zair = -np.inf
        else:
            self.air += float(m.opt.timestep); self.zair = max(self.zair, z)
            if self.air >= self.best[0]: self.best = (self.air, max(self.best[1], self.zair - self.z0))
        if self.best[0] >= self.params.get("flight_min", 0.06) and not touching: self.best = (self.best[0], max(self.best[1], self.zair - self.z0))
        v = float(np.linalg.norm(d.qvel[c.base_dof:c.base_dof + 3])) if c.base_dof is not None else 0.0
        ok = c.up(d) >= self.params.get("up_min", 0.9) and abs(z - self.z0) <= self.params.get("z_tol", 0.04) and v <= self.params.get("v_tol", 0.05) and touching
        self.last = (c.up(d), z - self.z0, v)
        if ok:
            if self.since is None: self.since = t
        else: self.since = None

    def evaluate(self, m, d, trace):
        fm, rm, h = self.params.get("flight_min", 0.06), self.params.get("rise_min", 0.04), self.params.get("hold_s", 1.0)
        cur = (float(d.time) - self.since) if self.since is not None else 0.0; why = []
        if self.best[0] < fm: why.append(f"longest flight {self.best[0]:.3f} s (need {fm})")
        if self.best[1] < rm: why.append(f"base rose {self.best[1]:.3f} m in flight (need {rm})")
        if cur < h: why.append(f"standing {cur:.2f} s at the end (need {h}; up {self.last[0]:.2f}, dz {self.last[1]:+.3f} m, speed {self.last[2]:.3f})")
        return not why, dict(flight_s=_r(self.best[0], 3), flight_rise_m=_r(self.best[1]), landed_stand_s=_r(cur, 3)), why
