"""Effect goals, eighth set (widened forms, toward 150 behaviours). New path."""
import numpy as np
from .base import Goal, forbidden_contacts, contacts_between
from .more import _yaw, _wrap
from .more6 import _r


class BaseBearing(Goal):
    """reorient:base:tracking: between t_start and t_end the heading follows a known moving bearing (the direction to a moving
    point) within an RMS and a peak error, while the base holds its position (horizontal drift <= max_drift from center) upright.
    Holding a fixed heading fails (the bearing sweeps by +-amplitude); following a moving point's position instead of facing it
    is a different effect (track_point)."""
    effect = "reorient:base:tracking"

    def reset(self): self.se = 0.0; self.n = 0; self.emax = 0.0; self.drift = 0.0; self.min_up = 1.0; self.bad = set()

    def monitor(self, m, d):
        P = self.params; t = float(d.time); self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)
        if P["t_start"] <= t <= P["t_end"]:
            b = float(np.interp(t, P["times"], P["bearings"])); e = abs(_wrap(_yaw(d, self.ctx.attitude) - b))
            self.se += e * e; self.n += 1; self.emax = max(self.emax, e)
            p = np.array(d.subtree_com[self.ctx.root]); self.drift = max(self.drift, float(np.linalg.norm((p - np.asarray(P["center"], float))[:2])))

    def evaluate(self, m, d, trace):
        P = self.params; rms = float(np.sqrt(self.se / self.n)) if self.n else np.inf; why = []
        if not self.n: why.append("never in the tracking window")
        if rms > P["tol_rms"]: why.append(f"bearing RMS error {rms:.3f} rad (tol {P['tol_rms']})")
        if self.emax > P["tol_max"]: why.append(f"bearing peak error {self.emax:.3f} rad (tol {P['tol_max']})")
        if self.drift > P.get("max_drift", 0.1): why.append(f"base drifted {self.drift:.3f} m while turning")
        if self.min_up < P.get("up_min", 0.8): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world")
        return not why, dict(bearing_rms_rad=_r(rms), bearing_max_rad=_r(self.emax), drift_m=_r(self.drift), min_up=_r(self.min_up)), why


def _floor_at(steps, xy):
    """Height of the floor under a point: the top of the step block whose footprint contains it, else 0."""
    h = 0.0
    for x0, x1, y0, y1, top in steps:
        if x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1: h = max(h, top)
    return h


class TerrainClearance(Goal):
    """relocate:base:terrain: the vehicle crosses a known stepped floor from its hover point to `end` while its clearance above
    the floor directly below (COM height minus that floor's height) stays in [c_lo, c_hi] from t_start until it arrives, then
    holds within tol_end of `end` at rest, never touching the steps. The band is narrower than the course's height range
    (c_hi - c_lo < top step), so no constant altitude passes: it must climb and descend with the ground."""
    effect = "relocate:base:terrain"

    def reset(self): self.cmin = np.inf; self.cmax = -np.inf; self.bad = set(); self.min_up = 1.0; self.arrived = False

    def monitor(self, m, d):
        P = self.params; self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)
        p = np.array(d.subtree_com[self.ctx.root])
        if float(d.time) >= P["t_start"] and not self.arrived:
            c = float(p[2] - _floor_at(P["steps"], p[:2])); self.cmin = min(self.cmin, c); self.cmax = max(self.cmax, c)
            if np.linalg.norm((p - np.asarray(P["end"], float))[:2]) <= P["tol_end"]: self.arrived = True

    def evaluate(self, m, d, trace):
        P = self.params; p = np.array(d.subtree_com[self.ctx.root]); e = float(np.linalg.norm(p - np.asarray(P["end"], float)))
        v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if not self.arrived or e > P["tol_end"]: why.append(f"ended {e:.3f} m from the end point (tol {P['tol_end']})")
        if self.cmin < P["c_lo"] or self.cmax > P["c_hi"]: why.append(f"clearance left the band: [{self.cmin:.3f}, {self.cmax:.3f}] vs [{P['c_lo']}, {P['c_hi']}]")
        if v > P.get("v_end", 0.1): why.append(f"still moving ({v:.3f} m/s)")
        if self.min_up < P.get("up_min", 0.8): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("touched the terrain")
        return not why, dict(end_err_m=_r(e), clearance_min_m=_r(self.cmin), clearance_max_m=_r(self.cmax), speed_end=_r(v)), why


class ContactAligned(Goal):
    """reorient:object:contact_align: a box that started yawed >= min_start (mod a quarter turn) against a fixed wall ends with one
    face flush to the wall (yaw error to the wall normal u, modulo pi/2, <= yaw_tol; the gap between that face and the wall
    <= gap_tol), upright, at rest and released. A push that only relocates the box short of the wall leaves its yaw unchanged."""
    effect = "reorient:object:contact_align"

    def reset(self): self.e0 = None; self.min_up = 1.0

    def _err(self, d):
        R = self.ctx.obj_xmat(d, self.params["obj"]) if hasattr(self.ctx, "obj_xmat") else None
        if R is None:
            import mujoco as mj
            b = mj.mj_name2id(self.ctx.m, mj.mjtObj.mjOBJ_BODY, self.params["obj"]); R = d.xmat[b].reshape(3, 3)
        u = np.asarray(self.params["u"], float); a = float(np.arctan2(R[1, 0], R[0, 0]) - np.arctan2(u[1], u[0]))
        q = (a + np.pi / 4) % (np.pi / 2) - np.pi / 4; return abs(q), R

    def monitor(self, m, d):
        e, R = self._err(d)
        if self.e0 is None: self.e0 = e
        self.min_up = min(self.min_up, float(R[2, 2]))

    def evaluate(self, m, d, trace):
        P = self.params; e, R = self._err(d); u = np.r_[np.asarray(P["u"], float), 0.0]; c = np.asarray(self.ctx.obj_pos(d, P["obj"]), float)
        hx, hy = P["half_xy"]; ext = abs(R[:, 0] @ u) * hx + abs(R[:, 1] @ u) * hy
        gap = float(P["wall_face"] - (c @ u + ext)); v = float(np.linalg.norm(self.ctx.obj_vel(d, P["obj"])))
        f, _ = contacts_between(m, d, self.ctx.robot_geoms, self.ctx.object_geoms[P["obj"]]); why = []
        if self.e0 is not None and self.e0 < P.get("min_start", 0.25): why.append(f"started only {self.e0:.3f} rad off (setup)")
        if e > P["yaw_tol"]: why.append(f"face {e:.3f} rad off the wall (tol {P['yaw_tol']})")
        if gap > P["gap_tol"]: why.append(f"face {gap:.4f} m short of the wall (tol {P['gap_tol']})")
        if v > 0.02: why.append("box still moving")
        if f > 0.05: why.append("robot still touching the box")
        if self.min_up < 0.95: why.append(f"box tipped (up {self.min_up:.3f})")
        return not why, dict(yaw_err_rad=_r(e), start_yaw_err_rad=_r(self.e0), gap_m=_r(gap), min_up=_r(self.min_up)), why


class BrakedAtMark(Goal):
    """absorb_momentum:brake: the base crosses a gate line s_gate along u (from origin) at >= v_min, then comes to rest with its
    COM within tol of the mark (s_mark along u, < brake_len past the gate) and within lat_tol of the line, upright, touching
    nothing but the floor. Arriving slowly (a proportional go-to slows long before the gate) or overshooting fails."""
    effect = "absorb_momentum:brake"

    def reset(self): self.v_gate = None; self.min_up = 1.0; self.bad = set(); self.prev = None

    def monitor(self, m, d):
        P = self.params; self.min_up = min(self.min_up, self.ctx.up(d)); self.bad |= forbidden_contacts(m, d, self.ctx)
        c = np.array(d.subtree_com[self.ctx.root][:2]); s = float((c - np.asarray(P["origin"], float)) @ np.asarray(P["u"], float))
        if self.v_gate is None and self.prev is not None and self.prev < P["s_gate"] <= s:
            self.v_gate = float(np.linalg.norm(self.ctx.base_vel(d)[:2]))
        self.prev = s

    def evaluate(self, m, d, trace):
        P = self.params; u = np.asarray(P["u"], float); c = np.array(d.subtree_com[self.ctx.root][:2]) - np.asarray(P["origin"], float)
        s = float(c @ u); lat = float(abs(c @ np.array([-u[1], u[0]]))); v = float(np.linalg.norm(self.ctx.base_vel(d))); why = []
        if self.v_gate is None: why.append("never crossed the gate")
        elif self.v_gate < P["v_min"]: why.append(f"crossed the gate at {self.v_gate:.3f} m/s (need >= {P['v_min']:.3f})")
        if abs(s - P["s_mark"]) > P["tol"]: why.append(f"stopped {s - P['s_mark']:+.3f} m from the mark (tol {P['tol']})")
        if lat > P["lat_tol"]: why.append(f"{lat:.3f} m off the line")
        if v > P.get("v_end", 0.02): why.append(f"still moving ({v:.3f} m/s)")
        if self.min_up < P.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        if self.bad: why.append("non-support contact with the world")
        return not why, dict(gate_speed=_r(self.v_gate), stop_err_m=_r(s - P["s_mark"]), lateral_m=_r(lat), speed_end=_r(v)), why


class PostureTracking(Goal):
    """support:posture:tracking (legged, feet planted): between t_start and t_end the base COM height follows a known moving
    reference z_ref(t) (several up-down cycles) within an RMS and a peak error, attitude within att_tol of level, only the feet
    touching the world. The tolerances are fractions of the reference's own swing, so holding any fixed posture fails."""
    effect = "support:posture:tracking"

    def reset(self): self.se = 0.0; self.n = 0; self.emax = 0.0; self.amax = 0.0; self.bad = set()

    def monitor(self, m, d):
        P = self.params; t = float(d.time); self.bad |= forbidden_contacts(m, d, self.ctx)
        if P["t_start"] <= t <= P["t_end"]:
            z = float(d.subtree_com[self.ctx.root][2]); e = abs(z - float(np.interp(t, P["times"], P["z_ref"])))
            self.se += e * e; self.n += 1; self.emax = max(self.emax, e)
            R = d.xmat[self.ctx.attitude].reshape(3, 3); pitch = float(np.arcsin(np.clip(-R[2, 0], -1, 1))); roll = float(np.arctan2(R[2, 1], R[2, 2]))
            self.amax = max(self.amax, abs(pitch - P.get("pitch0", 0.0)), abs(roll - P.get("roll0", 0.0)))

    def evaluate(self, m, d, trace):
        P = self.params; rms = float(np.sqrt(self.se / self.n)) if self.n else np.inf; why = []
        if rms > P["tol_rms"]: why.append(f"COM height RMS error {rms:.4f} m (tol {P['tol_rms']:.4f})")
        if self.emax > P["tol_max"]: why.append(f"COM height peak error {self.emax:.4f} m (tol {P['tol_max']:.4f})")
        if self.amax > P["att_tol"]: why.append(f"attitude left level by {self.amax:.3f} rad")
        if self.bad: why.append("non-foot contact with the world")
        return not why, dict(z_rms_m=_r(rms), z_max_m=_r(self.emax), att_max_rad=_r(self.amax)), why


class CarriedLoaded(Goal):
    """transfer:object:loose_payload: a loose object rides in a held open tool from the start to the end, never touching the robot
    or the world (it is never grasped and never spilled), and the tool ends at rest on the floor within tol of the target, released,
    with the payload still in it; the base moved >= min_base."""
    effect = "transfer:object:loose_payload"

    def reset(self): self.spill = None; self.rtouch = 0.0; self.b0 = None

    def monitor(self, m, d):
        G = self.ctx.object_geoms; n, tl = self.params["obj"], self.params["tool"]
        fr, _ = contacts_between(m, d, self.ctx.robot_geoms, G[n]); fw, _ = contacts_between(m, d, self.ctx.world_geoms, G[n])
        self.rtouch = max(self.rtouch, fr)
        if self.b0 is None: self.b0 = np.array(d.xpos[self.ctx.root][:2])
        if (fr > 0 or fw > 0) and self.spill is None: self.spill = float(d.time)

    def evaluate(self, m, d, trace):
        P = self.params; G = self.ctx.object_geoms; why = []
        tp = self.ctx.obj_pos(d, P["tool"]); e = float(np.linalg.norm(np.asarray(tp[:2]) - np.asarray(P["target"][:2])))
        _, kt = contacts_between(m, d, G[P["tool"]], G[P["obj"]]); fh, _ = contacts_between(m, d, self.ctx.robot_geoms, G[P["tool"]])
        db = float(np.linalg.norm(np.array(d.xpos[self.ctx.root][:2]) - self.b0))
        if self.spill is not None: why.append(f"payload touched the robot or the world at t={self.spill:.2f} s")
        if kt < 1: why.append("payload not in the tool at the end")
        if e > P["tol"]: why.append(f"tool {e:.3f} m from the target (tol {P['tol']})")
        if fh > 0: why.append("tool still held at the end")
        if db < P["min_base"]: why.append(f"base moved {db:.3f} m (need {P['min_base']})")
        return not why, dict(tool_err_m=_r(e), base_moved_m=_r(db), payload_robot_touch_n=_r(self.rtouch, 3)), why


class OrbitFacing(Goal):
    """relocate:base_path:orbit_facing (holonomic base): from start to end the base stays within tol_r of a circle of radius R
    about a centre while its heading points at the centre within tol_yaw; it sweeps >= sweep_min around the centre and ends at rest."""
    effect = "relocate:base_path:orbit_facing"

    def reset(self): self.er = 0.0; self.ey = 0.0; self.th = None; self.sw = 0.0

    def monitor(self, m, d):
        P = self.params; c = np.asarray(P["centre"], float); pos = np.array(d.xpos[self.ctx.root][:2]); v = c - pos
        R = d.xmat[self.ctx.root].reshape(3, 3); psi = float(np.arctan2(R[1, 0], R[0, 0]))
        self.er = max(self.er, abs(float(np.linalg.norm(v)) - P["radius"]))
        self.ey = max(self.ey, abs(float(np.angle(np.exp(1j * (psi - np.arctan2(v[1], v[0])))))))
        th = float(np.arctan2(-v[1], -v[0]))
        if self.th is not None: self.sw += float(np.angle(np.exp(1j * (th - self.th))))
        self.th = th; self._v = float(np.linalg.norm(self.ctx.base_vel(d)))

    def evaluate(self, m, d, trace):
        P = self.params; why = []
        if self.er > P["tol_r"]: why.append(f"left the circle by {self.er:.3f} m (tol {P['tol_r']})")
        if self.ey > P["tol_yaw"]: why.append(f"heading off the centre by {self.ey:.3f} rad (tol {P['tol_yaw']})")
        if abs(self.sw) < P["sweep_min"]: why.append(f"swept {abs(self.sw):.2f} rad around the centre (need {P['sweep_min']:.2f})")
        if self._v > P.get("v_end", 0.05): why.append(f"still moving {self._v:.3f} m/s")
        return not why, dict(radial_max_m=_r(self.er), bearing_max_rad=_r(self.ey), sweep_rad=_r(self.sw)), why
