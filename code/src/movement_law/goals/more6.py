"""Effect predicates, sixth set (step 5, widened forms: aerial / wheeled / arm). New file so parallel branches do not conflict."""
import numpy as np
from .base import Goal, contacts_between


def _r(x, n=4): return None if x is None else round(float(x), n)


def _geoms_of(m, name):
    mj = __import__("mujoco"); b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name)
    return b, {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == b}


class MovingPadLanded(Goal):
    """absorb_momentum:moving_pad (aerial): airborne (rise >= air_h), then the FIRST touchdown is on the moving pad with vertical
    speed <= v_touch and horizontal speed relative to the pad <= vh_touch; for the last hold_s the body rests on the pad only
    (no other world contact), upright, moving with it (|v_body - v_pad| <= v_rel_tol). A landing at the pad's start spot hits the
    floor; a hover never touches; a landing that does not match the pad's velocity slides or tips."""
    effect = "absorb_momentum:moving_pad"

    def reset(self): self.z0 = None; self.air = False; self.touch = None; self.since = None; self.min_up = 1.0; self.last = None

    def monitor(self, m, d):
        c = self.ctx
        if self.last is None: self.pb, self.pg = _geoms_of(m, self.params["pad"])
        mj = __import__("mujoco"); vp = np.zeros(6); mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.pb, vp, 0); vp = vp[3:]
        z = float(d.xpos[c.root][2]); vb = c.base_vel(d); self.min_up = min(self.min_up, c.up(d))
        if self.z0 is None: self.z0 = z
        _, n_all = contacts_between(m, d, c.robot_geoms, c.world_geoms); _, n_pad = contacts_between(m, d, c.robot_geoms, self.pg)
        if self.touch is None:
            if not n_all and z - self.z0 >= self.params.get("air_h", 0.3): self.air = True
            if n_all and self.air: self.touch = (abs(float(vb[2] - vp[2])), float(np.linalg.norm(vb[:2] - vp[:2])), bool(n_pad) and n_pad == n_all)
        rel = float(np.linalg.norm(vb - vp)); self.last = (rel, n_pad, n_all - n_pad)
        ok = self.touch is not None and n_pad > 0 and n_all == n_pad and rel <= self.params.get("v_rel_tol", 0.05) and c.up(d) >= self.params.get("up_min", 0.85)
        if ok:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        why = []; h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0
        if not self.air: why.append("never airborne")
        elif self.touch is None: why.append("never touched down")
        else:
            if not self.touch[2]: why.append("first touchdown was not (only) on the moving pad")
            if self.touch[0] > self.params.get("v_touch", 0.4): why.append(f"touchdown at {self.touch[0]:.3f} m/s vertical (max {self.params.get('v_touch', 0.4)})")
            if self.touch[1] > self.params.get("vh_touch", 0.15): why.append(f"touchdown {self.touch[1]:.3f} m/s across the pad (max {self.params.get('vh_touch', 0.15)})")
        if cur < h: why.append(f"riding the pad {cur:.2f} s at the end (need {h}; rel speed {self.last[0]:.3f}, off-pad contacts {self.last[2]})")
        if self.min_up < self.params.get("up_min", 0.85): why.append(f"tipped (up {self.min_up:.3f})")
        return not why, dict(touch_vz=_r(self.touch[0] if self.touch else None), touch_vrel_xy=_r(self.touch[1] if self.touch else None),
                             ride_s=_r(cur, 3), min_up=_r(self.min_up)), why


class ThroughAperture(Goal):
    """relocate:base:aperture: the base (COM) crosses the wall plane (point o, normal n) exactly once, forward, at a point inside
    the opening (|lateral| <= hw along `lat`, z in [z_lo, z_hi]); no robot geom ever touches a wall geom (names with `prefix`);
    for the last hold_s the base is within tol of `target` (beyond the wall), upright and at rest. Going over or around the wall
    crosses outside the opening; touching the frame fails; not crossing fails."""
    effect = "relocate:base:aperture"

    def reset(self): self.prev = None; self.cross = []; self.touch = None; self.since = None; self.W = None; self.last = None

    def monitor(self, m, d):
        c = self.ctx
        if self.W is None: self.W = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(self.params["prefix"])}
        p = np.array(d.subtree_com[c.root]); o = np.asarray(self.params["o"], float); n = np.asarray(self.params["n"], float)
        s = float((p - o) @ n)
        if self.prev is not None and (self.prev[0] < 0) != (s < 0):
            w = self.prev[0] / (self.prev[0] - s); q = self.prev[1] + (p - self.prev[1]) * w
            self.cross.append((1 if s >= 0 else -1, float((q - o) @ np.asarray(self.params["lat"], float)), float(q[2])))
        self.prev = (s, p)
        if self.touch is None and contacts_between(m, d, c.robot_geoms, self.W)[1]: self.touch = float(d.time)
        e = float(np.linalg.norm(p - np.asarray(self.params["target"], float))); v = float(np.linalg.norm(c.base_vel(d))); self.last = (e, v)
        ok = e <= self.params.get("tol", 0.1) and v <= self.params.get("v_tol", 0.05) and c.up(d) >= self.params.get("up_min", 0.9)
        if ok:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        why = []; h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0
        hw, zl, zh = self.params["hw"], self.params["z_lo"], self.params["z_hi"]
        if len(self.cross) != 1 or self.cross[0][0] != 1: why.append(f"crossed the wall plane {len(self.cross)} time(s) (need exactly one forward crossing)")
        else:
            _, lt, z = self.cross[0]
            if abs(lt) > hw or not zl <= z <= zh: why.append(f"crossed outside the opening (lateral {lt:+.3f} m of +-{hw:.3f}, z {z:.3f} m not in [{zl:.3f}, {zh:.3f}])")
        if self.touch is not None: why.append(f"touched the wall at t={self.touch:.3f}")
        if cur < h: why.append(f"held at the target {cur:.2f} s at the end (need {h}; err {self.last[0]:.3f} m, speed {self.last[1]:.3f})")
        c0 = self.cross[0] if self.cross else (0, None, None)
        return not why, dict(crossings=len(self.cross), cross_lateral_m=_r(c0[1]), cross_z_m=_r(c0[2]), wall_touch_t=_r(self.touch, 3), held_s=_r(cur, 3)), why


class GatesPassed(Goal):
    """relocate:base_path:gates (ground): K parallel gates (centre o_i, shared normal n, lateral axis lat, half-opening hw_i). The base
    COM crosses each gate's plane forward exactly once, in order, inside that gate's opening (|lateral| <= hw_i); no robot geom
    touches a gate post (geom names starting with `prefix`); for the last hold_s the base is within tol of `target`, at rest and
    upright. Driving straight at the target crosses the offset gates outside their openings or hits a post; standing still crosses none."""
    effect = "relocate:base_path:gates"

    def reset(self): self.prev = None; self.cross = []; self.touch = None; self.since = None; self.W = None; self.last = None

    def monitor(self, m, d):
        c = self.ctx
        if self.W is None: self.W = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith(self.params["prefix"])}
        p = np.array(d.subtree_com[c.root][:2]); n = np.asarray(self.params["n"], float); lat = np.asarray(self.params["lat"], float)
        s = [float((p - np.asarray(g[0], float)) @ n) for g in self.params["gates"]]
        if self.prev is not None:
            for i, (a, b) in enumerate(zip(self.prev[0], s)):
                if (a < 0) != (b < 0):
                    w = a / (a - b); q = self.prev[1] + (p - self.prev[1]) * w
                    self.cross.append((i, 1 if b >= 0 else -1, float((q - np.asarray(self.params["gates"][i][0], float)) @ lat)))
        self.prev = (s, p)
        if self.touch is None and contacts_between(m, d, c.robot_geoms, self.W)[1]: self.touch = float(d.time)
        e = float(np.linalg.norm(p - np.asarray(self.params["target"], float))); v = float(np.linalg.norm(c.base_vel(d)[:2])); self.last = (e, v)
        ok = e <= self.params.get("tol", 0.05) and v <= self.params.get("v_end", 0.05) and c.up(d) >= self.params.get("up_min", 0.85)
        if ok:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        why = []; G_ = self.params["gates"]; h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0
        order = [c[0] for c in self.cross]
        if order != list(range(len(G_))) or any(c[1] != 1 for c in self.cross):
            why.append(f"gate crossings {order} (need each of {len(G_)} gates once, forward, in order)")
        for i, sg, lt in self.cross:
            if abs(lt) > G_[i][1]: why.append(f"gate {i} crossed outside its opening (lateral {lt:+.3f} m of +-{G_[i][1]:.3f})")
        if self.touch is not None: why.append(f"touched a gate post at t={self.touch:.3f}")
        if cur < h: why.append(f"at rest at the target {cur:.2f} s at the end (need {h}; err {self.last[0]:.3f} m, speed {self.last[1]:.3f})")
        worst = max((abs(lt) - G_[i][1] for i, _, lt in self.cross), default=None)
        return not why, dict(crossings=len(self.cross), worst_margin_m=_r(-worst if worst is not None else None), post_touch_t=_r(self.touch, 3), held_s=_r(cur, 3)), why


class ToolPulled(Goal):
    """relocate:object:tool: an object that starts beyond the arm's top-down reach (checked at construction) ends at rest, upright and
    still on its surface, at radial distance <= s_max from the arm base along u (inside reach), having moved >= pull_min toward the
    base. It was touched by the tool (body `tool`) and never by any robot geom. A do-nothing leaves it out of reach; reaching for it
    with the hand cannot (it is out of reach) and any hand contact fails."""
    effect = "relocate:object:tool"

    def reset(self): self.ob = None; self.robot_touch = None; self.tool_touch = False; self.z0 = None; self.s0 = None; self.since = None; self.last = None

    def monitor(self, m, d):
        c = self.ctx; mj = __import__("mujoco")
        if self.ob is None:
            self.ob, self.og = _geoms_of(m, self.params["obj"]); _, self.tg = _geoms_of(m, self.params["tool"])
        x = np.array(d.xpos[self.ob]); b = np.asarray(self.params["base"], float); u = np.asarray(self.params["u"], float)
        s = float((x[:2] - b) @ u)
        if self.z0 is None: self.z0 = float(x[2]); self.s0 = s
        if self.robot_touch is None and contacts_between(m, d, c.robot_geoms, self.og)[1]: self.robot_touch = float(d.time)
        if contacts_between(m, d, self.tg, self.og)[1]: self.tool_touch = True
        v = np.zeros(6); mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.ob, v, 0)
        up = float(d.xmat[self.ob].reshape(3, 3)[2, 2]); sp = float(np.linalg.norm(v[3:])); self.last = (s, sp, float(x[2]) - self.z0, up)
        ok = s <= self.params["s_max"] and self.s0 - s >= self.params["pull_min"] and sp <= 0.02 and abs(x[2] - self.z0) <= 0.01 and up >= 0.95
        if ok:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        why = []; h = self.params.get("hold_s", 0.5); cur = (float(d.time) - self.since) if self.since is not None else 0.0
        s, sp, dz, up = self.last
        if self.robot_touch is not None: why.append(f"the robot touched the object at t={self.robot_touch:.3f} (only the tool may)")
        if not self.tool_touch: why.append("the tool never touched the object")
        if s > self.params["s_max"]: why.append(f"object ended {s:.3f} m out along the reach axis (need <= {self.params['s_max']:.3f}: inside reach)")
        if self.s0 - s < self.params["pull_min"]: why.append(f"object pulled {self.s0 - s:.3f} m toward the base (need >= {self.params['pull_min']:.3f})")
        if abs(dz) > 0.01 or up < 0.95: why.append(f"object left its surface or tipped (dz {dz:+.3f}, up {up:.3f})")
        if cur < h: why.append(f"object at rest in reach {cur:.2f} s at the end (need {h}; speed {sp:.3f})")
        return not why, dict(pulled_m=_r(self.s0 - s), end_s=_r(s), s_max=_r(self.params["s_max"]), robot_touch_t=_r(self.robot_touch, 3), tool_touched=self.tool_touch, held_s=_r(cur, 3)), why


class ClutterPicked(Goal):
    """extract:object:clutter: the object is lifted >= lift above its start and held there (touching only the robot) for the last
    hold_s; no robot geom ever touches any neighbour, and every neighbour ends within disp_tol of its start, upright. A do-nothing
    never lifts; a grasp across the narrow gaps lands the fingers on a neighbour; shoving the neighbours aside fails."""
    effect = "extract:object:clutter"

    def reset(self): self.ob = None; self.since = None; self.touch = None; self.N = None; self.z0 = None; self.last = None

    def monitor(self, m, d):
        c = self.ctx
        if self.ob is None:
            self.ob, self.og = _geoms_of(m, self.params["obj"]); self.N = [_geoms_of(m, n) for n in self.params["neighbours"]]
            self.n0 = [np.array(d.xpos[b]) for b, _ in self.N]; self.z0 = float(d.xpos[self.ob][2])
        for b, gs in self.N:
            if self.touch is None and contacts_between(m, d, c.robot_geoms, gs)[1]: self.touch = (float(d.time), m.body(b).name)
        _, n_rob = contacts_between(m, d, c.robot_geoms, self.og); _, n_all = contacts_between(m, d, set(range(m.ngeom)) - c.robot_geoms - self.og, self.og)
        dz = float(d.xpos[self.ob][2]) - self.z0; self.last = dz
        if dz >= self.params["lift"] and n_rob and not n_all:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        why = []; h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0
        disp = [float(np.linalg.norm(np.array(d.xpos[b]) - p0)) for (b, _), p0 in zip(self.N, self.n0)]
        ups = [float(d.xmat[b].reshape(3, 3)[2, 2]) for b, _ in self.N]
        if cur < h: why.append(f"object held {cur:.2f} s at >= {self.params['lift']} m lift, in the hand only (need {h}; lift {self.last:.3f})")
        if self.touch is not None: why.append(f"the robot touched neighbour {self.touch[1]} at t={self.touch[0]:.3f}")
        if max(disp) > self.params["disp_tol"] or min(ups) < 0.99: why.append(f"a neighbour moved {max(disp):.4f} m (tol {self.params['disp_tol']}) / tilted (up {min(ups):.3f})")
        return not why, dict(held_s=_r(cur, 3), lift_m=_r(self.last), max_neighbour_disp_m=_r(max(disp)), neighbour_touch=self.touch[1] if self.touch else None), why


class ShelfPlaced(Goal):
    """relocate:object:enclosure: for the last hold_s the object rests inside the cubby (every corner of its bounding box at least
    `inset` behind the front plane and inside the side walls, floor and ceiling, in the cubby frame: centre, u, v, front / back
    along u, half_w along v, z_floor..z_ceil), at rest, upright, and untouched by the robot. A do-nothing leaves it on its start
    ridge; a top-down place meets the ceiling and never gets it inside."""
    effect = "relocate:object:enclosure"

    def reset(self): self.ob = None; self.since = None; self.last = None

    def monitor(self, m, d):
        c = self.ctx; mj = __import__("mujoco")
        if self.ob is None: self.ob, self.og = _geoms_of(m, self.params["obj"])
        C = np.asarray(self.params["centre"], float); u = np.r_[self.params["u"], 0.0]; v = np.r_[self.params["v"], 0.0]
        S8 = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float); P = []
        for g in self.og:
            R = d.geom_xmat[g].reshape(3, 3); P.append(d.geom_xpos[g] + (m.geom_aabb[g][:3] + S8 * m.geom_aabb[g][3:]) @ R.T)
        P = np.vstack(P) - C; su = P @ u; sv = P @ v; z = P[:, 2] + C[2]; e = self.params["inset"]
        inside = su.min() >= self.params["front"] + e and su.max() <= self.params["back"] and np.abs(sv).max() <= self.params["half_w"] and \
            z.min() >= self.params["z_floor"] - 0.003 and z.max() <= self.params["z_ceil"]
        vel = np.zeros(6); mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.ob, vel, 0)
        up = float(d.xmat[self.ob].reshape(3, 3)[2, 2]); touch = contacts_between(m, d, c.robot_geoms, self.og)[1] > 0; sp = float(np.linalg.norm(vel[3:]))
        self.last = (bool(inside), float(su.min()), sp, up, touch)
        if inside and sp <= 0.02 and up >= 0.98 and not touch:
            if self.since is None: self.since = float(d.time)
        else: self.since = None

    def evaluate(self, m, d, trace):
        why = []; h = self.params.get("hold_s", 1.0); cur = (float(d.time) - self.since) if self.since is not None else 0.0
        ins, smin, sp, up, touch = self.last
        if cur < h: why.append(f"object resting inside the cubby, released, {cur:.2f} s at the end (need {h}; inside {ins}, rear-most face {smin:+.3f} m vs front {self.params['front']:+.3f}, speed {sp:.3f}, up {up:.3f}, robot contact {touch})")
        return not why, dict(held_s=_r(cur, 3), inside=ins, face_s=_r(smin), up=_r(up)), why
