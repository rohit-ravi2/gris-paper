"""The generic, body-derived skills (one definition per effect x contact mode, instantiated on every capable body).

Declared skill constants (object sizes, tolerances, push sizes, durations) are part of each skill's version: changing any of
them makes a new skill version, never a silent edit. Nothing here is fitted to a body."""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import Plan
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip


def _mj():
    import mujoco
    return mujoco


# ------------------------------------------------------------------ shared episode pieces
def _key_id(m, body):
    if body.keyframe:
        k = body.key_id(m)                                    # name or "#i"
        if k >= 0: return k
    return 0 if m.nkey > 0 else -1


def make_init(body, rng, noise=0.0, joints_only_robot=True):
    def init(m, d):
        mj = _mj(); k = _key_id(m, body)
        if k >= 0: mj.mj_resetDataKeyframe(m, d, k)
        if noise > 0:
            for j in range(m.njnt):
                if int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)) and int(m.jnt_bodyid[j]) in _robot_bodies(m, body):
                    a = int(m.jnt_qposadr[j]); lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.inf, np.inf)
                    d.qpos[a] = float(np.clip(d.qpos[a] + rng.normal(0, noise), lo, hi))
        mj.mj_forward(m, d)
    return init


def _robot_bodies(m, body):
    from movement_law.spec.derive import subtree, body_id
    return subtree(m, body_id(m, body.root_body))


def perturb(params, perturbation, rng):
    """Apply a named perturbation to the skill parameters (magnitudes are skill constants in params)."""
    p = dict(params); p["_noise"] = 0.0; p["_dxy"] = np.zeros(2); p["_mass_scale"] = 1.0; p["_push"] = None
    if perturbation == "offset": p["_dxy"] = rng.uniform(-1, 1, 2) * p.get("offset_m", 0.015)
    elif perturbation == "init_noise": p["_noise"] = p.get("noise_rad", 0.01)
    elif perturbation == "mass": p["_mass_scale"] = float(rng.choice([1 - p.get("mass_frac", 0.3), 1 + p.get("mass_frac", 0.3)]))
    elif perturbation == "push": p["_push"] = True
    elif perturbation != "nominal": raise ValueError(f"unknown perturbation {perturbation}")
    return p


class PlanRunner:
    def __init__(self, mp, plan, t0=0.0):
        self.mp = mp; self.plan = plan; self.t0 = t0

    def __call__(self, m, d):
        q, qd, g, _ = self.plan.at(d.time - self.t0)
        self.mp.servo.command(m, d, self.mp.to_servo(q), self.mp.to_servo(qd))
        if self.mp.fingers: self.mp.grip(d, g or "open")


def _probe_manip(body, scene_fn, effector=None):
    """A Manip on a scratch compile of the scene (spots and IK are planned before the rollout, from the model only)."""
    mj = _mj(); sc = scene_fn(); m = sc.compile(); d = mj.MjData(m); k = _key_id(m, body)
    if k >= 0: mj.mj_resetDataKeyframe(m, d, k)
    mj.mj_forward(m, d)
    return Manip(body, m, d, effector), m, d


def _probe_contact(body, scene_fn):
    """_probe_manip for skills that plan a height against a surface they must TOUCH: the tip extent is the effector's exact
    support along the approach axis (Manip.tip_extent_exact), not the bounding-box bound. The bound is fine as a clearance (grasp
    heights) but, as a contact height, it leaves the tool short of the surface by the box's excess over the real geometry."""
    mp, m, d = _probe_manip(body, scene_fn); mp.tip = _closed_tip(mp, m, d)
    return mp, m, d


def _closed_tip(mp, m, d):
    """Exact tip extent with the fingers at the CLOSE command (every _probe_contact skill touches with a closed effector). A
    multi-finger hand curls its fingers back when it closes (G1 Dex3: the closed fist is shorter than the keyframe hand), so a
    contact height planned from the keyframe fingers stops above the surface. Finger joints are set to their position-servo
    targets (clipped to range) on a scratch copy; bodies without position-servo fingers keep the keyframe extent."""
    mj = _mj(); dd = mj.MjData(m); dd.qpos[:] = d.qpos; moved = False
    for a, v in mp.close_cmd.items():
        if int(m.actuator_trntype[a]) != int(mj.mjtTrn.mjTRN_JOINT) or abs(float(m.actuator_biasprm[a][1])) < 1e-12: continue
        j = int(m.actuator_trnid[a][0]); q = float(v)
        if m.jnt_limited[j]: q = float(np.clip(q, m.jnt_range[j][0], m.jnt_range[j][1]))
        dd.qpos[m.jnt_qposadr[j]] = q; moved = True
    if not moved: return mp.tip_extent_exact(m, d)
    mj.mj_kinematics(m, dd); return min(mp.tip_extent_exact(m, d), mp.tip_extent_exact(m, dd))   # only ever shorter: of 19
    # arm bodies probed 2026-11-27 only G1 Dex3 (0.137 -> 0.070) and G1 Inspire (0.217 -> 0.134) shorten; google_robot LENGTHENS
    # (0.011 -> 0.032) and keeps its certified keyframe extent (noted in G1_APPLICABILITY_20261127.md); the rest are identical.


class _SelfCheck:
    """Kinematic self-collision check of chain configurations on a scratch copy of the probe state: robot-robot contacts that
    were not present at the start and are not finger-on-finger (inside the effector subtree) count as collisions."""
    def __init__(self, mp, d):
        from movement_law.spec.derive import subtree
        mj = _mj(); self.mp = mp; self.m = mp.m; self.d = mj.MjData(self.m); self.d.qpos[:] = d.qpos; mj.mj_forward(self.m, self.d)
        self.rb = set(_robot_bodies(self.m, mp.body)); self.eff = set(subtree(self.m, mp.eb)); self.base0 = self._pairs()

    def _pairs(self):
        out = set(); m = self.m
        for i in range(self.d.ncon):
            c = self.d.contact[i]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if b1 in self.rb and b2 in self.rb and not (b1 in self.eff and b2 in self.eff) and float(c.dist) < 0: out.add((min(b1, b2), max(b1, b2)))
        return out

    def hits(self, q):
        mj = _mj()
        for j, v in zip(self.mp.joints, q): self.d.qpos[self.m.jnt_qposadr[j]] = v
        mj.mj_forward(self.m, self.d); return bool(self._pairs() - self.base0)

    def segment_hits(self, qa, qb, n=12):
        return any(self.hits(qa + (qb - qa) * k / n) for k in range(1, n + 1))

    def point(self, q):
        mj = _mj()
        for j, v in zip(self.mp.joints, q): self.d.qpos[self.m.jnt_qposadr[j]] = v
        mj.mj_forward(self.m, self.d); return self.mp.point_pos(self.d)


def _detours(mp, chk, q_prev, xyz, dur):
    """Collision-free alternatives for a colliding segment q_prev -> IK(xyz), tried in order: a straight Cartesian line (warm-started
    IK at 8 steps), a via-point lifted over the target, a via-point retracted toward the base at the start height. Each returns
    [(dur, q)] or None."""
    p0 = chk.point(q_prev); xyz = np.asarray(xyz, float); b = mp.base_xy(chk.d)
    def chain(points, durs):
        q = q_prev; out = []; prev = q_prev
        for pt, dd in zip(points, durs):
            q, ep, ea = mp.solve_robust(q, pt, down=True)
            if ep > 5e-3 or chk.segment_hits(prev, q, 8): return None
            out.append((dd, q)); prev = q
        return out
    line = [p0 + (xyz - p0) * k / 8 for k in range(1, 9)]
    up = np.array([xyz[0], xyz[1], max(p0[2], xyz[2]) + 0.1])
    back = np.r_[b + 0.35 * (xyz[:2] - b), p0[2]]
    for pts, ds in ((line, [dur / 8] * 8), ([up, xyz], [dur * 0.6, dur * 0.6]), ([back, up, xyz], [dur * 0.5] * 3)):
        r = chain(pts, ds)
        if r is not None: return r
    return None


def _ik_plan(mp, d, waypoints):
    """waypoints [(dur, xyz, grip, label)] -> Plan of chain joint targets (top-down approach), each solved from the previous.
    A segment whose joint-space sweep would make the robot hit itself is replaced by a collision-free detour when one is found
    (plans that are already collision-free are unchanged)."""
    q = mp.chain_q(d); plan = Plan(q, grip0="open"); worst = 0.0; chk = None
    for wp in waypoints:
        dur, xyz, grip, lab = wp[:4]; kw = wp[4] if len(wp) > 4 else {}      # optional 5th: orientation (approach=, grip_dir=)
        if xyz is None: plan.add(dur, q, grip, lab); continue
        qn, ep, ea = mp.solve_robust(q, np.asarray(xyz, float), **kw); worst = max(worst, ep if not kw or ea <= 2e-2 else max(ep, 1.0))
        if chk is None: chk = _SelfCheck(mp, d)
        if not kw and chk.segment_hits(q, qn):
            det = _detours(mp, chk, q, xyz, dur)
            if det is not None:
                for k, (dd, qq) in enumerate(det): plan.add(dd, qq, grip, f"{lab} (detour {k + 1}/{len(det)})")
                q = det[-1][1]; continue
        q = qn; plan.add(dur, q, grip, lab)
    return plan, worst


# ------------------------------------------------------------------ reach (relocate the effector)
def build_reach(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    scene = lambda: Scene(body)
    mp0, m0, d0 = _probe_manip(body, scene)
    p0 = mp0.point_pos(d0); L = mp0.reach_length(d0)
    if p.get("target") is not None: target = np.asarray(p["target"], float)
    else:
        target = None
        for off in ((0.25, 0.25, -0.2), (0.25, -0.25, -0.2), (-0.2, 0.3, 0.0), (0.3, 0.0, 0.1), (0.0, 0.3, 0.0)):
            t = p0 + p.get("frac", 1.0) * L * np.array(off)
            q, ep, _ = mp0.solve(mp0.chain_q(d0), t, down=False)
            if ep < 1e-3: target = t; break
        if target is None: raise RuntimeError("no reachable reach target found from the derived envelope")
    target = target + np.r_[p["_dxy"], 0.0]
    q_goal, ep, _ = mp0.solve(mp0.chain_q(d0), target, down=False)
    plan = Plan(mp0.chain_q(d0)).add(p.get("move_s", 1.5), q_goal, None, "reach")
    def ctl(m, d):
        mp = Manip(body, m, d); return PlanRunner(mp, plan)
    goal = G.AllOf(G.EffectorAt(target=target, tol=p.get("tol", 0.01), v_tol=p.get("v_tol", 0.05)), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, plan.duration + p.get("settle_s", 1.0),
                   info=dict(target=target.tolist(), ik_err=ep))


register(Skill("reach", "relocate:effector", "none", frozenset({"effector", "stable_base"}), build_reach,
               "move the end effector to a point in the workspace and hold it there", "pointing, pre-grasp positioning, inspection poses",
               defaults=dict(tol=0.01, v_tol=0.05, move_s=1.5, settle_s=1.0, frac=1.0, offset_m=0.02, noise_rad=0.01),
               perturbations=("nominal", "offset", "init_noise")))


# ------------------------------------------------------------------ pick-place / lift-hold / stack (grasp)
_SURF = {}
SURFACE_STEP, SURFACE_MAX = 0.05, 1.2


def work_surface(mp, d, z_rel, **spot_kw):
    """MOB-01. Height z0 of the work surface for top-down tasks: 0.0 (the floor) when a top-down spot at z_rel above it is
    reachable, else the lowest pedestal height (steps of SURFACE_STEP up to SURFACE_MAX) where one is. Derived from the body's IK
    envelope, never declared; bodies that reach the floor are unchanged. 0.0 when no height works (the builder then refuses)."""
    key = (mp.body.name, mp.ename, round(float(z_rel), 5), repr(sorted(spot_kw.items())))
    if key not in _SURF:
        z0 = 0.0
        for k in range(int(round(SURFACE_MAX / SURFACE_STEP)) + 1):
            if mp.find_spot(d, k * SURFACE_STEP + z_rel, **spot_kw) is not None: z0 = k * SURFACE_STEP; break
        _SURF[key] = float(z0)
    return _SURF[key]


WIDE_SPOTS = dict(radii=(0.45, 0.5, 0.4, 0.55, 0.35, 0.6, 0.3), angles=(0.0, 0.35, -0.35, 0.7, -0.7))


def path_surface(sc, z0, a, b, margin, name="ped0"):
    """Smallest axis-aligned static table (top at z0) under the segment a -> b plus `margin` around it; nothing when z0 == 0."""
    if z0 > 0:
        import numpy as _np
        a = _np.asarray(a, float)[:2]; b = _np.asarray(b, float)[:2]; lo = _np.minimum(a, b) - margin; hi = _np.maximum(a, b) + margin
        c = (lo + hi) / 2; sc.add_table(name, (c[0], c[1], 0.0), top=z0, half=tuple((hi - lo) / 2))
    return sc


def _surface_clear(mp, d, a, b, margin, z0, gap=0.02):
    """True when the path_surface table under a -> b (+margin) keeps `gap` from every robot geom below its top (legs, wheels)."""
    m = mp.m; lo = np.minimum(a, b) - margin - gap; hi = np.maximum(a, b) + margin + gap
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == 0 or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        R = d.geom_xmat[g].reshape(3, 3); ab = m.geom_aabb[g]                   # local-frame AABB (center, half) -> world AABB
        c = d.geom_xpos[g] + R @ ab[:3]; r = np.abs(R) @ ab[3:]
        if c[2] - r[2] > z0 + gap: continue
        if np.all(c[:2] + r[:2] >= lo) and np.all(c[:2] - r[:2] <= hi): return False
    return True


def push_spot(mp, d, z_rel, path=None, surface=None, **spot_kw):
    """(z0, spot) for push-type tasks. The floor with the skill's own search grid first (bodies that reach the floor are unchanged);
    else the lowest work surface (MOB-01 pedestal rule, steps of SURFACE_STEP) on the wider grid WIDE_SPOTS where every point of the
    push path is reachable top-down: path(spot, u, z0) -> [(x, y, z), ...] (u = radial push direction). (0.0, None) if none."""
    spot = mp.find_spot(d, z_rel, **spot_kw)
    if spot is not None: return 0.0, spot
    L = mp.reach_length(d); b = mp.base_xy(d); qc = mp.chain_q(d)
    for k in range(1, int(round(SURFACE_MAX / SURFACE_STEP)) + 1):
        z0 = k * SURFACE_STEP
        for rf in WIDE_SPOTS["radii"]:
            for an in WIDE_SPOTS["angles"]:
                u = np.array([np.cos(an), np.sin(an)]); xy = b + rf * L * u
                pts = [(xy[0], xy[1], z0 + z_rel)] + (list(path(xy, u, z0)) if path else [(xy[0], xy[1], z0 + z_rel + 0.12)])
                if surface is not None:
                    a_off, b_off, margin = surface
                    if not _surface_clear(mp, d, xy + u * a_off, xy + u * b_off, margin, z0): continue
                if all(_reach_ok(mp, qc, pt) for pt in pts): return z0, xy
    return 0.0, None


def _reach_ok(mp, qc, pt, tol_p=2e-3, tol_a=2e-2, **kw):
    q, ep, ea = mp.solve(qc, np.array(pt, float), **kw); return ep <= tol_p and ea <= tol_a

def add_pedestals(sc, z0, spots, half=0.07, prefix="ped"):
    """Static pedestals with their tops at z0 under each spot (nothing when z0 == 0: the floor is the surface)."""
    if z0 > 0:
        for i, xy in enumerate(spots):
            if xy is not None: sc.add_table(f"{prefix}{i}", (xy[0], xy[1], 0.0), top=z0, half=(half, half))
    return sc


def _cube_scene(body, cubes, z0=0.0, spots=(), ped_half=0.07):
    def f():
        sc = Scene(body)
        add_pedestals(sc, z0, spots, ped_half)
        for n, pos, half, mass in cubes: sc.add_box(n, pos, half, mass=mass, friction=(1.2, 0.02, 0.001))
        return sc
    return f


def _grasp_z(mp, z_center, floor_clear=0.004):
    """Working-point height for a top-down grasp of an object centred at z_center: as low as the fingers allow."""
    return max(z_center, floor_clear + mp.tip)


def _find_frame(mp, d, vec, check, z0s=(0.0,), radii=(0.45, 0.5, 0.4, 0.55, 0.35, 0.6, 0.3), angles=(0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4), phis=(0.0, np.pi / 2, np.pi, -np.pi / 2)):
    """Demo start/target (task-frame displacement `vec`): place the layout rigidly (rotated by phi about the start) so that check(start_xy, target_xy, z0) holds
    (every grasp / push point reachable top-down). Distances and relative geometry are preserved; absolute demo positions carry no meaning for another body.
    Returns (z0, start_xy, target_xy) or None."""
    vec = np.asarray(vec, float); L = mp.reach_length(d); b = mp.base_xy(d)
    for z0 in z0s:
        for rf in radii:
            for an in angles:
                s = b + rf * L * np.array([np.cos(an), np.sin(an)])
                for phi in phis:
                    c, sn = np.cos(phi), np.sin(phi); t = s + np.array([c * vec[0] - sn * vec[1], sn * vec[0] + c * vec[1]])
                    if check(s, t, z0): return z0, s, t
    return None


def build_pick_place(body, p, dt, seed, pert, lift_only=False, stack=False):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p.get("half", 0.02); mass = p.get("mass", 0.05) * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, []))
    z0 = work_surface(mp0, d0, _grasp_z(mp0, h))
    if p.get("start") is not None and p.get("target") is not None and not lift_only and not stack:     # demo start / target poses (task frame): relative layout, placed in the reachable workspace
        vec = np.asarray(p["target"], float)[:2] - np.asarray(p["start"], float)[:2]; qc0 = mp0.chain_q(d0); cl = p.get("clear", 0.10)
        zg0 = _grasp_z(mp0, h); zp0 = _grasp_z(mp0, h) + p.get("place_dz", 0.004)
        ok_pt = lambda xy, zz, z0_: all(_reach_ok(mp0, qc0, np.array([xy[0], xy[1], z0_ + z])) for z in (zz, zz + cl))
        fr = _find_frame(mp0, d0, vec, lambda s, t, z0_: ok_pt(s, zg0, z0_) and ok_pt(t, zp0, z0_), z0s=(z0,))
        if fr is None: raise RuntimeError("no reachable placement of the demo start/target layout")
        _, spot, tgt = fr
    else:
        spot = mp0.find_spot(d0, z0 + _grasp_z(mp0, h))
        if spot is None: raise RuntimeError("no top-down reachable spot for the object")
        tgt = None if lift_only else mp0.find_spot(d0, z0 + _grasp_z(mp0, h + (2 * h if stack else 0)), angles=(0.6, -0.6, 0.9, -0.9, 0.35, -0.35), exclude=spot)
        if not lift_only and tgt is None: raise RuntimeError("no reachable place spot")
    obj_xy = spot + p["_dxy"]
    cubes = [("cube", (obj_xy[0], obj_xy[1], z0 + h), h, mass)]
    if stack: cubes.append(("base_cube", (tgt[0], tgt[1], z0 + h), h, 0.2))
    scene = _cube_scene(body, cubes, z0, (spot, tgt))
    mp1, m1, d1 = _probe_manip(body, scene)
    zg = z0 + _grasp_z(mp1, h); clear = p.get("clear", 0.10)
    wps = [(1.2, (spot[0], spot[1], zg + clear), "open", "pre-grasp"), (0.8, (spot[0], spot[1], zg), "open", "descend"),
           (0.6, None, "close", "close"), (0.8, (spot[0], spot[1], zg + clear), "close", "lift")]
    if lift_only:
        wps.append((p.get("hold_s", 1.0) + 0.6, None, "close", "hold"))
    else:
        zp = z0 + _grasp_z(mp1, h + (2 * h if stack else 0)) + p.get("place_dz", 0.004)
        wps += [(1.2, (tgt[0], tgt[1], zp + clear), "close", "transfer"), (0.8, (tgt[0], tgt[1], zp), "close", "set down"),
                (0.5, None, "open", "release"), (0.6, (tgt[0], tgt[1], zp + clear), "open", "retreat")]
    plan, worst = _ik_plan(mp1, d1, wps)
    def ctl(m, d): return PlanRunner(Manip(body, m, d), plan)
    if lift_only:
        goal = G.ObjectHeld(obj="cube", lift=p.get("lift", 0.05), hold_s=p.get("hold_s", 1.0))
    elif stack:
        goal = G.Stacked(top="cube", bottom="base_cube", dz=2 * h, tol=p.get("tol", 0.02))
    else:
        goal = G.ObjectAt(obj="cube", target=(tgt[0], tgt[1], z0 + h), tol=p.get("tol", 0.03))
    objs = ("cube", "base_cube") if stack else ("cube",)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, plan.duration + p.get("settle_s", 0.8),
                   objects=objs, info=dict(spot=spot.tolist(), target=None if tgt is None else tgt.tolist(), ik_err=worst, tip=mp1.tip, surface_z=z0))


GRASP_DEFAULTS = dict(half=0.02, mass=0.05, clear=0.10, tol=0.03, offset_m=0.01, noise_rad=0.01, mass_frac=0.3, settle_s=0.8, place_dz=0.004)
register(Skill("pick_place", "relocate:object", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_pick_place,
               "pick a cube from the floor, carry it and set it down at another spot (top-down grasp)", "bin picking, tidying, kitting",
               defaults=dict(GRASP_DEFAULTS), perturbations=("nominal", "offset", "init_noise", "mass")))
register(Skill("lift_hold", "contact:grasp", "grasp", frozenset({"arm", "grasp", "stable_base"}), lambda b, p, dt, s, pe: build_pick_place(b, p, dt, s, pe, lift_only=True),
               "grasp a cube, lift it and hold it still in the air", "holding a part for inspection or for another tool",
               defaults=dict(GRASP_DEFAULTS, lift=0.05, hold_s=1.0), perturbations=("nominal", "offset", "init_noise", "mass")))
register(Skill("stack", "join", "grasp", frozenset({"arm", "grasp", "stable_base"}), lambda b, p, dt, s, pe: build_pick_place(b, p, dt, s, pe, stack=True),
               "place a cube on top of another cube", "stacking, assembly by placement",
               defaults=dict(GRASP_DEFAULTS, tol=0.015), perturbations=("nominal", "offset", "init_noise")))


# ------------------------------------------------------------------ push (moved by pushing), press (sustained force), strike (impulse)
def build_push(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p.get("half", 0.025)
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    dist = p.get("distance", 0.08); zrel = max(h, 0.004 + mp0.tip) + 0.002
    path = lambda xy, u, z0: [(*(xy - u * (h + 0.04)), z0 + zrel), (*(xy - u * (h + 0.04)), z0 + zrel + 0.1), (*(xy + u * (dist - h + 0.005)), z0 + zrel), (*(xy + u * (dist - h + 0.005)), z0 + zrel + 0.1)]
    if p.get("start") is not None and p.get("target") is not None:                    # demo start / target (task frame): push along the demo's own displacement
        vec = np.asarray(p["target"], float)[:2] - np.asarray(p["start"], float)[:2]; dist = float(np.linalg.norm(vec)); qc0 = mp0.chain_q(d0); u0 = vec / dist
        def chk(s, t, z0_):
            u_ = (t - s) / dist; pts = [(s[0], s[1], z0_ + zrel)] + list(path(s, u_, z0_))
            if z0_ > 0 and not _surface_clear(mp0, d0, s, t, h + 0.02 + p.get("offset_m", 0.005), z0_): return False
            return all(_reach_ok(mp0, qc0, pt) for pt in pts)
        fr = _find_frame(mp0, d0, vec, chk, z0s=tuple(k * SURFACE_STEP for k in range(int(round(SURFACE_MAX / SURFACE_STEP)) + 1)))
        if fr is None: raise RuntimeError("no reachable placement of the demo start/target layout")
        z0, spot, tgt_xy = fr; u = (tgt_xy - spot) / dist
    else:
        z0, spot = push_spot(mp0, d0, h + 0.03, path=path, surface=(0.0, dist, h + 0.02 + p.get("offset_m", 0.005)), radii=(0.45, 0.5, 0.4), angles=(0.0,))
        if spot is None: raise RuntimeError("no reachable push spot")
        b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b)                    # push radially outward
    obj = spot + p["_dxy"]; dist = p.get("distance", 0.08) if p.get("start") is None else dist
    def scene():
        sc = Scene(body)
        path_surface(sc, z0, spot, spot + u * dist, h + 0.02 + p.get("offset_m", 0.005))                          # surface under object -> target only
        return sc.add_box("box", (obj[0], obj[1], z0 + h), h, mass=p.get("mass", 0.1) * p["_mass_scale"], friction=(0.5, 0.02, 0.001))
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + max(h, 0.004 + mp1.tip) + 0.002
    behind = spot - u * (h + 0.04); end = spot + u * (dist - h + 0.005)
    wps = [(1.2, (behind[0], behind[1], zc + 0.1), "close", "above"), (0.8, (behind[0], behind[1], zc), "close", "lower"), (0.6, (behind[0], behind[1], zc), "close", "dwell"),   # settle before contact (slow servos lag)
           (2.0, (end[0], end[1], zc), "close", "push"), (0.3, (end[0], end[1], zc + 0.03), "close", "unload"), (0.4, (end[0], end[1], zc + 0.1), "close", "lift"),
           (0.6, (end[0] - u[0] * 0.05, end[1] - u[1] * 0.05, zc + 0.1), "close", "withdraw")]                   # lift clear first: a diagonal withdraw drags a snagged object back
    plan, worst = _ik_plan(mp1, d1, wps)
    def ctl(m, d): return PlanRunner(Manip(body, m, d), plan)
    target = spot + u * dist
    goal = G.ObjectAt(obj="box", target=(target[0], target[1], z0 + h), tol=p.get("tol", 0.03), released=True)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, plan.duration + 0.8, objects=("box",),
                   info=dict(spot=spot.tolist(), target=target.tolist(), ik_err=worst, surface_z=z0))


register(Skill("push_object", "relocate:object", "push", frozenset({"arm", "stable_base"}), build_push,
               "slide a box across the floor by pushing it with the closed effector", "moving objects too big or awkward to grasp",
               defaults=dict(half=0.025, mass=0.1, distance=0.08, tol=0.03, offset_m=0.005, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass")))


def build_press(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); ph = p.get("pad_half", 0.03)
    mp0, m0, d0 = _probe_contact(body, lambda: Scene(body))
    kw = dict(radii=(0.5, 0.45, 0.55), angles=(0.0, 0.3, -0.3)); z0 = work_surface(mp0, d0, 2 * ph + 0.004 + mp0.tip, **kw)
    spot = mp0.find_spot(d0, z0 + 2 * ph + 0.004 + mp0.tip, **kw)
    if spot is None: raise RuntimeError("no reachable press spot")
    pad = spot + p["_dxy"]; hz = ph + z0 / 2                                   # the pad stands on the floor; its top is z0 + 2 ph
    scene = lambda: Scene(body).add_wall("pad", (pad[0], pad[1], hz), (ph, ph, hz))
    mp1, m1, d1 = _probe_contact(body, scene)
    ztouch = z0 + 2 * ph + mp1.tip
    q_t, _, _ = mp1.solve_robust(mp1.chain_q(d1), np.array([spot[0], spot[1], ztouch]))
    depth = mp1.press_depth(d1, q_t, 2.0 * p.get("f_min", 2.0), p.get("depth", 0.01))       # soft servos press deeper (MOB-01)
    wps = [(1.2, (spot[0], spot[1], ztouch + 0.08), "close", "above"), (0.8, (spot[0], spot[1], ztouch + 0.005), "close", "approach"),
           (0.6, (spot[0], spot[1], ztouch - depth), "close", "press"), (p.get("hold_s", 1.0) + 0.6, None, "close", "hold"),
           (0.6, (spot[0], spot[1], ztouch + 0.08), "close", "release")]
    plan, worst = _ik_plan(mp1, d1, wps)
    def ctl(m, d): return PlanRunner(Manip(body, m, d), plan)
    goal = G.SustainedForce(target="pad", f_min=p.get("f_min", 2.0), f_max=p.get("f_max", 200.0), hold_s=p.get("hold_s", 1.0))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, plan.duration + 0.5,
                   info=dict(spot=spot.tolist(), ik_err=worst, depth=depth, surface_z=z0))


register(Skill("press", "sustained_force", "press", frozenset({"arm", "stable_base"}), build_press,
               "press down on a fixed pad with a bounded force and hold it", "pressing buttons, holding parts down, stamping",
               defaults=dict(pad_half=0.03, depth=0.01, f_min=2.0, f_max=200.0, hold_s=1.0, offset_m=0.005, noise_rad=0.01),
               perturbations=("nominal", "offset", "init_noise")))


def build_strike(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); r = p.get("radius", 0.025)
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zr = max(r, 0.004 + mp0.tip) + 0.003
    # MOB-01: the floor first (unchanged for bodies that reach it), else the lowest table on which the swing is reachable; the
    # table runs 0.5 m past the ball so it rolls on it while its speed is measured
    def path(xy, u, z0_): bk = xy - u * (r + 0.10); th = xy + u * 0.06; return [(*bk, z0_ + zr + 0.08), (*bk, z0_ + zr), (*th, z0_ + zr)]
    reach = (-(r + 0.12), 0.5, r + 0.08)
    z0, spot = push_spot(mp0, d0, r + 0.03, path=path, surface=reach, radii=(0.45, 0.5, 0.4), angles=(0.0,))
    if spot is None: raise RuntimeError("no reachable strike spot")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); ball = spot + p["_dxy"]
    scene = lambda: path_surface(Scene(body), z0, spot + u * reach[0], spot + u * reach[1], reach[2]).add_ball(
        "ball", (ball[0], ball[1], z0 + r), r, mass=p.get("mass", 0.03) * p["_mass_scale"], friction=(0.4, 0.005, 0.0001))
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + zr
    back = spot - u * (r + 0.10); thru = spot + u * 0.06
    wps = [(1.2, (back[0], back[1], zc + 0.08), "close", "above"), (0.6, (back[0], back[1], zc), "close", "lower"),
           (p.get("swing_s", 0.25), (thru[0], thru[1], zc), "close", "strike"), (0.6, None, "close", "follow-through")]
    plan, worst = _ik_plan(mp1, d1, wps)
    def ctl(m, d): return PlanRunner(Manip(body, m, d, omega_hz=p.get("servo_hz", 6.0)), plan)
    goal = G.ObjectSpeed(obj="ball", v_min=p.get("v_min", 0.3), direction=(u[0], u[1], 0), cone_deg=p.get("cone_deg", 30))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, plan.duration + 0.5, objects=("ball",),
                   info=dict(spot=spot.tolist(), direction=u.tolist(), ik_err=worst))


register(Skill("strike", "impulse", "strike", frozenset({"arm", "stable_base"}), build_strike,
               "hit a resting ball so it rolls away faster than v_min in the commanded direction", "batting, flicking, knocking objects away",
               defaults=dict(radius=0.025, mass=0.03, v_min=0.3, cone_deg=30, swing_s=0.25, servo_hz=6.0, offset_m=0.005, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass")))


def build_turn(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); L = p.get("length", 0.12)
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    z = 0.06; L_ = p.get("length", 0.12); ang_ = p.get("angle", 0.5); zr = max(z, 0.004 + mp0.tip) + 0.002
    # MOB-01: the floor first, else the lowest post height at which the whole turn path is reachable (the hinge is fixed to the world)
    def tpath(xy, u, z0_):
        yw = float(np.arctan2(u[1], u[0])); tg = np.array([-u[1], u[0]]); st = xy + u * (0.8 * L_) - tg * 0.04
        return [(*st, z0_ + zr + 0.08), (*st, z0_ + zr)] + [(*(xy + 0.8 * L_ * np.array([np.cos(yw + a), np.sin(yw + a)])), z0_ + zr) for a in np.linspace(0.15, ang_ + 0.15, 5)]
    z0, hinge = push_spot(mp0, d0, zr, path=tpath, radii=(0.4, 0.45, 0.35), angles=(-0.3, 0.0))
    if hinge is None: raise RuntimeError("no reachable lever spot")
    z = z0 + z
    hinge = hinge + p["_dxy"]
    b = mp0.base_xy(d0); radial = (hinge - b) / np.linalg.norm(hinge - b); tang = np.array([-radial[1], radial[0]])
    yaw = float(np.arctan2(radial[1], radial[0]))                     # lever points outward along the radial direction
    sc_fn = lambda: add_pedestals(Scene(body), (z0 + 0.03) if z0 > 0 else 0.0, (hinge,), half=0.015, prefix="post").add_lever("lever", (hinge[0], hinge[1], z), length=L, axis=(0, 0, 1), damping=p.get("damping", 0.02))
    def scene_compile(dt_):
        mj = _mj(); s = sc_fn().spec(); bb = s.find_body("lever"); bb.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        m = s.compile(); m.opt.timestep = dt_; return m
    mj = _mj(); m1 = scene_compile(dt); d1 = mj.MjData(m1); k = _key_id(m1, body)
    if k >= 0: mj.mj_resetDataKeyframe(m1, d1, k)
    mj.mj_forward(m1, d1); mp1 = Manip(body, m1, d1)
    zc = z0 + zr; tip = hinge + radial * (0.8 * L)
    ang = p.get("angle", 0.5); start = tip - tang * 0.04
    path = [hinge + 0.8 * L * np.array([np.cos(yaw + a), np.sin(yaw + a)]) + tang * 0.0 for a in np.linspace(0.15, ang + 0.15, 5)]
    wps = [(1.2, (start[0], start[1], zc + 0.08), "close", "above"), (0.6, (start[0], start[1], zc), "close", "lower")]
    wps += [(0.5, (q[0], q[1], zc), "close", "turn") for q in path]
    wps += [(0.6, (path[-1][0], path[-1][1], zc + 0.08), "close", "lift")]
    plan, worst = _ik_plan(mp1, d1, wps)
    def ctl(m, d): return PlanRunner(Manip(body, m, d), plan)
    goal = G.JointRotated(joint="lever_hinge", angle=ang, sense=1)
    return Episode(lambda: scene_compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, plan.duration + 0.5, objects=("lever",),
                   info=dict(hinge=hinge.tolist(), ik_err=worst))


register(Skill("turn_lever", "constrained_rotation", "push", frozenset({"arm", "stable_base"}), build_turn,
               "rotate a lever on a vertical hinge by at least `angle` by pushing its free end along the arc", "valves, switches, doors, knobs",
               defaults=dict(length=0.12, angle=0.5, damping=0.02, offset_m=0.005, noise_rad=0.01), perturbations=("nominal", "offset", "init_noise")))


# ------------------------------------------------------------------ legged: stand under a push (support maintained / absorb momentum)
def build_stand_push(body, p, dt, seed, pert):
    from movement_law.construct.stance import Stance
    from movement_law.sim import apply_push
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    scene = lambda: Scene(body)
    mj = _mj(); m0 = scene().compile(); W = float(sum(m0.body_mass[b] for b in _robot_bodies(m0, body))) * float(-m0.opt.gravity[2])
    frac = p.get("bw_frac", 0.5); dur = p.get("push_s", 0.1); t_push = p.get("t_push", 1.0)
    ang = float(rng.uniform(0, 2 * np.pi)) if pert == "push" else p.get("direction_rad", np.pi / 2)
    F = frac * W * np.array([np.cos(ang), np.sin(ang), 0.0])
    root_id = [None]
    def ev(m, d):
        if root_id[0] is None: root_id[0] = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
        apply_push(m, d, root_id[0], F, t_push, dur)
    def ctl(m, d): return Stance(body, m, d, compliance=p.get("compliance", 0.15))
    goal = G.Upright(up_min=p.get("up_min", 0.85), max_drift=p.get("max_drift", 0.25), v_end=p.get("v_end", 0.1))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, t_push + dur + p.get("recover_s", 2.0),
                   events=(ev,), info=dict(push_N=F.tolist(), body_weight_N=W, push_frac=frac, push_s=dur))


register(Skill("stand_push", "support:maintain", "stance", frozenset({"legged", "statically_stable_stance"}), build_stand_push,
               "keep standing (no fall, no non-foot contact) through a lateral push of bw_frac x body weight for push_s", "disturbance rejection while standing",
               defaults=dict(bw_frac=0.5, push_s=0.1, t_push=1.0, recover_s=2.0, compliance=0.15, up_min=0.85, max_drift=0.25, v_end=0.1, noise_rad=0.01),
               perturbations=("nominal", "push", "init_noise")))


# ------------------------------------------------------------------ aerial: hover, fly_to, land
def _lowest_point(m, d, body):
    """lowest world z of the robot's collidable geoms (bounding-box corners), from the model, not a declared clearance."""
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float); z = np.inf
    for g in body.robot_geoms(m):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        c = np.asarray(m.geom_aabb[g][:3]); h = np.asarray(m.geom_aabb[g][3:]); R = d.geom_xmat[g].reshape(3, 3)
        z = min(z, float(np.min((d.geom_xpos[g] + (c + signs * h) @ R.T)[:, 2])))
    return z if np.isfinite(z) else float(d.subtree_com[0][2])


def _floor_z(m, body):
    mj = _mj(); fg = (body.raw.get("model") or {}).get("floor_geom") if hasattr(body, "raw") else None
    g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, fg) if fg else -1
    return float(m.geom_pos[g][2]) if g >= 0 else 0.0


def _aerial_episode(body, p, dt, seed, pert, kind):
    from movement_law.construct.aerial import AerialController
    from movement_law.sim import apply_push
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    scene = lambda: Scene(body)
    m0 = scene().compile(); d0 = mj.MjData(m0); k0 = _key_id(m0, body)
    if k0 >= 0: mj.mj_resetDataKeyframe(m0, d0, k0)                   # plan from the same initial state the rollout starts in
    mj.mj_forward(m0, d0)
    root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body); start = np.array(d0.subtree_com[root])
    hgt = p.get("height", 1.0); hover = start + np.array([0, 0, hgt]) + np.r_[p["_dxy"], 0.0]
    events = ()
    if kind == "hover":
        T = p.get("hold_s", 2.0) + p.get("t_start", 3.0) + p.get("settle_s", 0.5)    # the gust (2.5-2.7 s) ends before the hold window
        target = lambda t: (start + (hover - start) * min(t / 2.0, 1.0), (hover - start) / 2.0 * (t < 2.0))
        goal = G.Hover(target=hover, tol=p.get("tol", 0.05), hold_s=p.get("hold_s", 2.0), t_start=p.get("t_start", 3.0))
        if p["_push"]:
            mass = float(sum(m0.body_mass[b] for b in _robot_bodies(m0, body))); ang = float(rng.uniform(0, 2 * np.pi))
            F = p.get("gust_frac", 0.3) * mass * 9.81 * np.array([np.cos(ang), np.sin(ang), 0.0]); rid = [None]
            def ev(m, d):
                if rid[0] is None: rid[0] = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
                apply_push(m, d, rid[0], F, 2.5, 0.2)
            events = (ev,)
    elif kind == "fly_to":
        dest = hover + np.array(p.get("offset", (1.0, 0.5, 0.0)))
        Tm = p.get("move_s", 3.0)
        def target(t):
            if t < 2.0: return start + (hover - start) * t / 2.0, (hover - start) / 2.0
            s = min((t - 2.0) / Tm, 1.0); from movement_law.construct.traj import minjerk, minjerk_d
            return hover + (dest - hover) * minjerk(s), (dest - hover) * (minjerk_d(s, Tm) if s < 1 else 0)
        T = 2.0 + Tm + p.get("settle_s", 2.0)
        goal = G.BaseAt(target=dest, tol=p.get("tol", 0.08), v_end=p.get("v_end", 0.1), up_min=0.8)
    else:   # land: take off, hover, descend at a planned touchdown speed, cut thrust at contact
        Td = p.get("descend_s", 3.0); v_td = p.get("v_descend", 0.25)
        ground = start.copy(); ground[2] = start[2] - _lowest_point(m0, d0, body) + _floor_z(m0, body)   # COM height when resting on its lowest geom
        def target(t):
            if t < 2.0: return start + (hover - start) * t / 2.0, (hover - start) / 2.0
            if t < 3.0: return hover, np.zeros(3)
            z = max(ground[2] - 0.05, hover[2] - v_td * (t - 3.0)); return np.array([hover[0], hover[1], z]), np.array([0, 0, -v_td if z > ground[2] - 0.05 else 0])
        T = 3.0 + (hover[2] - ground[2] + 0.05) / v_td + p.get("settle_s", 1.5)
        goal = G.Landed(v_touch=p.get("v_touch", 0.4), air_h=0.5 * p.get("height", 0.8))
    def ctl(m, d):
        c = AerialController(body, m, d, target)
        if kind != "land": return c
        st = dict(down=False)
        def f(m_, d_):
            if not st["down"] and d_.time > 3.0:
                from movement_law.goals.base import contacts_between
                rg = body.robot_geoms(m_); wg = {g for g in range(m_.ngeom) if g not in rg}
                if contacts_between(m_, d_, rg, wg)[1]: st["down"] = True
            if st["down"]: d_.ctrl[:] = 0.0
            else: c(m_, d_)
        return f
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, T, events=events,
                   info=dict(start=start.tolist(), hover=hover.tolist()))


register(Skill("hover", "support:hover", "thrust", frozenset({"aerial"}), lambda b, p, dt, s, pe: _aerial_episode(b, p, dt, s, pe, "hover"),
               "take off and hold a position in the air within tol", "station keeping, inspection, filming",
               defaults=dict(height=1.0, tol=0.05, hold_s=2.0, t_start=3.0, settle_s=0.5, gust_frac=0.3, offset_m=0.1, noise_rad=0.0),
               perturbations=("nominal", "offset", "push")))
register(Skill("fly_to", "relocate:base", "thrust", frozenset({"aerial"}), lambda b, p, dt, s, pe: _aerial_episode(b, p, dt, s, pe, "fly_to"),
               "take off and fly to a point, arriving at rest", "transport, waypoint navigation",
               defaults=dict(height=1.0, offset=(1.0, 0.5, 0.0), move_s=3.0, settle_s=2.0, tol=0.08, v_end=0.1, offset_m=0.1),
               perturbations=("nominal", "offset")))
register(Skill("land", "absorb_momentum", "thrust", frozenset({"aerial"}), lambda b, p, dt, s, pe: _aerial_episode(b, p, dt, s, pe, "land"),
               "take off, hover, then descend and touch down below v_touch, ending upright at rest", "landing, perching on the ground",
               defaults=dict(height=0.8, descend_s=3.0, v_descend=0.25, v_touch=0.4, settle_s=1.5, offset_m=0.1),
               perturbations=("nominal", "offset"), version="2"))


# ------------------------------------------------------------------ wheeled: drive to a point
def build_drive(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import GoTo
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    scene = lambda: Scene(body)
    m0 = scene().compile(); d0 = mj.MjData(m0); mj.mj_forward(m0, d0)
    root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body); start = np.array(d0.subtree_com[root])
    goal_xy = start[:2] + np.array(p.get("offset", (1.0, 0.6))) + p["_dxy"]
    def ctl(m, d): return GoTo(body, m, d, goal_xy, tol=p.get("stop_tol", 0.02))
    goal = G.BaseAt(target=(goal_xy[0], goal_xy[1]), tol=p.get("tol", 0.05), v_end=p.get("v_end", 0.05), up_min=p.get("up_min", 0.85))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p.get("horizon_s", 8.0), info=dict(goal=goal_xy.tolist()))


register(Skill("drive_to", "relocate:base", "rolling", frozenset({"wheeled"}), build_drive,
               "drive the base to a floor point and stop there", "delivery, docking, patrol waypoints",
               defaults=dict(offset=(1.0, 0.6), tol=0.05, v_end=0.05, stop_tol=0.02, horizon_s=8.0, offset_m=0.1), perturbations=("nominal", "offset")))
