"""Generic skills, sixth set: mobile manipulators with a holonomic (planar-joint) base. The effector chain of such a body includes
the base joints, so IK over the whole chain places the base and the arm together (whole-body IK); 'held-base' skills solve with the
arm joints only and servo the base at its start pose.

  reach_while_moving   reach a target beyond the arm's reach (the base must move)          relocate:effector:mobile
  mm_reach             reach a target with the base held still against the arm's reaction relocate:effector (mobile_manip)
  mm_pick_place        pick and place within reach, base held                             relocate:object (mobile_manip)
  deliver              pick nearby, carry across the floor, place far away                transfer:object:mobile
  fetch                go to a far object, pick it, bring it back next to the start        relocate:object:mobile
  mm_press_button      press a spring button beyond the arm's reach                        actuate:button (mobile_manip)
Wheeled (non-holonomic) mobile manipulators need a drive-then-act sequence (LIMITATIONS MOB-02)."""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import Plan
from movement_law.construct import ik as IK
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, PlanRunner, _probe_manip, _cube_scene, _grasp_z, GRASP_DEFAULTS, _mj

MM = frozenset({"arm", "mobile_base", "planar_base"}); MMG = frozenset({"arm", "grasp", "mobile_base", "planar_base"})


def _split(mp, body):
    """chain indices of the base (planar) joints and of the arm joints."""
    mj = _mj(); pj = {mj.mj_name2id(mp.m, mj.mjtObj.mjOBJ_JOINT, n) for n in body.planar_joints}
    base = [i for i, j in enumerate(mp.joints) if j in pj]; arm = [i for i, j in enumerate(mp.joints) if j not in pj]
    if not base: raise RuntimeError("effector chain has no planar base joints (the base is not part of the chain)")
    return base, arm


def _solve(mp, q, xyz, sub=None, down=True):
    """IK over the whole chain (sub=None) or over the chain indices `sub` only (the rest held at q)."""
    if sub is None: return mp.solve_robust(q, np.asarray(xyz, float), down=down)
    m = mp.m; q0 = np.array(mp.qref)
    for j, v in zip(mp.joints, q): q0[m.jnt_qposadr[j]] = v
    ids = [mp.joints[i] for i in sub]
    qs, ep, ea = IK.solve(m, q0, ids, mp.point, np.asarray(xyz, float), axis=mp.axis if down else None, axis_target=(0, 0, -1) if down else None, iters=400)
    out = np.array(q, float); out[sub] = qs; return out, ep, ea


def _plan(mp, d, wps, sub=None):
    q = mp.chain_q(d); plan = Plan(q, grip0="open"); worst = 0.0
    for dur, xyz, grip, lab in wps:
        if xyz is not None: q, ep, ea = _solve(mp, q, xyz, sub); worst = max(worst, ep)
        plan.add(dur, q, grip, lab)
    return plan, worst


def _base_clearance(mp, d, q, xyz, arm):
    """Distance from point xyz to the nearest collidable geom of the base (every robot body outside the arm's subtree) at chain pose q."""
    from movement_law.spec.derive import subtree
    mj = _mj(); m = mp.m; d2 = mj.MjData(m); d2.qpos[:] = mp.qref
    for j, v in zip(mp.joints, q): d2.qpos[m.jnt_qposadr[j]] = v
    mj.mj_kinematics(m, d2); armb = set(subtree(m, int(m.jnt_bodyid[mp.joints[arm[0]]]))); rob = set(subtree(m, mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, mp.body.root_body)))
    best = np.inf; x = np.asarray(xyz, float)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b not in rob or b in armb or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        R = d2.geom_xmat[g].reshape(3, 3); lc = R.T @ (x - d2.geom_xpos[g]) - m.geom_aabb[g][:3]; hb = m.geom_aabb[g][3:]
        best = min(best, float(np.linalg.norm(np.maximum(np.abs(lc) - hb, 0.0))))
    return best


def _plan_standoff(mp, d, body, wps, objs, need, step=0.03, n_max=40):
    """_plan, except at waypoints over an object (xy within 5 cm of one in `objs`): when the whole-body solution puts the base's own
    geoms within `need` of the object (the IK knows nothing of the base footprint), keep the base where it is and solve the arm
    alone; failing that, back the base off along object -> base in `step`s and solve the arm alone from there. Plans whose
    whole-body solutions already clear the object are identical to _plan's."""
    base, arm = _split(mp, body); ax = _planar_axes_chain(mp, body)
    q = mp.chain_q(d); plan = Plan(q, grip0="open"); worst = 0.0; fixes = 0
    for dur, xyz, grip, lab in wps:
        if xyz is not None:
            qw, ep, ea = _solve(mp, q, xyz, None)
            o = next((np.asarray(c, float) for c in objs if np.linalg.norm(np.asarray(xyz[:2]) - np.asarray(c[:2])) < 0.05), None)
            if o is not None and _base_clearance(mp, d, qw, o, arm) < need:
                qa, ea2, _ = _solve(mp, q, xyz, arm)
                if ea2 <= 2e-3 and _base_clearance(mp, d, qa, o, arm) >= need: qw, ep = qa, ea2
                else:
                    qb = np.array(qw, float)
                    for _ in range(n_max):
                        bxy = np.array([qb[ax["x"][0]] * ax["x"][1], qb[ax["y"][0]] * ax["y"][1]]); dv = bxy - o[:2]; dv = dv / max(np.linalg.norm(dv), 1e-9)
                        qb[ax["x"][0]] += ax["x"][1] * step * dv[0]; qb[ax["y"][0]] += ax["y"][1] * step * dv[1]
                        qa, ea2, _ = _solve(mp, qb, xyz, arm)
                        if ea2 <= 2e-3 and _base_clearance(mp, d, qa, o, arm) >= need: break
                    qw, ep = qa, ea2
                fixes += 1
            q = qw; worst = max(worst, ep)
        plan.add(dur, q, grip, lab)
    return plan, worst, fixes


def _planar_axes_chain(mp, body):
    """chain indices (and world signs) of the base's x / y slide joints (assumes the slides are world-aligned at q = 0)."""
    mj = _mj(); m = mp.m; out = {}
    for n in body.planar_joints:
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n); a = np.asarray(m.jnt_axis[j], float)
        if int(m.jnt_type[j]) != int(mj.mjtJoint.mjJNT_SLIDE) or j not in mp.joints: continue
        c = mp.joints.index(j)
        if abs(a[0]) > 0.9: out["x"] = (c, float(np.sign(a[0])))
        elif abs(a[1]) > 0.9: out["y"] = (c, float(np.sign(a[1])))
    if "x" not in out or "y" not in out: raise RuntimeError("planar base needs world-aligned x and y slides for the standoff")
    return out


def _frame(mp, d):
    """base position (floor), heading unit vector and arm reach length at the start."""
    from movement_law.goals.more import _yaw
    mj = _mj(); root = mj.mj_name2id(mp.m, mj.mjtObj.mjOBJ_BODY, mp.body.root_body)
    y = _yaw(d, root); u = np.array([np.cos(y), np.sin(y)]); return np.array(d.xpos[root][:2]), u, np.array([-u[1], u[0]]), mp.reach_length(d)


def _arm_reach(mp, d, arm):
    """reach of the arm joints alone: summed link lengths from the first arm joint's anchor to the effector point."""
    anchors = [d.xanchor[mp.joints[i]] for i in arm] + [mp.point_pos(d)]
    return float(sum(np.linalg.norm(anchors[i + 1] - anchors[i]) for i in range(len(anchors) - 1)))


def _ep(body, scene, plan, goal, rng, p, dt, objects=(), info=None, extra=0.6):
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + extra, objects=objects, info=info or {})



def build_reach_while_moving(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    mp, m, d = _probe_manip(body, lambda: Scene(body)); base, arm = _split(mp, body); b, u, n, L = _frame(mp, d); La = _arm_reach(mp, d, arm)
    tgt_xy = b + u * (p["dist_frac"] * La + 0.3) + n * p["lateral"] + p["_dxy"]; target = np.r_[tgt_xy, p["height"]]
    q_arm, ep_arm, _ = _solve(mp, mp.chain_q(d), target, sub=arm, down=False)
    if ep_arm < 0.02: raise RuntimeError("target is within the arm's own reach; the skill needs one beyond it")
    q, ep, _ = _solve(mp, mp.chain_q(d), target, down=False)
    if ep > 2e-3: raise RuntimeError(f"whole-body IK misses the target by {ep:.3f} m")
    plan = Plan(mp.chain_q(d)).add(p["move_s"], q, None, "whole-body reach")
    goal = G.AllOf(G.EffectorAt(target=target, tol=p["tol"], v_tol=0.05), G.BaseMoved(min_dist=p["min_base"]), G.NoForbiddenContact())
    return _ep(body, lambda: Scene(body), plan, goal, rng, p, dt, info=dict(target=target.tolist(), arm_only_miss_m=ep_arm), extra=p["settle_s"])


register(Skill("reach_while_moving", "relocate:effector:mobile", "none", MM, build_reach_while_moving,
               "bring the effector to a target beyond the arm's own reach by moving the base and the arm together (whole-body IK)", "reaching across a room, shelf picking",
               defaults=dict(dist_frac=1.2, lateral=0.2, height=0.3, move_s=3.0, settle_s=1.0, tol=0.01, min_base=0.1, offset_m=0.03, noise_rad=0.01),
               perturbations=("nominal", "offset", "init_noise"), ranges=dict(dist_frac=(1.1, 1.6), lateral=(-0.4, 0.4), height=(0.15, 0.45))))


def build_mm_reach(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    mp, m, d = _probe_manip(body, lambda: Scene(body)); base, arm = _split(mp, body); b, u, n, L = _frame(mp, d); La = _arm_reach(mp, d, arm)
    p0 = mp.point_pos(d); target = None
    for off in ((0.25, 0.25, -0.2), (0.25, -0.25, -0.2), (0.3, 0.0, 0.1), (0.0, 0.3, 0.0)):
        t = p0 + p["frac"] * La * (off[0] * np.r_[u, 0] + off[1] * np.r_[n, 0] + np.array([0, 0, off[2]]))
        q, ep, _ = _solve(mp, mp.chain_q(d), t, sub=arm, down=False)
        if ep < 1e-3: target = t; break
    if target is None: raise RuntimeError("no arm-only reachable target found")
    target = target + np.r_[p["_dxy"], 0.0]; q, ep, _ = _solve(mp, mp.chain_q(d), target, sub=arm, down=False)
    plan = Plan(mp.chain_q(d)).add(p["move_s"], q, None, "reach (base held)")
    goal = G.AllOf(G.EffectorAt(target=target, tol=p["tol"], v_tol=0.05), G.BaseHeld(tol=p["base_tol"], yaw_tol=p["yaw_tol"]), G.NoForbiddenContact())
    return _ep(body, lambda: Scene(body), plan, goal, rng, p, dt, info=dict(target=target.tolist()), extra=p["settle_s"])


register(Skill("mm_reach", "relocate:effector", "none", MM, build_mm_reach,
               "reach a target with the arm while the mobile base holds its pose against the arm's reaction (drift <= base_tol)", "manipulating from a parked mobile base",
               defaults=dict(frac=1.0, move_s=1.5, settle_s=1.0, tol=0.01, base_tol=0.01, yaw_tol=0.02, offset_m=0.01, noise_rad=0.01),
               perturbations=("nominal", "offset", "init_noise"), ranges=dict(frac=(0.6, 1.0), move_s=(1.0, 2.0))))


def _pp(src, zg, dst, zp, clear, transfer_s=1.2):
    return [(1.0, (src[0], src[1], zg + clear), "open", "pre-grasp"), (0.8, (src[0], src[1], zg), "open", "descend"), (0.6, None, "close", "close"),
            (0.8, (src[0], src[1], zg + clear), "close", "lift"), (transfer_s, (dst[0], dst[1], zp + clear), "close", "transfer"),
            (0.8, (dst[0], dst[1], zp), "close", "set down"), (0.5, None, "open", "release"), (0.6, (dst[0], dst[1], zp + clear), "open", "retreat")]


def build_mm_pick_place(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, [])); base, arm = _split(mp0, body); b, u, n, L = _frame(mp0, d0); La = _arm_reach(mp0, d0, arm)
    zg0 = _grasp_z(mp0, h); arm0 = np.array(d0.xanchor[mp0.joints[arm[0]]][:2]); src = dst = None
    for rf in (0.5, 0.45, 0.55, 0.6, 0.4):
        for a1, a2 in ((0.5, -0.5), (0.7, -0.7), (0.3, -0.3)):
            c1 = arm0 + rf * La * (np.cos(a1) * u + np.sin(a1) * n); c2 = arm0 + rf * La * (np.cos(a2) * u + np.sin(a2) * n); ok = True
            for c in (c1, c2):
                for z in (zg0, zg0 + p["clear"]):
                    _, ep, ea = _solve(mp0, mp0.chain_q(d0), np.r_[c, z], sub=arm)
                    if ep > 2e-3 or ea > 2e-2: ok = False
            if ok: src, dst = c1, c2; break
        if src is not None: break
    if src is None: raise RuntimeError("no arm-only reachable pick and place spots")
    obj = src + p["_dxy"]; scene = _cube_scene(body, [("cube", (obj[0], obj[1], h), h, p["mass"] * p["_mass_scale"])])
    mp1, m1, d1 = _probe_manip(body, scene); zg = _grasp_z(mp1, h)
    plan, worst = _plan(mp1, d1, _pp(src, zg, dst, zg + p["place_dz"], p["clear"]), sub=arm)
    goal = G.AllOf(G.ObjectAt(obj="cube", target=(dst[0], dst[1], h), tol=p["tol"]), G.BaseHeld(tol=p["base_tol"], yaw_tol=p["yaw_tol"]))
    return _ep(body, scene, plan, goal, rng, p, dt, objects=("cube",), info=dict(src=src.tolist(), dst=dst.tolist(), ik_err=worst), extra=0.8)


register(Skill("mm_pick_place", "relocate:object", "grasp", MMG, build_mm_pick_place,
               "pick an object and place it on a target with the arm while the mobile base holds its pose (drift <= base_tol)", "tabletop work from a parked mobile manipulator",
               defaults=dict(GRASP_DEFAULTS, base_tol=0.01, yaw_tol=0.02), perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(half=(0.015, 0.025), mass=(0.03, 0.15))))


def build_deliver(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, [])); base, arm = _split(mp0, body); b, u, n, L = _frame(mp0, d0); La = _arm_reach(mp0, d0, arm)
    arm0 = np.array(d0.xanchor[mp0.joints[arm[0]]][:2]); src = arm0 + 0.5 * La * u + p["_dxy"]
    dst = b + u * p["distance"] + n * p["lateral"]
    scene = _cube_scene(body, [("cube", (src[0], src[1], h), h, p["mass"] * p["_mass_scale"])])
    mp1, m1, d1 = _probe_manip(body, scene); zg = _grasp_z(mp1, h)
    plan, worst, fixes = _plan_standoff(mp1, d1, body, _pp(src, zg, dst, zg + p["place_dz"], p["clear"], transfer_s=p["carry_s"]),
                                        [(src[0], src[1], h), (dst[0], dst[1], h)], need=1.5 * h + p.get("standoff_margin", 0.02))   # base clear of the cube / target
    if worst > 2e-3: raise RuntimeError(f"whole-body IK misses a waypoint by {worst:.3f} m")
    goal = G.AllOf(G.ObjectAt(obj="cube", target=(dst[0], dst[1], h), tol=p["tol"]), G.BaseMoved(min_dist=0.5 * p["distance"]))
    return _ep(body, scene, plan, goal, rng, p, dt, objects=("cube",), info=dict(src=src.tolist(), dst=dst.tolist(), ik_err=worst, standoff_fixes=fixes), extra=0.8)


register(Skill("deliver", "transfer:object:mobile", "grasp", MMG, build_deliver,
               "pick an object next to the robot, carry it `distance` m across the floor and set it down on a target", "delivery, tidying rooms, restocking",
               defaults=dict(GRASP_DEFAULTS, distance=1.2, lateral=0.3, carry_s=4.0), perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(distance=(0.8, 1.6), lateral=(-0.5, 0.5), mass=(0.03, 0.12))))


def build_fetch(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]
    mp0, m0, d0 = _probe_manip(body, _cube_scene(body, [])); base, arm = _split(mp0, body); b, u, n, L = _frame(mp0, d0); La = _arm_reach(mp0, d0, arm)
    arm0 = np.array(d0.xanchor[mp0.joints[arm[0]]][:2])
    src = b + u * p["distance"] + n * p["lateral"] + p["_dxy"]; home = arm0 + 0.5 * La * (np.cos(0.6) * u + np.sin(0.6) * n)
    scene = _cube_scene(body, [("cube", (src[0], src[1], h), h, p["mass"] * p["_mass_scale"])])
    mp1, m1, d1 = _probe_manip(body, scene); zg = _grasp_z(mp1, h)
    wps = [(p["go_s"], (src[0], src[1], zg + p["clear"]), "open", "go to the object")] + _pp(src, zg, home, zg + p["place_dz"], p["clear"], transfer_s=p["go_s"])[1:]
    plan, worst, fixes = _plan_standoff(mp1, d1, body, wps, [(src[0], src[1], h), (home[0], home[1], h)], need=1.5 * h + p["standoff_margin"])
    if worst > 2e-3: raise RuntimeError(f"whole-body IK misses a waypoint by {worst:.3f} m")
    goal = G.AllOf(G.ObjectAt(obj="cube", target=(home[0], home[1], h), tol=p["tol"]))
    return _ep(body, scene, plan, goal, rng, p, dt, objects=("cube",), info=dict(src=src.tolist(), home=home.tolist(), ik_err=worst, standoff_fixes=fixes), extra=0.8)


register(Skill("fetch", "relocate:object:mobile", "grasp", MMG, build_fetch,
               "go to an object `distance` m away, pick it and bring it back to a spot next to the start", "fetching items for a person, retrieving tools",
               defaults=dict(GRASP_DEFAULTS, distance=1.2, lateral=-0.3, go_s=4.0, standoff_margin=0.02), perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(distance=(0.8, 1.6), lateral=(-0.5, 0.5), mass=(0.03, 0.12))))


def build_mm_press_button(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); bh = p["button_half"]; trav = p["travel"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body)); base, arm = _split(mp0, body); b, u, n, L = _frame(mp0, d0)
    xy = b + u * p["distance"] + n * p["lateral"] + p["_dxy"]; zc = 0.02 + trav + bh[2]; top = zc + bh[2]
    scene = lambda: Scene(body).add_slider("button", (xy[0], xy[1], zc), bh, axis=(0, 0, -1), damping=p["damping"], travel=trav, mass=0.02, stiffness=p["stiffness"], lo=-0.002)
    mp1, m1, d1 = _probe_manip(body, scene); zt = top + mp1.tip
    wps = [(p["go_s"], (xy[0], xy[1], zt + 0.05), "close", "go above the button"), (0.6, (xy[0], xy[1], zt + 0.002), "close", "approach"),
           (p["press_s"], (xy[0], xy[1], zt - p["push"]), "close", "press"), (0.3, None, "close", "dwell"), (0.6, (xy[0], xy[1], zt + 0.05), "close", "release")]
    plan, worst, fixes = _plan_standoff(mp1, d1, body, wps, [(xy[0], xy[1], zc)], need=1.5 * max(bh[0], bh[1]) + p.get("standoff_margin", 0.02))
    if worst > 2e-3: raise RuntimeError(f"whole-body IK misses a waypoint by {worst:.3f} m")
    goal = G.AllOf(G.ButtonPressed(joint="button_slide", depth=p["depth"], release_tol=p["release_tol"]), G.BaseMoved(min_dist=0.3 * p["distance"]), G.NoForbiddenContact())
    return _ep(body, scene, plan, goal, rng, p, dt, objects=("button",), info=dict(button=xy.tolist(), ik_err=worst, standoff_fixes=fixes), extra=0.6)


register(Skill("mm_press_button", "actuate:button", "press", MM, build_mm_press_button,
               "move the base to a spring button `distance` m away and press it through >= depth of its travel, then let go", "lift call buttons, door openers, machine panels",
               defaults=dict(distance=1.2, lateral=0.2, button_half=(0.015, 0.015, 0.01), travel=0.012, depth=0.006, push=0.009, stiffness=300.0, damping=0.5, press_s=0.5,
                             release_tol=0.002, go_s=3.5, offset_m=0.02, noise_rad=0.01), perturbations=("nominal", "offset", "init_noise"),
               ranges=dict(distance=(0.9, 1.6), lateral=(-0.4, 0.4))))
