"""Second batch of body-derived skills: one definition per (effect, contact mode), instantiated on every capable body.

arm (stable_base): topple, slide_rail, wipe, trace_path · legged stance: crouch, body_tilt · aerial: yaw_turn, waypoints ·
wheeled: turn_in_place, drive_path, push_with_base. Declared constants live in each skill's defaults (part of its version)."""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import Plan, minjerk, minjerk_d
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, _key_id, _robot_bodies, _mj, _floor_z, push_spot, path_surface


# ------------------------------------------------------------------ arm: topple a tall box by pushing near its top
def build_topple(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, hz = p["half_xy"], p["half_z"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zp = 2 * hz * p["push_frac"]
    zr = max(zp, 0.004 + mp0.tip) + 0.003
    # MOB-01: the floor first (bodies that reach it are unchanged), else the lowest table on which the push path is reachable
    def path(xy, u, z0_): b_ = xy - u * (hx + 0.04); t_ = xy + u * (hx + p["through"]); return [(*b_, z0_ + zr + 0.08), (*b_, z0_ + zr), (*t_, z0_ + zr)]
    reach = (-(hx + 0.04), hx + 2 * hz + 0.02, hx + 0.03)                  # table under the box and the footprint it falls onto
    z0, spot = push_spot(mp0, d0, zr, path=path, surface=reach, radii=(0.45, 0.5, 0.4, 0.55), angles=(0.0, 0.3, -0.3))
    if spot is None: raise RuntimeError("no reachable topple spot")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); obj = spot + p["_dxy"]
    scene = lambda: path_surface(Scene(body), z0, spot + u * reach[0], spot + u * reach[1], reach[2]).add_box(
        "box", (obj[0], obj[1], z0 + hz), (hx, hx, hz), mass=p["mass"] * p["_mass_scale"], friction=(0.9, 0.02, 0.001))
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + zr
    behind = spot - u * (hx + 0.04); thru = spot + u * (hx + p["through"])
    wps = [(1.2, (*behind, zc + 0.08), "close", "above"), (0.8, (*behind, zc), "close", "lower"), (1.2, (*thru, zc), "close", "push"),
           (0.8, (*(thru - u * 0.1), zc + 0.12), "close", "withdraw")]
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.Toppled(obj="box", angle_deg=p["angle_deg"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 1.0, objects=("box",), info=dict(spot=spot.tolist(), ik_err=worst))


register(Skill("topple", "reorient:object", "push", frozenset({"arm", "stable_base"}), build_topple,
               "tip a tall box over by pushing near its top; it ends lying on its side, at rest", "knocking over, reorienting objects too heavy to lift",
               defaults=dict(half_xy=0.02, half_z=0.05, mass=0.1, push_frac=0.8, through=0.06, angle_deg=60, offset_m=0.005, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass")))


# ------------------------------------------------------------------ arm: slide a block along a rail (constrained translation)
def build_slide(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zrel = max(h, 0.004 + mp0.tip) + 0.002
    path = lambda xy, u, z0: [(*(xy - u * (h + 0.04)), z0 + zrel), (*(xy - u * (h + 0.04)), z0 + zrel + 0.1), (*(xy + u * (p["distance"] - h + 0.01)), z0 + zrel), (*(xy + u * (p["distance"] - h + 0.01)), z0 + zrel + 0.1)]
    z0, spot = push_spot(mp0, d0, h + 0.03, path=path, surface=(0.0, p["distance"] + 0.02, h + 0.02 + p.get("offset_m", 0.005)), radii=(0.42, 0.47, 0.37), angles=(0.0, 0.3, -0.3))
    if spot is None: raise RuntimeError("no reachable rail spot")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); obj = spot + p["_dxy"]
    def scene():
        sc = Scene(body)
        path_surface(sc, z0, spot, spot + u * (p["distance"] + 0.02), h + 0.02 + p.get("offset_m", 0.005))
        return sc.add_slider("slider", (obj[0], obj[1], z0 + h + 0.001), h, axis=(u[0], u[1], 0.0), damping=p["damping"] * p["_mass_scale"], travel=0.2)
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + max(h, 0.004 + mp1.tip) + 0.002
    behind = spot - u * (h + 0.04); end = spot + u * (p["distance"] - h + 0.01)
    wps = [(1.2, (*behind, zc + 0.1), "close", "above"), (0.8, (*behind, zc), "close", "lower"), (0.6, (*behind, zc), "close", "dwell"), (2.0, (*end, zc), "close", "push"), (0.3, (*end, zc + 0.03), "close", "unload"), (0.4, (*end, zc + 0.1), "close", "lift"),
           (0.6, (*(end - u * 0.05), zc + 0.1), "close", "withdraw")]                                              # lift clear first (see build_push)
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.AllOf(G.JointTranslated(joint="slider_slide", distance=p["distance"] - p["tol"]), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.6, objects=("slider",), info=dict(spot=spot.tolist(), axis=u.tolist(), ik_err=worst, surface_z=z0))


register(Skill("slide_rail", "constrained_translation", "push", frozenset({"arm", "stable_base"}), build_slide,
               "push a block along its rail by at least distance - tol", "closing drawers, sliding doors and latches",
               defaults=dict(half=0.025, damping=2.0, distance=0.08, tol=0.015, offset_m=0.005, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass")))


# ------------------------------------------------------------------ arm: wipe a fixed pad (force while sliding)
def build_wipe(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); ph, hz = p["pad_half"], p["pad_hz"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    from .library import work_surface
    kw = dict(radii=(0.5, 0.45, 0.55), angles=(0.0, 0.3, -0.3)); z0 = work_surface(mp0, d0, 2 * hz + 0.004 + mp0.tip, **kw)
    spot = mp0.find_spot(d0, z0 + 2 * hz + 0.004 + mp0.tip, **kw)
    if spot is None: raise RuntimeError("no reachable wipe spot")
    pad = spot + p["_dxy"]; b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); t = np.array([-u[1], u[0]]); hzp = hz + z0 / 2
    yaw = float(np.arctan2(u[1], u[0])); quat = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    scene = lambda: Scene(body).add_wall("pad", (pad[0], pad[1], hzp), (min(ph, p.get("pad_half_u", 0.04)), ph, hzp), quat=quat)   # narrow radially: clear of legs/base
    mp1, m1, d1 = _probe_manip(body, scene)
    zt = z0 + 2 * hz + mp1.tip; q_t, _, _ = mp1.solve_robust(mp1.chain_q(d1), np.array([spot[0], spot[1], zt]))
    dep = mp1.press_depth(d1, q_t, 2.0 * p["f_min"], p["depth"]); a = spot - t * p["stroke"] / 2; c = spot + t * p["stroke"] / 2
    wps = [(1.2, (*a, zt + 0.06), "close", "above"), (0.8, (*a, zt + 0.004), "close", "approach"), (0.5, (*a, zt - dep), "close", "press"),
           (p["stroke_s"], (*c, zt - dep), "close", "wipe"), (0.6, (*c, zt - dep), "close", "finish"), (0.6, (*c, zt + 0.06), "close", "lift")]  # finish: friction-lagged servos catch up
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.SlidingForce(target="pad", f_min=p["f_min"], f_max=p["f_max"], min_travel=p["min_travel"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.4, info=dict(spot=spot.tolist(), ik_err=worst))


register(Skill("wipe", "sustained_force:sliding", "sliding", frozenset({"arm", "stable_base"}), build_wipe,
               "press on a fixed pad and slide along it, keeping the force in range over min_travel", "wiping, polishing, sanding, smoothing",
               defaults=dict(pad_half=0.07, pad_hz=0.02, depth=0.008, stroke=0.09, stroke_s=2.0, f_min=1.0, f_max=200.0, min_travel=0.05, offset_m=0.005, noise_rad=0.01),
               perturbations=("nominal", "offset", "init_noise")))


# ------------------------------------------------------------------ arm: trace a path (effector visits waypoints in order)
def build_trace(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng)
    mp, m, d = _probe_manip(body, lambda: Scene(body))
    L = mp.reach_length(d); h = p["side_frac"] * L / 2
    c0 = mp.point_pos(d); q = mp.chain_q(d); wps = None
    for dz in (-0.1, -0.05, 0.0, 0.05):                     # a square in a horizontal plane near the start pose, inside the envelope
        c = c0 + np.array([0.0, 0.0, dz * L]) + np.r_[p["_dxy"], 0.0]
        cand = [c + np.array(o) for o in ((h, h, 0), (h, -h, 0), (-h, -h, 0), (-h, h, 0), (h, h, 0))]
        qq = q; plan = Plan(q); ok = True
        for w in cand:
            qq, err, _ = mp.solve(qq, w, down=False)
            if err > 1e-3: ok = False; break
            plan.add(p["seg_s"], qq, None, "corner")
        if ok: wps = cand; break
    if wps is None: raise RuntimeError("no reachable square near the start pose")
    goal = G.AllOf(G.EffectorVisited(waypoints=[w.tolist() for w in wps], tol=p["tol"]), G.NoForbiddenContact())
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.5, info=dict(waypoints=[w.tolist() for w in wps], side_m=2 * h))


register(Skill("trace_path", "relocate:effector_path", "none", frozenset({"effector", "stable_base"}), build_trace,
               "move the effector through the corners of a horizontal square (side = side_frac x reach), in order", "scanning, dispensing, inspection sweeps",
               defaults=dict(side_frac=0.15, seg_s=0.8, tol=0.01, offset_m=0.01, noise_rad=0.01), perturbations=("nominal", "offset", "init_noise")))


# ------------------------------------------------------------------ legged: posture changes on a fixed stance
from movement_law.construct.stance import leg_joints as _leg_joints, posture_q as _posture_q   # noqa: E402  (moved to construct)


def _posture_episode(body, p, dt, seed, pert, kind):
    from movement_law.construct.stance import Stance
    from movement_law.sim import apply_push
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0)
    # settle first: the keyframe may not be exactly in equilibrium; plan from the settled stance
    st0 = Stance(body, m0, d0, compliance=p["compliance"])
    for _ in range(int(0.5 / m0.opt.timestep)): st0(m0, d0); mj.mj_step(m0, d0)
    q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body); z0 = float(d0.subtree_com[root][2])
    dz = -p["drop_frac"] * z0 if kind == "crouch" else 0.0; pitch = p.get("pitch", 0.0) if kind == "tilt" else 0.0
    roll = p.get("roll", 0.0) if kind == "roll" else 0.0; yaw = p.get("yaw", 0.0) if kind == "yaw" else 0.0

    def auto(key, cap, floor, what):
        """body-derived amplitude: 80% of the largest value (<= cap) the legs can hold with the feet fixed (bisection)."""
        f = lambda v: _posture_q(body, m0, q_set, **{key: v})[1] <= 5e-3
        lo_, hi_ = 0.0, cap
        if f(hi_): return cap
        for _ in range(6):
            mid = 0.5 * (lo_ + hi_)
            if f(mid): lo_ = mid
            else: hi_ = mid
        if lo_ < floor: raise RuntimeError(f"legs cannot {what} with the feet fixed (max feasible {lo_:.3f})")
        return 0.8 * lo_
    if pitch == "auto": pitch = auto("pitch", 0.15, 0.02, "pitch the body")
    if roll == "auto": roll = auto("roll", 0.15, 0.02, "roll the body")
    if yaw == "auto": yaw = auto("yaw", 0.25, 0.03, "yaw the body")
    if kind == "rise":
        rf = p.get("rise_frac", "auto")
        dz = auto("dz", 0.08 * z0, 0.005, "raise the body") if rf == "auto" else rf * z0
    q_goal, worst = _posture_q(body, m0, q_set, dz=dz, pitch=pitch, roll=roll, yaw=yaw)
    if worst > 5e-3: raise RuntimeError(f"feet cannot hold their positions in the target posture (IK error {worst:.4f} m; pitch={pitch}, dz={dz:.3f})")
    R0 = d0.xmat[mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.attitude_body)].reshape(3, 3); pitch0 = float(np.arcsin(np.clip(-R0[2, 0], -1, 1))); roll0 = float(np.arctan2(R0[2, 1], R0[2, 2]))
    events = ()
    if p["_push"]:
        W = float(sum(m0.body_mass[b] for b in _robot_bodies(m0, body))) * float(-m0.opt.gravity[2]); ang = float(rng.uniform(0, 2 * np.pi))
        F = p["push_frac"] * W * np.array([np.cos(ang), np.sin(ang), 0.0]); rid = [None]
        def ev(m, d):
            if rid[0] is None: rid[0] = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
            apply_push(m, d, rid[0], F, p["t_move"] + p["move_s"] + 0.3, 0.1)
        events = (ev,)
    def ctl(m, d):
        st = Stance(body, m, d, compliance=p["compliance"]); qa = st.qadr; q_from = np.array(d.qpos[qa]); q_to = q_goal[qa]
        c_from = np.array(d.subtree_com[root][:2])
        def f(m_, d_):
            s = np.clip((d_.time - p["t_move"]) / p["move_s"], 0.0, 1.0); st.q_des = q_from + (q_to - q_from) * minjerk(s)
            if st.Jb is not None: st.com_ref = c_from + (c_goal - c_from) * minjerk(s)      # balance about the planned COM
            st(m_, d_)
        return f
    dg = mj.MjData(m0); dg.qpos[:] = q_goal; mj.mj_forward(m0, dg); c_goal = np.array(dg.subtree_com[root][:2])
    z_t = None
    if kind == "crouch":                          # target = the COM height of the planned posture (legs fold: the COM drops less than the base)
        dg = mj.MjData(m0); dg.qpos[:] = q_goal; mj.mj_forward(m0, dg); z_t = float(dg.subtree_com[root][2])
    yaw0 = float(np.arctan2(R0[1, 0], R0[0, 0]))
    if kind == "rise":
        z_t = float(dg.subtree_com[root][2])
    goal = G.BasePosture(z_target=z_t, pitch=pitch0 + pitch, roll=roll0 + roll, yaw=(yaw0 + yaw) if kind == "yaw" else None,
                         tol=p["tol"], att_tol=p["att_tol"], hold_s=p["hold_s"])   # relative to the settled stance
    init = make_init(body, rng, p["_noise"])
    def init_settled(m, d):
        init(m, d)
    return Episode(lambda: Scene(body).compile(dt), init_settled, Lazy(ctl), goal, p["t_move"] + p["move_s"] + p["hold_s"] + p["settle_s"], events=events,
                   info=dict(dz=dz, com_z_target=z_t, pitch=pitch, roll=roll, yaw=yaw, pitch0=pitch0, roll0=roll0, ik_err=worst, com_z0=z0))


register(Skill("crouch", "support:posture", "stance", frozenset({"legged", "statically_stable_stance"}), lambda b, p, dt, s, pe: _posture_episode(b, p, dt, s, pe, "crouch"),
               "lower the base by drop_frac of its standing COM height with every foot in place and hold the planned posture's COM height", "ducking under obstacles, lowering a payload, stable low stance",
               defaults=dict(drop_frac=0.15, t_move=0.5, move_s=1.5, hold_s=1.0, settle_s=1.0, tol=0.015, att_tol=0.05, compliance=0.15, push_frac=0.2, noise_rad=0.01),
               perturbations=("nominal", "push", "init_noise")))
register(Skill("stand_tall", "support:posture:rise", "stance", frozenset({"legged", "statically_stable_stance"}), lambda b, p, dt, s, pe: _posture_episode(b, p, dt, s, pe, "rise"),
               "raise the base (rise_frac of the COM height, or 80% of what the legs can reach) with every foot in place, and hold the planned COM height",
               "seeing over obstacles, raising a payload, clearing rough ground",
               defaults=dict(rise_frac="auto", drop_frac=0.0, t_move=0.5, move_s=1.5, hold_s=1.0, settle_s=1.0, tol=0.015, att_tol=0.05, compliance=0.15, push_frac=0.2, noise_rad=0.01),
               perturbations=("nominal", "push", "init_noise")))
register(Skill("body_roll", "reorient:base:roll", "stance", frozenset({"legged", "statically_stable_stance"}), lambda b, p, dt, s, pe: _posture_episode(b, p, dt, s, pe, "roll"),
               "roll the body by `roll` rad (auto: 80% of what the legs can hold) with every foot in place, and hold it", "leaning sideways, side-mounted sensors, uneven loads",
               defaults=dict(roll="auto", drop_frac=0.0, t_move=0.5, move_s=1.5, hold_s=1.0, settle_s=1.0, tol=1.0, att_tol=0.03, compliance=0.15, push_frac=0.2, noise_rad=0.01),
               perturbations=("nominal", "push", "init_noise")))
register(Skill("body_yaw", "reorient:base:yaw", "stance", frozenset({"legged", "statically_stable_stance"}), lambda b, p, dt, s, pe: _posture_episode(b, p, dt, s, pe, "yaw"),
               "yaw the body by `yaw` rad (auto: 80% of what the legs can hold) with every foot in place, and hold it", "looking around without stepping, aiming a body-mounted tool",
               defaults=dict(yaw="auto", drop_frac=0.0, t_move=0.5, move_s=1.5, hold_s=1.0, settle_s=1.0, tol=1.0, att_tol=0.03, compliance=0.15, push_frac=0.2, noise_rad=0.01),
               perturbations=("nominal", "push", "init_noise")))
register(Skill("body_tilt", "reorient:base", "stance", frozenset({"legged", "statically_stable_stance"}), lambda b, p, dt, s, pe: _posture_episode(b, p, dt, s, pe, "tilt"),
               "pitch the body by `pitch` rad with every foot in place, and hold it", "looking up/down with a body-mounted sensor, leaning to reach",
               defaults=dict(pitch="auto", t_move=0.5, move_s=1.5, hold_s=1.0, settle_s=1.0, tol=1.0, att_tol=0.03, compliance=0.15, push_frac=0.2, noise_rad=0.01),
               perturbations=("nominal", "push", "init_noise")))


# ------------------------------------------------------------------ aerial: yaw in place, waypoint circuit
def _aerial_base(body, p, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    start = np.array(d0.subtree_com[root]); hover = start + np.array([0, 0, p["height"]]) + np.r_[p["_dxy"], 0.0]
    R = d0.xmat[root].reshape(3, 3); yaw0 = float(np.arctan2(R[1, 0], R[0, 0]))
    return rng, p, start, hover, yaw0


def build_yaw_turn(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert)
    T1, Ty = 2.5, p["turn_s"]
    target = lambda t: (start + (hover - start) * minjerk(min(t / 2.0, 1.0)), (hover - start) * (minjerk_d(min(t / 2.0, 1.0), 2.0) if t < 2.0 else 0))
    yaw = lambda t: yaw0 + p["angle"] * minjerk(float(np.clip((t - T1) / Ty, 0, 1)))
    goal = G.BaseYaw(angle=p["angle"], tol=p["tol"], max_drift=p["max_drift"], center=hover.tolist(), v_end=0.1)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target, yaw=yaw)), goal,
                   T1 + Ty + p["settle_s"], info=dict(hover=hover.tolist()))


register(Skill("yaw_turn", "reorient:base", "thrust", frozenset({"aerial"}), build_yaw_turn,
               "take off, then turn the heading by `angle` while holding position", "pointing a camera or sensor, aligning before transit",
               defaults=dict(height=1.0, angle=np.pi / 2, turn_s=3.0, settle_s=2.0, tol=0.05, max_drift=0.1, offset_m=0.1), perturbations=("nominal", "offset")))


def build_waypoints(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert)
    s = p["side"]; wps = [hover + np.array(o) for o in ((s, 0, 0), (s, s, 0.3), (0, s, 0), (0, 0, 0))]
    seg = p["seg_s"]; pts = [hover] + wps
    def target(t):
        if t < 2.0: return start + (hover - start) * minjerk(t / 2.0), (hover - start) * minjerk_d(t / 2.0, 2.0)
        k = int((t - 2.0) // seg)
        if k >= len(wps): return pts[-1], np.zeros(3)
        u = (t - 2.0 - k * seg) / seg; a, b = pts[k], pts[k + 1]
        return a + (b - a) * minjerk(u), (b - a) * minjerk_d(u, seg)
    goal = G.BaseVisited(waypoints=[w.tolist() for w in wps], tol=p["tol"], v_end=0.1)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target)), goal,
                   2.0 + seg * len(wps) + p["settle_s"], info=dict(waypoints=[w.tolist() for w in wps]))


register(Skill("waypoints", "relocate:base_path", "thrust", frozenset({"aerial"}), build_waypoints,
               "fly a closed circuit through 4 waypoints in order and stop at the last", "patrol, survey, inspection routes",
               defaults=dict(height=1.0, side=1.0, seg_s=2.5, settle_s=1.5, tol=0.1, offset_m=0.1), perturbations=("nominal", "offset")))


# ------------------------------------------------------------------ wheeled: turn in place, drive a path, push with the chassis
def _wheeled_base(body, p, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    R = d0.xmat[root].reshape(3, 3)
    return rng, p, m0, d0, root, np.array(d0.subtree_com[root]), float(np.arctan2(R[1, 0], R[0, 0]))


def build_turn_in_place(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import DiffDrive
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert)
    tgt = yaw0 + p["angle"]
    def ctl(m, d):
        dd = DiffDrive(body, m, d); wmax = p["frac"] * dd.vmax / max(abs(w["y"]) for w in dd.wheels)
        def f(m_, d_):
            _, yaw = dd.pose(d_); e = float((tgt - yaw + np.pi) % (2 * np.pi) - np.pi)
            dd.command(m_, d_, 0.0, float(np.clip(p["k_w"] * e, -wmax, wmax)) if abs(e) > p["stop_tol"] else 0.0)
        return f
    goal = G.BaseYaw(angle=p["angle"], tol=p["tol"], max_drift=p["max_drift"], v_end=0.05, up_min=0.85)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"], info=dict(yaw0=yaw0))


register(Skill("turn_in_place", "reorient:base", "rolling", frozenset({"wheeled"}), build_turn_in_place,
               "rotate the base by `angle` on the spot (counter-rotating wheels) and stop", "re-heading in tight spaces, docking alignment",
               defaults=dict(angle=np.pi / 2, k_w=3.0, frac=0.5, stop_tol=0.01, tol=0.05, max_drift=0.05, horizon_s=6.0), perturbations=("nominal",)))


def build_drive_path(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import GoTo
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert)
    s = p["side"]; c, sn = np.cos(yaw0), np.sin(yaw0); Rz = np.array([[c, -sn], [sn, c]])
    wps = [start[:2] + Rz @ np.array(o) + p["_dxy"] for o in ((s, 0), (s, s), (0, s), (0, 0))]
    def ctl(m, d):
        st = dict(k=0, g=GoTo(body, m, d, wps[0], tol=p["stop_tol"]))
        def f(m_, d_):
            pxy = np.array(d_.subtree_com[root][:2])
            if st["k"] < len(wps) - 1 and np.linalg.norm(pxy - wps[st["k"]]) < p["switch_tol"]:
                st["k"] += 1; st["g"] = GoTo(body, m_, d_, wps[st["k"]], tol=p["stop_tol"])
            st["g"](m_, d_)
        return f
    goal = G.BaseVisited(waypoints=[w.tolist() for w in wps], tol=p["tol"], v_end=0.05, up_min=0.85)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"], info=dict(waypoints=[w.tolist() for w in wps]))


register(Skill("drive_path", "relocate:base_path", "rolling", frozenset({"wheeled"}), build_drive_path,
               "drive a square circuit through 4 floor waypoints in order and stop at the last", "patrol routes, coverage, delivery rounds",
               defaults=dict(side=0.8, switch_tol=0.06, stop_tol=0.02, tol=0.08, horizon_s=24.0, offset_m=0.1), perturbations=("nominal", "offset")))


def build_push_with_base(body, p, dt, seed, pert):
    from movement_law.construct.wheeled import GoTo
    rng, p, m0, d0, root, start, yaw0 = _wheeled_base(body, p, seed, pert)
    mj = _mj(); h = p["half"]; fwd = np.array([np.cos(yaw0), np.sin(yaw0)])
    # front extent of the chassis along its heading, from the robot's collidable geoms (bounding boxes)
    ext = 0.0; signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    for g in body.robot_geoms(m0):
        if m0.geom_contype[g] == 0 and m0.geom_conaffinity[g] == 0: continue
        cc = np.asarray(m0.geom_aabb[g][:3]); hh = np.asarray(m0.geom_aabb[g][3:]); R = d0.geom_xmat[g].reshape(3, 3)
        P = d0.geom_xpos[g] + (cc + signs * hh) @ R.T; ext = max(ext, float(np.max((P[:, :2] - start[:2]) @ fwd)))
    box0 = start[:2] + fwd * (ext + h + p["gap"]) + p["_dxy"]; target = box0 + fwd * p["distance"]
    stop_at = target - fwd * (ext + h + 0.005)
    zf = _floor_z(m0, body)                                          # the scene's floor need not be at z = 0
    scene = lambda: Scene(body).add_box("box", (box0[0], box0[1], zf + h), h, mass=p["mass"] * p["_mass_scale"], friction=(0.5, 0.02, 0.001))
    def ctl(m, d): return GoTo(body, m, d, stop_at, tol=p["stop_tol"], frac=p["frac"])
    goal = G.ObjectAt(obj="box", target=(target[0], target[1], zf + h), tol=p["tol"], released=False)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, 0.0), Lazy(ctl), goal, p["horizon_s"], objects=("box",),
                   info=dict(box0=box0.tolist(), target=target.tolist(), front_extent=ext))


register(Skill("push_with_base", "relocate:object", "base_push", frozenset({"wheeled"}), build_push_with_base,
               "push a box across the floor with the chassis to a target point", "moving carts, bins and obstacles without an arm",
               defaults=dict(half=0.06, mass=0.3, gap=0.08, distance=0.5, stop_tol=0.01, frac=0.3, tol=0.06, horizon_s=10.0, offset_m=0.02, mass_frac=0.3),
               perturbations=("nominal", "offset", "mass")))
