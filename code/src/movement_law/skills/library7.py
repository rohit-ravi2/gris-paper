"""Generic skills, seventh set: reduced support and inclines for legged bodies.

  lift_foot       shift the COM into the other feet's support polygon, unload one foot, lift it clear and hold   support:reduced
  step_in_place   lift and replace each foot in turn (COM shifted over the remaining support before each lift)  relocate:foot
  stand_on_slope  stand on an incline with the body level to true vertical (the legs take up the slope)         support:maintain:slope

The incline is modelled by tilting gravity (physically equivalent to standing on a tilted floor with the same friction); the
goal measures attitude against -gravity, so holding the start posture (which stays square to the floor) fails it."""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import minjerk
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .library import perturb, make_init, _key_id, _mj

QUAD = frozenset({"legged", "legs:4", "statically_stable_stance"})


def _settle(body, p):
    from movement_law.construct.stance import Stance
    mj = _mj(); m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0); st0 = Stance(body, m0, d0, compliance=p["compliance"])
    for _ in range(int(0.5 / m0.opt.timestep)): st0(m0, d0); mj.mj_step(m0, d0)
    return m0, d0


def _inside(H, x):
    """signed distance of x inside the convex CCW polygon H (negative outside)."""
    best = np.inf
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]; e = b - a; n = np.array([-e[1], e[0]]) / max(1e-12, np.linalg.norm(e))
        best = min(best, float(n @ (x - a)))
    return best


def _foot_local(body, m0, d0):
    from movement_law.construct.stance import foot_point_local
    return {b: [float(x) for x in foot_point_local(m0, d0, b, g)] for b, g in body.support_feet(m0)}


def _plan_lift(body, m0, q_set, foot, p, root):
    """(q_shift, q_lift, lift_h, margin): the posture that puts the COM inside the other feet's polygon with margin, then the
    posture that also raises `foot` by lift_h, both with the other feet fixed. Raises when the body cannot do it."""
    from movement_law.construct.stance import foot_patches, _hull2, posture_q
    mj = _mj(); d = mj.MjData(m0); d.qpos[:] = q_set; mj.mj_forward(m0, d)
    pat = foot_patches(m0, d, body); rest = [q for f, P in pat.items() if f != foot for q in P]
    H = _hull2(np.array(rest)) if len(rest) >= 3 else None
    if H is None or len(H) < 3: raise RuntimeError("the other feet do not form a support polygon")
    c0 = np.array(d.subtree_com[root][:2]); ct = np.array(H).mean(axis=0)
    # incentre-ish goal: move toward the centroid of the remaining support; the largest feasible fraction (bisection on the leg IK)
    def com_after(q):
        dg = mj.MjData(m0); dg.qpos[:] = q; mj.mj_forward(m0, dg); return np.array(dg.subtree_com[root][:2])
    def plan(frac):
        dxy = (ct - c0) * frac
        for _ in range(3):
            q, err = posture_q(body, m0, q_set, dx=dxy[0], dy=dxy[1], steps=4)
            if err > 5e-3: return None
            dxy = dxy + ((ct - c0) * frac - (com_after(q) - c0))
        return q
    # the smallest shift that puts the COM margin_goal inside the remaining support (min(margin_goal, 60% of the centroid's inset)):
    # a larger shift only spends kinematic range (a biped near its lateral limit loses balance authority)
    # optional (margin_goal set): the smallest shift that puts the COM that far inside (min(margin_goal, 60% of the centroid's inset)).
    # Default: all the way to the centroid (bipeds tip either way in single support today: LIMITATIONS BIP-01).
    f_need = 1.0
    if p.get("margin_goal") is not None:
        goal_in = min(p["margin_goal"], 0.6 * _inside(np.array(H), ct))
        for fr in np.linspace(0.0, 1.0, 101):
            if _inside(np.array(H), c0 + (ct - c0) * fr) >= goal_in: f_need = float(fr); break
    lo_, q_lo = 0.0, None
    q = plan(f_need)
    if q is not None: lo_, q_lo = f_need, q
    if q_lo is None:
        a_, b_ = 0.0, f_need
        for _ in range(6):
            mid = 0.5 * (a_ + b_); q = plan(mid)
            if q is not None: a_, q_lo = mid, q
            else: b_ = mid
        lo_ = a_
    if q_lo is None: raise RuntimeError("legs cannot move the COM toward the remaining support")
    margin = _inside(np.array(H), com_after(q_lo))
    if margin < p["margin"]: raise RuntimeError(f"COM can get only {margin:.4f} m inside the remaining support (need {p['margin']})")
    zc = float(d.subtree_com[root][2]); h = p["lift_frac"] * zc
    while h >= p["lift_min"]:
        q_l, err = posture_q(body, m0, q_lo, foot_offsets={foot: (0.0, 0.0, h)}, steps=4)
        if err <= 5e-3: return q_lo, q_l, h, margin
        h *= 0.6
    raise RuntimeError(f"the leg cannot lift its foot {p['lift_min']} m with the others fixed")


def _schedule_ctl(body, p, segs, root):
    """segs: [(t0, T, q_to, support feet or None, com_to or None)] executed in order with the Stance controller."""
    from movement_law.construct.stance import Stance
    def ctl(m, d):
        mj = _mj(); st = Stance(body, m, d, compliance=p["compliance"]); qa = st.qadr; root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
        if p.get("cop_k") is not None: st.enable_cop(k_xi=p["cop_k"], margin=p.get("cop_margin", 0.01), kb=p.get("cop_kb"))    # BIP-01 (bipeds)
        def com_of(q):
            dg = mj.MjData(m); dg.qpos[:] = q; mj.mj_forward(m, dg); return np.array(dg.subtree_com[root][:2])
        coms = [com_of(sg[2]) for sg in segs]          # the balance reference follows each planned posture's COM
        state = dict(i=-1, q_from=np.array(d.qpos[qa]), c_from=np.array(d.subtree_com[root][:2]))
        def f(m_, d_):
            i = max([k for k, s in enumerate(segs) if d_.time >= s[0]], default=-1)
            if i != state["i"]:
                if state["i"] >= 0: state["q_from"] = np.array(segs[state["i"]][2][qa]); state["c_from"] = coms[state["i"]]
                state["i"] = i
                if i >= 0: st.set_support(segs[i][3], m_, d_)
            if i >= 0:
                t0, T, q_to, _, _ = segs[i]; s = minjerk(np.clip((d_.time - t0) / T, 0, 1)); st.q_des = state["q_from"] + (q_to[qa] - state["q_from"]) * s
                if st.Jb is not None: st.com_ref = state["c_from"] + (coms[i] - state["c_from"]) * s
            st(m_, d_)
        return f
    return ctl


def build_lift_foot(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0, d0 = _settle(body, p); q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    feet = [b for b, _ in body.support_feet(m0)]; foot = feet[int(p["foot"]) % len(feet)]; others = [f for f in feet if f != foot]
    q_s, q_l, h, margin = _plan_lift(body, m0, q_set, foot, p, root)
    t1 = p["t_move"] + p["shift_s"] + p.get("dwell_s", 0.0)        # dwell: both feet down while the COM converges over the new support
    segs = [(p["t_move"], p["shift_s"], q_s, None, None), (t1, p["lift_s"], q_l, others, None)]
    goal = G.FeetLifted(feet=[foot], foot_local=_foot_local(body, m0, d0), h_min=0.5 * h, t_min=p["hold_s"], keep_up=True, up_min=0.9)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(_schedule_ctl(body, p, segs, root)), goal,
                   t1 + p["lift_s"] + p["hold_s"] + p["settle_s"], info=dict(foot=m0.body(foot).name, lift_m=float(h), com_margin_m=float(margin)))


LIFT = dict(foot=0, margin=0.01, lift_frac=0.12, lift_min=0.01, t_move=0.3, shift_s=1.2, lift_s=0.8, hold_s=1.0, settle_s=0.3, compliance=0.15, push_frac=0.0, noise_rad=0.01)

register(Skill("lift_foot", "support:reduced", "stance_lift", QUAD, build_lift_foot,
               "shift the COM inside the support polygon of the other feet (by what the legs can reach), unload foot `foot`, lift it lift_frac of the COM height (shrunk until the leg can) and hold it clear",
               "the first half of a step, showing a paw, freeing a foot to touch or press something",
               defaults=dict(LIFT), perturbations=("nominal", "init_noise"), version="1",
               ranges=dict(foot=[0, 1, 2, 3], lift_frac=(0.08, 0.14))))


def build_step_in_place(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0, d0 = _settle(body, p); q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    feet = [b for b, _ in body.support_feet(m0)]; segs = []; t = p["t_move"]; hs = []
    for foot in feet:
        others = [f for f in feet if f != foot]; q_s, q_l, h, _ = _plan_lift(body, m0, q_set, foot, p, root); hs.append(h)
        segs += [(t, p["shift_s"], q_s, None, None), (t + p["shift_s"], p["lift_s"], q_l, others, None),
                 (t + p["shift_s"] + p["lift_s"] + p["hold_s"], p["lift_s"], q_s, others, None),
                 (t + p["shift_s"] + 2 * p["lift_s"] + p["hold_s"], 0.3, q_s, None, None)]
        t += p["shift_s"] + 2 * p["lift_s"] + p["hold_s"] + 0.3
    segs.append((t, p["shift_s"], q_set, None, None)); t += p["shift_s"]
    goal = G.FeetLifted(feet=feet, foot_local=_foot_local(body, m0, d0), h_min=0.5 * min(hs), t_min=0.5 * p["hold_s"], up_min=0.9)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(_schedule_ctl(body, p, segs, root)), goal,
                   t + p["settle_s"], info=dict(lift_m=[float(x) for x in hs], feet=[m0.body(f).name for f in feet]))


register(Skill("step_in_place", "relocate:foot", "stance_step", QUAD, build_step_in_place,
               "for each foot in turn: shift the COM inside the other feet's polygon, lift the foot clear, hold, put it back, then re-centre",
               "a static walk's footfall pattern, freeing each foot in turn, testing every leg's swing",
               defaults=dict(LIFT, hold_s=0.6, settle_s=0.5), perturbations=("nominal", "init_noise"), version="1",
               ranges=dict(lift_frac=(0.08, 0.14), shift_s=(1.0, 1.5))))


def _tilt_gravity(m, slope, axis):
    g = float(np.linalg.norm(m.opt.gravity)); s, c = np.sin(slope), np.cos(slope)
    m.opt.gravity[:] = (g * s, 0.0, -g * c) if axis == "pitch" else (0.0, -g * s, -g * c)
    return m


def build_stand_on_slope(body, p, dt, seed, pert):
    from movement_law.construct.stance import posture_q
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0, d0 = _settle(body, p); q_set = np.array(d0.qpos)
    key = p["axis"]; f = lambda v: posture_q(body, m0, q_set, **{key: v}, steps=4)[1] <= 5e-3
    lo_, hi_ = 0.0, p["slope"]
    if f(hi_): lo_ = hi_
    else:
        for _ in range(6):
            mid = 0.5 * (lo_ + hi_)
            if f(mid): lo_ = mid
            else: hi_ = mid
    slope = p["slope"] if lo_ >= p["slope"] else 0.8 * lo_
    if slope < p["slope_min"]: raise RuntimeError(f"legs cannot {key} the body {p['slope_min']} rad with the feet fixed (max {lo_:.3f})")
    # gravity (g sin a, 0, -g cos a) puts true up at (-sin a, 0, cos a); pitching the body by -a about +y brings its up axis there.
    # Rolled gravity (0, -g sin a, -g cos a): up at (0, sin a, cos a) = roll by -a about +x.
    ang = -slope
    q_goal, err = posture_q(body, m0, q_set, **{key: ang})
    if err > 5e-3: raise RuntimeError(f"posture IK error {err:.4f} m")
    feet = [b for b, _ in body.support_feet(m0)]; root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    segs = [(p["t_move"], p["move_s"], q_goal, None, None)]
    goal = G.LevelOnSlope(feet=feet, foot_local=_foot_local(body, m0, d0), att_tol=p["att_tol"], hold_s=p["hold_s"], slip_tol=p["slip_tol"], t0=p["t_move"])
    model = lambda: _tilt_gravity(Scene(body).compile(dt), slope, key)
    init0 = make_init(body, rng, p["_noise"])
    return Episode(model, init0, Lazy(_schedule_ctl(body, p, segs, root)), goal, p["t_move"] + p["move_s"] + p["hold_s"] + p["settle_s"],
                   info=dict(slope_rad=float(slope), axis=key, max_feasible=float(lo_)))


register(Skill("stand_on_slope", "support:maintain:slope", "stance", frozenset({"legged", "statically_stable_stance"}), build_stand_on_slope,
               "stand on an incline of `slope` rad (shrunk to 80% of what the legs can take up) about `axis`, with the body levelled to true vertical and the feet not slipping",
               "standing on a ramp or hillside, levelling a body-mounted sensor or payload on uneven ground",
               defaults=dict(axis="pitch", slope=0.12, slope_min=0.03, t_move=0.5, move_s=1.5, hold_s=1.0, settle_s=0.5, att_tol=0.03, slip_tol=0.01,
                             compliance=0.15, push_frac=0.0, noise_rad=0.01),
               perturbations=("nominal", "init_noise"), version="1", ranges=dict(axis=["pitch", "roll"], slope=(0.06, 0.15))))
