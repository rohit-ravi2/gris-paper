"""Generic skills, third set (spec v1.1 form factors).

planar base (holonomic base modelled as x / y / yaw joints): glide_to, glide_turn · legged stance (>= 3 feet, or two flat soles):
com_shift. Declared constants live in each skill's defaults (part of its version)."""
import numpy as np
from movement_law.scene import Scene
from movement_law.construct.traj import minjerk, minjerk_d
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .library import perturb, make_init, _key_id, _mj


# ------------------------------------------------------------------ planar base
def _planar_setup(body, p, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    return rng, p, m0, d0, root


def _planar_ctl(body, plan_fn):
    """JointServo on every joint actuator; planar joints follow plan_fn(t, q0_planar) -> (q, qd); the rest hold their start."""
    from movement_law.construct.servo import JointServo
    def make(m, d):
        mj = _mj(); sv = JointServo(body, m, d, omega_hz=2.0)
        pj = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n) for n in body.planar_joints]
        idx = [sv.joint_ids.index(j) for j in pj if j in sv.joint_ids]
        if len(idx) != len(pj): raise RuntimeError("planar base joints need joint actuators")
        q0 = sv.q(d); qp0 = q0[idx]
        def f(m_, d_):
            q, qd = plan_fn(float(d_.time), qp0); qdes = q0.copy(); qdd = np.zeros(len(q0)); qdes[idx] = q; qdd[idx] = qd
            sv.command(m_, d_, qdes, qdd)
        return f
    return make


def _planar_axes(body, m):
    """Which planar joints are x, y and yaw (by joint type and world axis at the start pose)."""
    mj = _mj(); out = {}
    for i, n in enumerate(body.planar_joints):
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n); ax = np.asarray(m.jnt_axis[j], float)
        if int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_HINGE): out["yaw"] = i
        elif abs(ax[0]) > 0.9: out["x"] = (i, float(np.sign(ax[0])))
        elif abs(ax[1]) > 0.9: out["y"] = (i, float(np.sign(ax[1])))
    return out


def build_glide_to(body, p, dt, seed, pert):
    rng, p, m0, d0, root = _planar_setup(body, p, seed, pert)
    ax = _planar_axes(body, m0)
    if "x" not in ax or "y" not in ax: raise RuntimeError("planar base needs an x and a y slide joint")
    off = np.array(p["offset"], float) + p["_dxy"]; start = np.array(d0.subtree_com[root]); T = p["move_s"]
    goal_xy = start[:2] + off
    def plan(t, qp0):
        s = float(np.clip(t / T, 0, 1)); q = qp0.copy(); qd = np.zeros_like(qp0)
        for k, c in (("x", 0), ("y", 1)):
            i, sg = ax[k]; q[i] = qp0[i] + sg * off[c] * minjerk(s); qd[i] = sg * off[c] * (minjerk_d(s, T) if t < T else 0.0)
        return q, qd
    goal = G.BaseAt(target=tuple(goal_xy.tolist()), tol=p["tol"], v_end=p["v_end"], up_min=0.85)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(_planar_ctl(body, plan)), goal, T + p["settle_s"],
                   info=dict(goal=goal_xy.tolist()))


register(Skill("glide_to", "relocate:base", "planar_joint", frozenset({"planar_base"}), build_glide_to,
               "move a holonomic (planar-joint) base to a floor point and stop there", "repositioning a mobile manipulator, docking",
               defaults=dict(offset=(0.6, 0.4), move_s=3.0, settle_s=2.0, tol=0.03, v_end=0.05, offset_m=0.05), perturbations=("nominal", "offset")))


def build_glide_turn(body, p, dt, seed, pert):
    rng, p, m0, d0, root = _planar_setup(body, p, seed, pert)
    ax = _planar_axes(body, m0)
    if "yaw" not in ax: raise RuntimeError("planar base needs a yaw hinge")
    T = p["move_s"]; i = ax["yaw"]
    def plan(t, qp0):
        s = float(np.clip(t / T, 0, 1)); q = qp0.copy(); qd = np.zeros_like(qp0)
        q[i] = qp0[i] + p["angle"] * minjerk(s); qd[i] = p["angle"] * (minjerk_d(s, T) if t < T else 0.0); return q, qd
    goal = G.BaseYaw(angle=p["angle"], tol=p["tol"], max_drift=p["max_drift"], v_end=0.1)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(_planar_ctl(body, plan)), goal, T + p["settle_s"])


register(Skill("glide_turn", "reorient:base", "planar_joint", frozenset({"planar_base"}), build_glide_turn,
               "turn a holonomic (planar-joint) base by `angle` on the spot and stop", "re-heading a mobile manipulator before a task",
               defaults=dict(angle=np.pi / 2, move_s=3.0, settle_s=2.0, tol=0.03, max_drift=0.2), perturbations=("nominal",)))


# ------------------------------------------------------------------ legged: shift the COM over the support with the feet fixed
def build_com_shift(body, p, dt, seed, pert):
    from movement_law.construct.stance import Stance, posture_q
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); mj = _mj()
    m0 = Scene(body).compile(); d0 = mj.MjData(m0); k = _key_id(m0, body)
    if k >= 0: mj.mj_resetDataKeyframe(m0, d0, k)
    mj.mj_forward(m0, d0)
    st0 = Stance(body, m0, d0, compliance=p["compliance"])
    for _ in range(int(0.5 / m0.opt.timestep)): st0(m0, d0); mj.mj_step(m0, d0)
    q_set = np.array(d0.qpos); root = mj.mj_name2id(m0, mj.mjtObj.mjOBJ_BODY, body.root_body)
    c0 = np.array(d0.subtree_com[root][:2]); dirv = np.array(p["direction"], float); dirv /= np.linalg.norm(dirv)
    from movement_law.construct.stance import support_polygon_margin, foot_patches, _hull2
    pts = np.array([q for P in foot_patches(m0, d0, body).values() for q in P])
    # body-derived amplitude: frac of the distance from the COM to the support-polygon edge along the direction
    H = _hull2(pts) if len(pts) >= 3 else None
    if H is None or len(H) < 3: raise RuntimeError("no support polygon to shift the COM over")
    reach = 0.0
    for s_ in np.linspace(0, 0.5, 501):
        x = c0 + s_ * dirv; inside = all(((H[(i + 1) % len(H)] - H[i])[0] * (x - H[i])[1] - (H[(i + 1) % len(H)] - H[i])[1] * (x - H[i])[0]) >= 0 for i in range(len(H)))
        if not inside: break
        reach = s_
    # kinematic reach: the largest base shift along the direction the legs can make with every foot fixed (bisection)
    lo_, hi_ = 0.0, reach
    if posture_q(body, m0, q_set, dx=dirv[0] * hi_, dy=dirv[1] * hi_, steps=4)[1] <= 5e-3: lo_ = hi_
    else:
        for _ in range(7):
            mid = 0.5 * (lo_ + hi_)
            if posture_q(body, m0, q_set, dx=dirv[0] * mid, dy=dirv[1] * mid, steps=4)[1] <= 5e-3: lo_ = mid
            else: hi_ = mid
    poly_reach, reach = reach, min(reach, lo_)
    shift = p["frac"] * reach
    if shift < 0.005: raise RuntimeError(f"cannot shift the COM along {dirv.round(2).tolist()} (support reach {poly_reach:.3f} m, kinematic reach {lo_:.3f} m)")
    # base shift that moves the COM by `shift` (the COM moves less than the base: iterate on the planned posture's COM)
    dxy = dirv * shift
    for _ in range(4):
        qg, err = posture_q(body, m0, q_set, dx=dxy[0], dy=dxy[1])
        if err > 5e-3: raise RuntimeError(f"feet cannot hold their positions for the COM shift (IK error {err:.4f} m)")
        dg = mj.MjData(m0); dg.qpos[:] = qg; mj.mj_forward(m0, dg); got = np.array(dg.subtree_com[root][:2]) - c0
        dxy = dxy + (dirv * shift - got)
    target = c0 + dirv * shift
    def ctl(m, d):
        st = Stance(body, m, d, compliance=p["compliance"]); qa = st.qadr; q_from = np.array(d.qpos[qa]); q_to = qg[qa]
        c_from = np.array(d.subtree_com[root][:2])
        def f(m_, d_):
            s = np.clip((d_.time - p["t_move"]) / p["move_s"], 0.0, 1.0); st.q_des = q_from + (q_to - q_from) * minjerk(s)
            if st.Jb is not None: st.com_ref = c_from + (target - c_from) * minjerk(s)      # balance about the moving COM plan
            st(m_, d_)
        return f
    goal = G.ComShift(target=target.tolist(), tol=p["tol"], att_tol=p["att_tol"], hold_s=p["hold_s"])
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, p["_noise"]), Lazy(ctl), goal, p["t_move"] + p["move_s"] + p["hold_s"] + p["settle_s"],
                   info=dict(shift_m=float(shift), reach_m=float(reach), polygon_reach_m=float(poly_reach), target=target.tolist()))


register(Skill("com_shift", "support:shift_com", "stance", frozenset({"legged", "statically_stable_stance"}), build_com_shift,
               "move the whole-body COM along `direction` by frac of the body-derived reach (support-polygon edge, or what the legs can reach with the feet fixed) and hold",
               "weight shifting before lifting a foot, leaning to load one side, reaching with the body",
               defaults=dict(direction=(1.0, 0.0), frac=0.4, t_move=0.5, move_s=1.5, hold_s=1.0, settle_s=1.0, tol=0.015, att_tol=0.08,
                             compliance=0.15, push_frac=0.0, noise_rad=0.01),
               perturbations=("nominal", "init_noise")))


def build_glide_path(body, p, dt, seed, pert):
    rng, p, m0, d0, root = _planar_setup(body, p, seed, pert)
    ax = _planar_axes(body, m0)
    if "x" not in ax or "y" not in ax: raise RuntimeError("planar base needs an x and a y slide joint")
    s = p["side"]; offs = [np.array(o, float) for o in ((s, 0), (s, s), (0, s), (0, 0))]; seg = p["seg_s"]
    start = np.array(d0.subtree_com[root]); wps = [(start[:2] + o + p["_dxy"]).tolist() for o in offs]
    pts = [np.zeros(2) + p["_dxy"] * 0] + [o + p["_dxy"] for o in offs]
    pts[0] = np.zeros(2)
    def plan(t, qp0):
        k = min(int(t // seg), len(offs) - 1); u = float(np.clip((t - k * seg) / seg, 0, 1)) if t < seg * len(offs) else 1.0
        a, b = pts[k], pts[k + 1]; xy = a + (b - a) * minjerk(u); v = (b - a) * (minjerk_d(u, seg) if t < seg * len(offs) else 0.0)
        q = qp0.copy(); qd = np.zeros_like(qp0)
        for key, c in (("x", 0), ("y", 1)):
            i, sg = ax[key]; q[i] = qp0[i] + sg * xy[c]; qd[i] = sg * v[c]
        return q, qd
    goal = G.BaseVisited(waypoints=wps, tol=p["tol"], v_end=0.05)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(_planar_ctl(body, plan)), goal, seg * len(offs) + p["settle_s"],
                   info=dict(waypoints=wps))


register(Skill("glide_path", "relocate:base_path", "planar_joint", frozenset({"planar_base"}), build_glide_path,
               "move a holonomic (planar-joint) base around a closed square of waypoints in order and stop at the last", "patrols, coverage passes, aisle traversal",
               defaults=dict(side=0.5, seg_s=2.0, settle_s=1.5, tol=0.03, offset_m=0.05), perturbations=("nominal", "offset")))


# ------------------------------------------------------------------ aerial: orbit, vertical climb under a speed limit
def build_orbit(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    from .library2 import _aerial_base
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert)
    r = p["radius"]; To = p["orbit_s"]; c0 = hover.copy(); first = c0 + np.array([r, 0, 0])
    n = 8; wps = [(c0 + r * np.array([np.cos(2 * np.pi * k / n), np.sin(2 * np.pi * k / n), 0])).tolist() for k in range(1, n + 1)]
    def target(t):
        if t < 2.0: return start + (hover - start) * minjerk(t / 2.0), (hover - start) * minjerk_d(t / 2.0, 2.0)
        if t < 4.0: u = (t - 2.0) / 2.0; return hover + (first - hover) * minjerk(u), (first - hover) * minjerk_d(u, 2.0)
        u = float(np.clip((t - 4.0) / To, 0, 1)); th = 2 * np.pi * minjerk(u); w = 2 * np.pi * (minjerk_d(u, To) if t < 4.0 + To else 0.0)
        al = 2 * np.pi * (60 * u - 180 * u ** 2 + 120 * u ** 3) / To ** 2 if t < 4.0 + To else 0.0   # minimum-jerk angular acceleration
        er, et = np.array([np.cos(th), np.sin(th), 0]), np.array([-np.sin(th), np.cos(th), 0])
        return c0 + r * er, r * w * et, r * (al * et - w ** 2 * er)          # centripetal + tangential acceleration fed forward
    goal = G.BaseVisited(waypoints=wps, tol=p["tol"], v_end=0.1)
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target)), goal,
                   4.0 + To + p["settle_s"], info=dict(center=c0.tolist(), radius=r))


register(Skill("orbit", "relocate:base_path:orbit", "thrust", frozenset({"aerial"}), build_orbit,
               "take off and fly one circle of `radius` around a point at constant height, passing 8 marks in order", "inspection around a structure, survey circles",
               defaults=dict(height=1.0, radius=0.8, orbit_s=8.0, settle_s=2.0, tol=0.1, offset_m=0.1), perturbations=("nominal", "offset")))


def build_vertical_climb(body, p, dt, seed, pert):
    from movement_law.construct.aerial import AerialController
    from .library2 import _aerial_base
    rng, p, start, hover, yaw0 = _aerial_base(body, p, seed, pert)
    v = 0.8 * p["v_max"]; top = hover + np.array([0, 0, p["climb"]]); Tc = p["climb"] / v
    def target(t):
        if t < 2.0: return start + (hover - start) * minjerk(t / 2.0), (hover - start) * minjerk_d(t / 2.0, 2.0)
        if t < 3.0: return hover, np.zeros(3)
        u = float(np.clip((t - 3.0) / (1.875 * Tc), 0, 1))            # min-jerk peak speed = 1.875 x mean: stays at 0.8 v_max
        return hover + (top - hover) * minjerk(u), (top - hover) * (minjerk_d(u, 1.875 * Tc) if u < 1 else 0.0)
    goal = G.ClimbTo(target=top.tolist(), v_max=p["v_max"], t_start=3.0, tol=p["tol"], hold_s=p["hold_s"])     # the speed rule covers the climb, not the take-off
    return Episode(lambda: Scene(body).compile(dt), make_init(body, rng, 0.0), Lazy(lambda m, d: AerialController(body, m, d, target)), goal,
                   3.0 + 1.875 * Tc + p["hold_s"] + p["settle_s"], info=dict(top=top.tolist(), v_plan_peak=0.8 * p["v_max"]))


register(Skill("vertical_climb", "relocate:base:vertical", "thrust", frozenset({"aerial"}), build_vertical_climb,
               "take off, then climb by `climb` m without exceeding v_max vertically, and hold the top", "altitude changes under a speed rule, stair-well or shaft inspection",
               defaults=dict(height=0.8, climb=1.0, v_max=0.6, hold_s=1.5, settle_s=1.5, tol=0.06, offset_m=0.1), perturbations=("nominal", "offset")))
