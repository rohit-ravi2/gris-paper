"""Generic skills, thirty-first set (widened forms, toward 150 distinct behaviours). New path. MIT licence.

  bimanual_rotate  reorient:object:bimanual  bimanual  squeeze a wide box between two effectors, lift it, turn it about the vertical
                   by `angle` about its own centre, set it down and let go. Distinct from bimanual_lift / bimanual_carry (translation
                   only: the box keeps its yaw), pour (single grasp, tilt about a horizontal axis), flip_object / pivot_object (pushed
                   on the support). The goal requires the box to be off the ground while it turns."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import make_init, perturb, _probe_manip, _ik_plan, PlanRunner
from .manip import Manip


def build_bimanual_rotate(body, p, dt, seed, pert):
    from .library10 import arm_effectors, with_effector
    from .library11 import effector_lead
    from .library16 import _world_clear
    from .library import _reach_ok
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, hy, hz, sq, lift, ang = p["half_x"], p["half_y"], p["half_z"], p["squeeze"], p["lift"], p["angle"]
    effs = arm_effectors(body)
    if len(effs) < 2: raise RuntimeError("needs two arm effectors")
    A, B = effs[:2]; bA, bB = with_effector(body, A), with_effector(body, B)
    mpA, m0, d0 = _probe_manip(bA, lambda: Scene(body)); mpB = Manip(bB, m0, d0)
    pa, pb = np.array(d0.xanchor[mpA.joints[0]][:2]), np.array(d0.xanchor[mpB.joints[0]][:2]); e = (pb - pa) / np.linalg.norm(pb - pa); mid = (pa + pb) / 2
    if max(abs(e[0]), abs(e[1])) < np.cos(np.radians(10)): raise RuntimeError("arm-to-arm direction not axis-aligned (box has no yaw)")
    zc0 = max(hz, 0.004 + max(mpA.tip, mpB.tip)) + 0.002; up0 = zc0 + lift + p["lift_margin"]
    rot = lambda v, a: np.array([np.cos(a) * v[0] - np.sin(a) * v[1], np.sin(a) * v[0] + np.cos(a) * v[1]])
    als = np.linspace(0.0, ang, p["n_arc"] + 1); pick = None
    for sgn in (1.0, -1.0):
        f = sgn * np.array([-e[1], e[0]])
        for s in (0.3, 0.35, 0.25, 0.4, 0.2):
            C = mid + f * s; hxy = (hx, hy) if abs(e[0]) >= abs(e[1]) else (hy, hx); ok = _world_clear(m0, d0, C, C, (max(hxy), max(hxy)))
            for mp, side in (((mpA, -1.0), (mpB, 1.0)) if ok else ()):
                for a in als:
                    if not _reach_ok(mp, mp.chain_q(d0), (*(C + rot(e * side * hx, a)), up0)): ok = False; break
                if ok and not _reach_ok(mp, mp.chain_q(d0), (*(C + e * side * (hx + 0.04)), zc0 + 0.1)): ok = False
                if not ok: break
            if ok: pick = C; break
        if pick is not None: break
    if pick is None: raise RuntimeError("no box spot where both arms reach round the turn")
    C = pick; obj = C + p["_dxy"]; half = (hx, hy, hz) if abs(e[0]) >= abs(e[1]) else (hy, hx, hz)
    scene = lambda: Scene(body).add_box("box", (obj[0], obj[1], hz), half, mass=p["mass"] * p["_mass_scale"], friction=(1.0, 0.02, 0.001))
    mp1A, m1, d1 = _probe_manip(bA, scene); mp1B = Manip(bB, m1, d1)
    zc = max(hz, 0.004 + max(mp1A.tip, mp1B.tip)) + 0.002; up = zc + lift + p["lift_margin"]; plans = []; worst = 0.0
    for mp, side in ((mp1A, -1.0), (mp1B, 1.0)):
        face = C + e * side * hx
        lead = effector_lead(mp, d1, (*(face + e * side * 0.05), zc), -e * side, z_max=2 * hz)
        r_out, r_in = hx + lead + 0.03, hx + lead - sq
        P = lambda r, a: C + rot(e * side * r, a)
        wps = [(1.2, (*P(r_out, 0), zc + 0.1), "close", "above"), (0.8, (*P(r_out, 0), zc), "close", "lower"), (0.5, None, "close", "dwell"),
               (1.0, (*P(r_in, 0), zc), "close", "squeeze"), (0.4, None, "close", "settle"), (1.2, (*P(r_in, 0), up), "close", "lift")]
        # the hands turn rigidly with the box: each jaw axis keeps its squeeze-pose direction rotated by the arc angle (a free wrist
        # yaw lets the pads twist on the faces and drive the box past the turn: ALOHA overshot 0.5 -> 0.67 rad)
        pl0, _ = _ik_plan(mp, d1, wps); kw = lambda a: {}
        if mp.grip_axis is not None:
            import mujoco as mj
            dq = mj.MjData(m1); dq.qpos[:] = d1.qpos
            for j, v in zip(mp.joints, pl0.at(pl0.duration)[0]): dq.qpos[m1.jnt_qposadr[j]] = v
            mj.mj_kinematics(m1, dq)
            Rp = dq.site_xmat[mp.point[1]].reshape(3, 3) if mp.point[0] == "site" else dq.xmat[mp.point[1]].reshape(3, 3)
            g0 = (Rp @ np.asarray(mp.grip_axis, float))[:2]
            if np.linalg.norm(g0) > 0.5: g0 = g0 / np.linalg.norm(g0); kw = lambda a: dict(grip_dir=(*rot(g0, a), 0.0))
        wps = [w + (kw(0.0),) if w[1] is not None and w[3] == "lift" else w for w in wps]
        wps += [(p["turn_s"] / p["n_arc"], (*P(r_in, a), up), "close", f"turn {i}", kw(a)) for i, a in enumerate(als[1:], 1)]
        wps += [(1.2, (*P(r_in, ang), zc + 0.002), "close", "set down", kw(ang)), (0.8, (*P(r_out, ang), zc + 0.002), "close", "release", kw(ang)),
                (0.8, (*P(r_out, ang), zc + 0.1), "close", "retreat", kw(ang)), (0.6, None, "close", "hold")]
        pl, w = _ik_plan(mp, d1, wps)
        if w > 3e-3: pl, w = _ik_plan(mp, d1, [x[:4] for x in wps])          # orientation unreachable: free-yaw plan
        plans.append(pl); worst = max(worst, w)
    if worst > 3e-3: raise RuntimeError(f"IK misses a waypoint by {worst:.3f} m")
    def factory(m, d):
        ra = PlanRunner(Manip(bA, m, d), plans[0]); rb = PlanRunner(Manip(bB, m, d), plans[1])
        def ctl(m_, d_): ra(m_, d_); rb(m_, d_)
        return ctl
    goal = G.ObjectYawedHeld(obj="box", angle=ang, tol=p["tol"], pos_tol=p["pos_tol"], lift=0.5 * lift, lifted_s=0.8 * p["turn_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(factory), goal, max(pl.duration for pl in plans) + 0.3,
                   objects=("box",), info=dict(center=C.tolist(), arms=[A, B], ik_err=worst))


register(Skill("bimanual_rotate", "reorient:object:bimanual", "bimanual", frozenset({"arm", "multi_root", "stable_base"}), build_bimanual_rotate,
               "squeeze a wide box between both effectors, lift it, turn it about the vertical by `angle` round its own centre, set it down and let go",
               "turning wide boxes, trays and panels to a new heading with two arms",
               defaults=dict(half_x=0.1, half_y=0.03, half_z=0.03, squeeze=0.02, lift=0.04, lift_margin=0.035, angle=0.5, n_arc=6, turn_s=3.0,
                             tol=0.1, pos_tol=0.03, mass=0.1, offset_m=0.004, noise_rad=0.005, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(angle=(0.35, 0.6), half_x=(0.08, 0.12), mass=(0.05, 0.2))))
