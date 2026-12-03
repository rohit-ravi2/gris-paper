"""Generic skills, sixteenth set (step 5): bimanual batch (form dual_arm).
  bimanual_lift   contact:grasp:bimanual     bimanual  two effectors squeeze the ends of a box too wide for one gripper and lift it
  bimanual_carry  transfer:object:bimanual   bimanual  the same hold, carried to a target, set down and released
Each arm gets its own Manip and plan (same timing); the closed effectors press the end faces inward (position servo past the
face = squeeze force), then both rise together. Geometry from the model (both arms' reachability, measured effector leads)."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, _reach_ok
from .library11 import effector_lead


def _world_clear(m, d, a, b, half_xy, margin=0.01, support=0.0, rise=0.003):
    """True when the box footprint swept a -> b (half_xy = its half extents in x, y; + margin) overlaps no collidable static world
    geom that rises more than `rise` above the support (frame bars, posts; the table / floor it rests on do not count)."""
    import mujoco
    a = np.asarray(a, float)[:2]; b = np.asarray(b, float)[:2]; h = np.asarray(half_xy, float) + margin
    lo = np.minimum(a, b) - h; hi = np.maximum(a, b) + h
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) != 0 or int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE): continue
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        R = d.geom_xmat[g].reshape(3, 3); ab = m.geom_aabb[g]; c = d.geom_xpos[g] + R @ ab[:3]; r = np.abs(R) @ ab[3:]
        if c[2] + r[2] <= support + rise: continue
        if np.all(c[:2] + r[:2] >= lo) and np.all(c[:2] - r[:2] <= hi): return False
    return True


def build_bimanual_lift(body, p, dt, seed, pert, carry=False):
    from .library10 import arm_effectors, with_effector   # lazy: importing library10 at load would register the _dual wrappers before ranges attach
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, hy, hz, sq, lift = p["half_x"], p["half_y"], p["half_z"], p["squeeze"], p["lift"]
    effs = arm_effectors(body)
    if len(effs) < 2: raise RuntimeError("needs two arm effectors")
    A, B = effs[:2]; bA, bB = with_effector(body, A), with_effector(body, B)
    mpA, m0, d0 = _probe_manip(bA, lambda: Scene(body)); mpB = Manip(bB, m0, d0)
    pa, pb = np.array(d0.xanchor[mpA.joints[0]][:2]), np.array(d0.xanchor[mpB.joints[0]][:2]); e = (pb - pa) / np.linalg.norm(pb - pa); mid = (pa + pb) / 2
    zc0 = max(hz, 0.004 + max(mpA.tip, mpB.tip)) + 0.002; pick = None
    for sgn in (1.0, -1.0):
        f = sgn * np.array([-e[1], e[0]])
        for s in (0.3, 0.35, 0.25, 0.4, 0.45, 0.2):
            C = mid + f * s; mv0 = f * p.get("distance", 0.0) if carry else np.zeros(2)
            hxy = (hx, hy) if abs(e[0]) >= abs(e[1]) else (hy, hx)
            ok = _world_clear(m0, d0, C, C + mv0, hxy)                       # nothing static under the box's start, path or target
            for mp, side in (((mpA, -1.0), (mpB, 1.0)) if ok else ()):
                face = C + e * side * hx; mv = f * p.get("distance", 0.0) if carry else np.zeros(2)
                for pt in ((*(face + e * side * 0.04), zc0 + 0.1), (*(face + e * side * 0.04), zc0), (*face, zc0), (*face, zc0 + lift + p["lift_margin"]),
                           (*(face + mv), zc0 + lift + p["lift_margin"]), (*(face + mv), zc0), (*(face + mv + e * side * 0.04), zc0 + 0.1)):
                    if not _reach_ok(mp, mp.chain_q(d0), pt): ok = False; break
                if not ok: break
            if ok: pick = (C, f); break
        if pick: break
    if pick is None: raise RuntimeError("no box spot both arms reach")
    C, f = pick; obj = C + p["_dxy"]
    if max(abs(e[0]), abs(e[1])) < np.cos(np.radians(10)): raise RuntimeError("arm-to-arm direction not axis-aligned (box has no yaw)")
    half = (hx, hy, hz) if abs(e[0]) >= abs(e[1]) else (hy, hx, hz)              # long axis along the arm-to-arm direction
    scene = lambda: Scene(body).add_box("box", (obj[0], obj[1], hz), half, mass=p["mass"] * p["_mass_scale"], friction=(1.0, 0.02, 0.001))
    mp1A, m1, d1 = _probe_manip(bA, scene); mp1B = Manip(bB, m1, d1)
    zc = max(hz, 0.004 + max(mp1A.tip, mp1B.tip)) + 0.002; plans = []; worst = 0.0
    for mp, side in ((mp1A, -1.0), (mp1B, 1.0)):
        inward = -e * side; face = C + e * side * hx
        lead = effector_lead(mp, d1, (*(face + e * side * 0.05), zc), inward, z_max=2 * hz)
        out = face + e * side * (lead + 0.03); press = face + e * side * (lead - sq)
        wps = [(1.2, (*out, zc + 0.1), "close", "above"), (0.8, (*out, zc), "close", "lower"), (0.5, (*out, zc), "close", "dwell"),
               (1.0, (*press, zc), "close", "squeeze"), (0.4, (*press, zc), "close", "settle"), (1.5, (*press, zc + lift + p["lift_margin"]), "close", "lift"),
               (p["hold_s"] + 0.6, None, "close", "hold")]
        if carry:
            mv = f * p["distance"]; up = zc + lift + p["lift_margin"]
            wps = wps[:-1] + [(p["hold_s"] * 0.5 + 0.3, None, "close", "hold"), (p["carry_s"], (*(press + mv), up), "close", "carry"),
                              (1.2, (*(press + mv), zc + 0.002), "close", "set down"), (0.8, (*(out + mv), zc + 0.002), "close", "release"),
                              (0.8, (*(out + mv), zc + 0.1), "close", "retreat")]
        pl, w = _ik_plan(mp, d1, wps); plans.append(pl); worst = max(worst, w)
    def factory(m, d):
        ra = PlanRunner(Manip(bA, m, d), plans[0]); rb = PlanRunner(Manip(bB, m, d), plans[1])
        def ctl(m_, d_): ra(m_, d_); rb(m_, d_)
        return ctl
    eb = (body.end_effectors[A]["body"], body.end_effectors[B]["body"])
    goal = G.BimanualHeld(obj="box", effector_bodies=eb, lift=lift, hold_s=p["hold_s"])
    if carry:
        tgt = C + f * p["distance"]
        goal = G.AllOf(G.ObjectAt(obj="box", target=(tgt[0], tgt[1], hz), tol=p["tol"], released=True),
                       G.BimanualHeld(obj="box", effector_bodies=eb, lift=lift, hold_s=p["carry_hold_s"], anytime=True))
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(factory), goal, max(pl.duration for pl in plans) + 0.2,
                   objects=("box",), info=dict(center=C.tolist(), arms=[A, B], ik_err=worst))


register(Skill("bimanual_lift", "contact:grasp:bimanual", "bimanual", frozenset({"arm", "multi_root", "stable_base"}), build_bimanual_lift,
               "squeeze the two ends of a box too wide for one gripper between both effectors and lift it together",
               "lifting wide or heavy boxes, trays and panels with two arms",
               defaults=dict(half_x=0.1, half_y=0.03, half_z=0.03, squeeze=0.02, lift=0.05, lift_margin=0.035, hold_s=1.0, mass=0.1, offset_m=0.004, noise_rad=0.005, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(half_x=(0.08, 0.12), mass=(0.05, 0.2), lift=(0.04, 0.07))))


register(Skill("bimanual_carry", "transfer:object:bimanual", "bimanual", frozenset({"arm", "multi_root", "stable_base"}),
               lambda body, p, dt, seed, pert: build_bimanual_lift(body, p, dt, seed, pert, carry=True),
               "squeeze a wide box between both effectors, carry it off the ground to a target, set it down and let go",
               "moving wide boxes, trays and panels with two arms",
               defaults=dict(half_x=0.1, half_y=0.03, half_z=0.03, squeeze=0.02, lift=0.04, lift_margin=0.035, hold_s=1.0, carry_hold_s=1.5,
                             distance=0.08, carry_s=2.0, tol=0.025, mass=0.1, offset_m=0.004, noise_rad=0.005, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(half_x=(0.08, 0.12), mass=(0.05, 0.2), distance=(0.06, 0.1))))
