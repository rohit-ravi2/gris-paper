"""Generic skills, twenty-seventh set (step 5, widened forms; arm). New path.
  pick_from_clutter  extract:object:clutter  grasp  pick a block boxed in by four neighbours: the gaps on one axis are too narrow
                                                    for the open fingers, the other axis has room; lift it without touching or
                                                    moving any neighbour
The gaps come from the body's own open-finger footprint (effector collision geoms below the block top at the grasp pose,
projected on the jaw axis and across it): the wide gap is the fingers' reach past the block face plus a margin, the narrow gap
is under it by a margin (so a grasp across that axis must hit a neighbour), but wider than the fingers' half-width overhang.
The block's yaw is drawn, so the jaw has to be turned to the free axis: bodies whose jaw cannot be turned to both block axes
refuse (as regrasp does)."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, add_pedestals, _grasp_z, work_surface
from .library11 import posed
from .library17 import _reach_ok_any


def _finger_footprint(mp, d, xyz, ga, z_top):
    """(reach along the jaw axis, half-width across it) of the open effector's collidable geoms below z_top, about the working
    point, at the top-down pose that puts it at xyz with jaw axis ga. Measured on the model."""
    from movement_law.spec.derive import subtree
    G3 = (float(ga[0]), float(ga[1]), 0.0)
    q, ep, ea = mp.solve_robust(mp.chain_q(d), np.asarray(xyz, float), grip_dir=G3); d2 = posed(mp, d, q, "open"); m = mp.m
    pt = mp.point_pos(d2); a = np.array([ga[0], ga[1], 0.0]); a /= np.linalg.norm(a); s = np.array([-a[1], a[0], 0.0]); J = S = 0.0
    S8 = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    sub = set(subtree(m, mp.eb))
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in sub or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        R = d2.geom_xmat[g].reshape(3, 3); P = d2.geom_xpos[g] + (m.geom_aabb[g][:3] + S8 * m.geom_aabb[g][3:]) @ R.T
        P = P[P[:, 2] <= z_top]
        if not len(P): continue
        J = max(J, float(np.max(np.abs((P - pt) @ a)))); S = max(S, float(np.max(np.abs((P - pt) @ s))))
    return J, S, max(ep, 0.0), ea


def build_clutter(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; hn = p["n_half"]; hz = p["n_half_z"]; mass = p["mass"] * p["_mass_scale"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    if mp0.grip_axis is None: raise RuntimeError("pick_from_clutter needs a two-jaw effector")
    z0 = work_surface(mp0, d0, _grasp_z(mp0, h)); spot = mp0.find_spot(d0, z0 + _grasp_z(mp0, h))
    if spot is None: raise RuntimeError("no top-down reachable spot for the object")
    zg = z0 + _grasp_z(mp0, h); yaw = np.radians(p["yaw_deg"])
    A = np.array([np.cos(yaw), np.sin(yaw)]); B = np.array([-A[1], A[0]])      # A: narrow-gap axis (blocked), B: free axis
    for ax in (A, B):
        if not _reach_ok_any(mp0, d0, (*spot, zg), (*ax, 0.0)): raise RuntimeError("jaw cannot be turned to both block axes here (no roll)")
    Jb, Sb, _, _ = _finger_footprint(mp0, d0, (*spot, zg), B, z0 + 2 * hz)
    ext = Jb - h; mg = p["margin"]                                             # how far the open fingers reach past the block face
    gB = ext + mg; gA = max(p["gap_narrow"], Sb - h + mg)                    # narrow gap: wider than the fingers' side overhang
    if gA > ext - mg: raise RuntimeError(f"open fingers reach {ext:.4f} m past the face and overhang {Sb - h:.4f} m sideways: no gap blocks one axis only")
    obj = spot + p["_dxy"]; q = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    nb = [obj + sg * A * (h + gA + hn) for sg in (1, -1)] + [obj + sg * B * (h + gB + hn) for sg in (1, -1)]
    half_ped = h + gB + 2 * hn + 0.03
    def scene():
        sc = add_pedestals(Scene(body), z0, (spot,), half=half_ped)
        sc.add_box("cube", (obj[0], obj[1], z0 + h), h, mass=mass, friction=(1.2, 0.02, 0.001), quat=q)
        for i, c in enumerate(nb):
            sc.add_box(f"nb{i}", (c[0], c[1], z0 + hz), (hn, hn, hz), mass=p["n_mass"], friction=(0.6, 0.02, 0.001), quat=q, rgba=(0.5, 0.5, 0.55, 1))
        return sc
    mp1, m1, d1 = _probe_manip(body, scene); zg = z0 + _grasp_z(mp1, h); c = max(p["clear"], 2 * hz - h + 0.05); up = p["lift"] + p["lift_extra"]
    gd = dict(grip_dir=(*(A if p.get("axis", "free") == "blocked" else B), 0.0))     # tests: axis="blocked" grasps across the narrow gaps
    wps = [(1.2, (*spot, zg + c), "open", "pre-grasp", gd), (0.9, (*spot, zg), "open", "descend between neighbours", gd), (0.6, None, "close", "grasp"),
           (1.0, (*spot, zg + up), "close", "lift out", gd), (p["hold_s"] + 0.6, None, "close", "hold")]
    plan, worst = _ik_plan(mp1, d1, wps)
    if worst > 5e-3: raise RuntimeError(f"clutter pick unreachable (ik err {worst:.3f})")
    goal = G.ClutterPicked(obj="cube", neighbours=[f"nb{i}" for i in range(4)], lift=p["lift"], hold_s=p["hold_s"], disp_tol=p["disp_tol"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.3, objects=("cube", "nb0", "nb1", "nb2", "nb3"),
                   info=dict(spot=spot.tolist(), surface_z=z0, ik_err=worst, finger_reach_past_face=ext, finger_half_width=Sb, gap_free=gB, gap_narrow=gA, yaw_deg=p["yaw_deg"]))


register(Skill("pick_from_clutter", "extract:object:clutter", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_clutter,
               "pick a block boxed in by four neighbours (gaps on one axis too narrow for the open fingers, measured from the body) and lift it without touching or moving any neighbour",
               "bin picking, grabbing one item from a packed shelf or tray, picking between obstacles",
               defaults=dict(half=0.02, mass=0.05, n_half=0.02, n_half_z=0.025, n_mass=0.05, yaw_deg=30.0, gap_narrow=0.008, margin=0.008, lift=0.03, lift_extra=0.03,
                             clear=0.1, hold_s=1.0, disp_tol=0.005, offset_m=0.003, noise_rad=0.01, mass_frac=0.3, axis="free"),
               perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(yaw_deg=(0.0, 90.0), mass=(0.03, 0.08))))
