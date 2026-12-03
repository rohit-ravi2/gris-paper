"""Generic skills, twenty-eighth set (step 5, widened forms; arm). New path.
  shelf_place  relocate:object:enclosure  grasp  side-grasp a block from a ridge, slide it into a cubby (floor, ceiling, side walls,
                                                 back) through its open front, set it down inside, release and withdraw
The cubby is sized from the body: at the place pose (horizontal approach along the reach axis u, jaw axis across it), every
collidable effector geom that ends up inside the cubby (in front of the hand's withdrawal plane), with the jaws open, sets the
interior half-width and height (plus a margin); the ceiling covers the whole block footprint, so a top-down approach cannot reach
the block's place spot. The block rests on narrow ridges (start and cubby floor) so the fingers clear the supports."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner
from .library11 import posed


def _side_pose(mp, d, c, u, v, h, tipback):
    """Working point that puts the fingertips `tipback` past the block centre c along u (horizontal approach u, jaw axis v)."""
    return np.asarray(c, float) - np.r_[u, 0.0] * (mp.tip - tipback)


def _ok(mp, d, xyz, u, jaw):
    q, ep, ea = mp.solve_robust(mp.chain_q(d), np.asarray(xyz, float), approach=(u[0], u[1], 0.0), grip_dir=tuple(jaw))
    return ep <= 2e-3 and ea <= 2e-2, q


def _jaw(u, mode):
    """jaw closing axis for a horizontal approach u: 'lateral' (across u, horizontal) or 'vertical'."""
    return (-u[1], u[0], 0.0) if mode == "lateral" else (0.0, 0.0, 1.0)


def _inside_extent(mp, d, q, c, u, v, front, r_center=0.0):
    """Lateral half-extent (along v) and vertical extents above / below c of the open effector's collidable geoms that lie past the
    plane s = front (s along u from c), at chain pose q."""
    from movement_law.spec.derive import subtree
    d2 = posed(mp, d, q, "open"); m = mp.m; sub = set(subtree(m, mp.eb)); u3 = np.r_[u, 0.0]; v3 = np.r_[v, 0.0]; Lat = Up = Dn = Dc = 0.0
    S8 = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in sub or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        R = d2.geom_xmat[g].reshape(3, 3); P = d2.geom_xpos[g] + (m.geom_aabb[g][:3] + S8 * m.geom_aabb[g][3:]) @ R.T - c
        P = P[P @ u3 >= front]
        if not len(P): continue
        Lat = max(Lat, float(np.max(np.abs(P @ v3)))); Up = max(Up, float(np.max(P[:, 2]))); Dn = max(Dn, float(np.max(-P[:, 2])))
        Pc = P[np.abs(P @ v3) < r_center]
        if len(Pc): Dc = max(Dc, float(np.max(-Pc[:, 2])))
    return Lat, Up, Dn, Dc


def build_shelf(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]; mass = p["mass"] * p["_mass_scale"]; mg = p["margin"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    if mp0.grip_axis is None: raise RuntimeError("shelf_place needs a two-jaw effector")
    L = mp0.reach_length(d0); b = mp0.base_xy(d0); tb = h + p["tip_past"]; res = None
    for zc in p["heights"]:                                                     # block-centre height (ridge tops at zc - h)
        for rf in p["radii"]:
            for a1, a2 in p["angle_pairs"]:
                u1 = np.array([np.cos(a1), np.sin(a1)]); u2 = np.array([np.cos(a2), np.sin(a2)]); v1 = np.array([-u1[1], u1[0]]); v2 = np.array([-u2[1], u2[0]])
                c1 = np.r_[b + u1 * rf * L, zc]; c2 = np.r_[b + u2 * rf * L, zc]
                w1 = _side_pose(mp0, d0, c1, u1, v1, h, tb); w2 = _side_pose(mp0, d0, c2, u2, v2, h, tb)
                for mode in p["jaw_modes"]:
                    pts = [(w2, u2), (w1, u1), (w1 - np.r_[u1, 0] * p["back"], u1), (w1 + np.r_[0, 0, p["lift"]], u1),
                           (w2 - np.r_[u2, 0] * p["back"] + np.r_[0, 0, p["lift"]], u2), (w2 + np.r_[0, 0, p["lift"]], u2), (w2 - np.r_[u2, 0] * p["back"], u2)]
                    qp = None
                    for k, (x, uu) in enumerate(pts):                            # lazy: stop at the first unreachable point
                        o, qq = _ok(mp0, d0, x, uu, _jaw(uu, mode))
                        if not o: break
                        if k == 0: qp = qq
                    else:
                        res = (zc, rf, u1, v1, u2, v2, c1, c2, qp, mode); break
                if res: break
            if res: break
        if res: break
    if res is None: raise RuntimeError("no height / radius where a horizontal side grasp and slide-in solve")
    zc, rf, u1, v1, u2, v2, c1, c2, q_place, mode = res
    front = -(h + p["inset"])                                                   # cubby front plane, s from the block centre (block inset behind it)
    if mode == "lateral":                                                       # fingers beside the block: a central ridge narrower than the block
        rw = h - p["ridge_inset"]; lat, up, dn, dc = _inside_extent(mp0, d0, q_place, c2, u2, v2, front, r_center=rw + 0.002)
        if dc > h - 0.002: raise RuntimeError(f"effector geoms reach {dc:.3f} m below the block centre over the ridge")
        rails = [(0.0, rw)]; hv = h                                             # (centre offset along v, half-width); block half-width along v
    else:                                                                       # fingers above / below: two side rails, a slot for the lower finger
        lat0, up, dn, _ = _inside_extent(mp0, d0, q_place, c2, u2, v2, front); lat = lat0
        slot = lat0 + p["slot_margin"]; hv = max(h, slot + p["rail_w"])       # the block is widened across u (not along the jaw) to sit on the rails
        rails = [(sg * (slot + hv) / 2, (hv - slot) / 2) for sg in (1, -1)]
    W = max(lat, hv) + mg; Hc = max(up, h) + p["lift"] + mg; back = tb + mg  # half-width; ceiling above zc (room to lower from the lift); back wall
    t = p["wall_t"]; q2 = (np.cos(np.arctan2(u2[1], u2[0]) / 2), 0.0, 0.0, np.sin(np.arctan2(u2[1], u2[0]) / 2)); q1 = (np.cos(np.arctan2(u1[1], u1[0]) / 2), 0.0, 0.0, np.sin(np.arctan2(u1[1], u1[0]) / 2))
    zr = zc - h                                                                 # support (ridge / rail) top
    def P(c, u, v, s, l): return np.r_[np.asarray(c[:2]) + u * s + v * l]
    def scene():
        sc = Scene(body); D = back - front
        for i, (off, hw) in enumerate(rails):
            x = P(c1, u1, v1, 0.0, off); sc.add_wall(f"ridge_start{i}", (x[0], x[1], zr / 2), (h, hw, zr / 2), quat=q1)
            x = P(c2, u2, v2, (front + back) / 2, off); sc.add_wall(f"shelf_ridge{i}", (x[0], x[1], zr / 2), (D / 2, hw, zr / 2), quat=q2)
        for nm, sg in (("shelf_left", 1), ("shelf_right", -1)):
            x = P(c2, u2, v2, (front + back) / 2, sg * (W + t / 2)); sc.add_wall(nm, (x[0], x[1], (zc + Hc + t) / 2), (D / 2, t / 2, (zc + Hc + t) / 2), quat=q2)
        x = P(c2, u2, v2, (front + back) / 2, 0.0); sc.add_wall("shelf_ceiling", (x[0], x[1], zc + Hc + t / 2), (D / 2, W + t, t / 2), quat=q2)
        x = P(c2, u2, v2, back + t / 2, 0.0); sc.add_wall("shelf_back", (x[0], x[1], (zc + Hc + t) / 2), (t / 2, W + t, (zc + Hc + t) / 2), quat=q2)
        o = c1[:2] + p["_dxy"]
        return sc.add_box("block", (o[0], o[1], zc), (h, hv, h), mass=mass, friction=(1.2, 0.02, 0.001), quat=q1)
    mp1, m1, d1 = _probe_manip(body, scene)
    w1 = _side_pose(mp1, d1, c1, u1, v1, h, tb); w2 = _side_pose(mp1, d1, c2, u2, v2, h, tb); lz = np.r_[0, 0, p["lift"]]
    o1 = dict(approach=(u1[0], u1[1], 0.0), grip_dir=_jaw(u1, mode)); o2 = dict(approach=(u2[0], u2[1], 0.0), grip_dir=_jaw(u2, mode))
    if p.get("route", "side") == "top":                                         # tests: place top-down at the cubby spot (the ceiling is in the way)
        from .library import _grasp_z
        zt = zc + Hc + t + 0.05 + mp1.tip
        wps = [(1.5, tuple(w1 - np.r_[u1, 0] * p["back"]), "open", "in front of block", o1), (0.8, tuple(w1), "open", "slide fingers round block", o1),
               (0.6, None, "close", "grasp"), (0.8, tuple(w1 + lz * 3), "close", "lift"), (1.5, (*c2[:2], zt), "close", "above cubby"),
               (1.0, (*c2[:2], zc + 0.004 + mp1.tip * 0), "close", "lower top-down"), (0.5, None, "open", "release"), (p["hold_s"] + 0.8, None, "open", "wait")]
    else:
        wa = w1 - np.r_[u1, 0] * p["back"] + np.r_[0, 0, p["above"]]           # come in from above when that pose solves (keeps the hand off the block)
        wps = ([(1.5, tuple(wa), "open", "above, in front of block", o1)] if _ok(mp1, d1, wa, u1, _jaw(u1, mode))[0] else []) + [
               (0.8, tuple(w1 - np.r_[u1, 0] * p["back"]), "open", "in front of block", o1), (0.8, tuple(w1), "open", "slide fingers round block", o1),
               (0.6, None, "close", "grasp"), (0.6, tuple(w1 + lz), "close", "lift off ridge", o1),
               (1.6, tuple(w2 - np.r_[u2, 0] * p["back"] + lz), "close", "in front of cubby", o2), (1.2, tuple(w2 + lz), "close", "slide in", o2),
               (0.6, tuple(w2 + np.r_[0, 0, p["place_dz"]]), "close", "set down", o2), (0.5, None, "open", "release"),
               (1.0, tuple(w2 - np.r_[u2, 0] * p["back"]), "open", "withdraw", o2), (p["hold_s"] + 0.5, None, "open", "wait")]
    plan, worst = _ik_plan(mp1, d1, wps)
    if p.get("route", "side") == "side" and worst > 5e-3: raise RuntimeError(f"shelf plan unreachable (ik err {worst:.3f})")
    goal = G.ShelfPlaced(obj="block", centre=tuple(c2), u=tuple(u2), v=tuple(v2), front=front, back=back, half_w=W, z_floor=zr, z_ceil=zc + Hc,
                         inset=p["inset"] / 2, hold_s=p["hold_s"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.3, objects=("block",),
                   info=dict(jaw_mode=mode, block_half_v=hv, block_z=zc, radius_frac=rf, cubby_half_w=W, cubby_clear_above=Hc, cubby_depth=back - front, ik_err=worst, inside_lat=lat, inside_up=up, inside_dn=dn))


register(Skill("shelf_place", "relocate:object:enclosure", "grasp", frozenset({"arm", "grasp", "stable_base"}), build_shelf,
               "side-grasp a block, slide it through the open front of a cubby sized from the hand (ceiling over the spot), set it down inside, release and withdraw",
               "stocking shelves, putting items into cubbies, racks and cabinets, loading a slot from the front",
               defaults=dict(half=0.02, mass=0.05, margin=0.012, tip_past=0.006, inset=0.01, back=0.08, lift=0.006, above=0.15, place_dz=0.0, ridge_inset=0.004, slot_margin=0.006, rail_w=0.01, jaw_modes=("lateral", "vertical"), wall_t=0.01,
                             heights=(0.15, 0.2, 0.1, 0.25), radii=(0.5, 0.45, 0.55, 0.4), angle_pairs=((0.4, -0.4), (0.5, -0.3), (0.3, -0.5)),
                             hold_s=1.0, offset_m=0.003, noise_rad=0.01, mass_frac=0.3, route="side"),
               perturbations=("nominal", "offset", "init_noise", "mass"), ranges=dict(mass=(0.03, 0.08), half=(0.018, 0.022))))
