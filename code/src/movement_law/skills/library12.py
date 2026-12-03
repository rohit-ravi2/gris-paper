"""Generic skills, twelfth set (step 5, new distinct behaviours; arm form). Same batch layout as library11 (builder + register
with generator ranges + tests/test_mlaw_library12.py vacuity test).
  pivot_object    reorient:object:pivot   push  tip a tall box about its far bottom edge until it leans on a wall
  hook_pull       relocate:object:hook    hook  reach inside an open tray and pull it toward the base by its near wall
  open_door       constrained_rotation:door  grasp  grasp a door's handle post from above and pull it open past an angle
  balance_object  support:object          push  turn the hand palm-up and carry a loose plate resting on it
All placement comes from the model (IK reachability of every path point, robot clearance, measured effector extents)."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, _reach_ok, _key_id
from .library11 import task_spot, effector_lead, _table


def _yawq(u):
    yaw = float(np.arctan2(u[1], u[0])); return (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))


# ------------------------------------------------------------------ pivot a tall box up against a wall
def build_pivot(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, hz, g = p["half_xy"], p["half_z"], p["gap"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    H = 2 * hz; hp = H * p["push_frac"]; th_wall = np.arcsin(min(0.95, g / H)); th_push = min(th_wall - np.radians(3), np.arctan(hx / hz) + np.radians(p["past_tip_deg"]))
    shove = hp * np.sin(th_push) + p["extra"]
    path = lambda xy, u, z0: [(*(xy - u * (hx + 0.05)), z0 + hp + 0.1), (*(xy - u * (hx + 0.05)), z0 + hp), (*(xy + u * (shove - hx)), z0 + hp), (*(xy + u * (shove - hx - 0.05)), z0 + hp + 0.1)]
    surface = lambda xy, u: (xy - u * (hx + 0.05), xy + u * (hx + g + 0.03), hx + 0.1)
    r = task_spot(mp0, d0, path, surface, z_min=p["z_min"], radii=(0.45, 0.5, 0.4, 0.55))
    if r is None: raise RuntimeError("no reachable pivot spot")
    z0, spot, u = r; obj = spot + p["_dxy"]; wc = spot + u * (hx + g + 0.01); wz = (z0 + H + 0.1) / 2
    def scene():
        sc = _table(Scene(body), "table", z0, spot - u * (hx + 0.05), spot + u * (hx + g + 0.02), hx + 0.1)
        sc.add_wall("wall", (wc[0], wc[1], wz), (0.01, 0.1, wz), quat=_yawq(u))
        return sc.add_box("box", (obj[0], obj[1], z0 + hz), (hx, hx, hz), mass=p["mass"] * p["_mass_scale"], friction=(0.9, 0.02, 0.001))
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + max(hp, 0.004 + mp1.tip)
    lead = effector_lead(mp1, d1, (*(spot - u * (hx + 0.05)), zc), u, z_max=z0 + H)
    behind = spot - u * (hx + lead + 0.02); end = spot + u * (shove - hx - lead)
    wps = [(1.2, (*behind, zc + 0.1), "close", "above"), (0.8, (*behind, zc), "close", "lower"), (0.6, (*behind, zc), "close", "dwell"),
           (1.5, (*end, zc), "close", "pivot"), (0.4, (*end, zc), "close", "hold"), (0.8, (*(end - u * 0.05), zc + 0.1), "close", "withdraw")]
    plan, worst = _ik_plan(mp1, d1, wps)
    goal = G.Leaning(obj="box", wall="wall", a_min=p["a_min"], a_max=p["a_max"])
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 1.0, objects=("box",), info=dict(spot=spot.tolist(), ik_err=worst, surface_z=z0, lead=lead, wall_tilt_deg=float(np.degrees(th_wall))))


register(Skill("pivot_object", "reorient:object:pivot", "push", frozenset({"arm", "stable_base"}), build_pivot,
               "push a tall box near its top so it pivots about its far bottom edge and comes to rest leaning on a wall",
               "standing objects up against a support, tilting a box to get under it, propping",
               defaults=dict(half_xy=0.02, half_z=0.06, gap=0.06, push_frac=0.85, past_tip_deg=6.0, extra=0.01, a_min=18.0, a_max=45.0,
                             mass=0.1, z_min=0.0, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(half_z=(0.055, 0.07), mass=(0.05, 0.2))))


# ------------------------------------------------------------------ hook an open tray and pull it toward the base
def build_hook_pull(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, t, wh, dist = p["half"], 0.004, p["wall_h"], p["distance"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zrel = t + 0.004 + mp0.tip + 0.002
    path = lambda xy, u, z0: [(*xy, z0 + zrel + wh + 0.1), (*xy, z0 + zrel), (*(xy - u * dist), z0 + zrel), (*(xy - u * dist), z0 + zrel + wh + 0.1)]
    surface = lambda xy, u: (xy - u * (dist + hx + 0.03), xy + u * (hx + 0.03), hx + 0.03)
    r = task_spot(mp0, d0, path, surface, z_min=p["z_min"], radii=(0.55, 0.6, 0.5, 0.65))
    if r is None: raise RuntimeError("no reachable hook spot")
    z0, spot, u = r; c = spot + p["_dxy"]
    def scene():
        sc = _table(Scene(body), "table", z0, spot - u * (dist + hx + 0.03), spot + u * (hx + 0.03), hx + 0.03)
        return sc.add_tray("tray", (c[0], c[1], z0 + t / 2), (hx, hx), wall_h=wh, t=t, mass=p["mass"] * p["_mass_scale"], quat=_yawq(u))
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + t + 0.004 + mp1.tip + 0.002
    back = effector_lead(mp1, d1, (*spot, zc), -u, z_max=z0 + t + wh)          # the hand's face toward the base hooks the near wall
    start = spot                                                                 # descend at the tray centre (inside, clear of walls)
    end = spot - u * (dist + (hx - t - back))                                    # near wall engaged after hx - t - back, then dist more
    wps = [(1.2, (*start, zc + wh + 0.1), "close", "above"), (0.9, (*start, zc), "close", "reach in"), (0.4, (*start, zc), "close", "dwell"),
           (2.2, (*end, zc), "close", "pull"), (0.3, (*(end + u * 0.006), zc), "close", "ease off"), (0.8, (*(end + u * 0.006), zc + wh + 0.1), "close", "lift out")]
    plan, worst = _ik_plan(mp1, d1, wps)
    tgt = spot - u * dist
    goal = G.ObjectAt(obj="tray", target=(tgt[0], tgt[1], z0 + t / 2), tol=p["tol"], released=True)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.8, objects=("tray",), info=dict(spot=spot.tolist(), target=tgt.tolist(), ik_err=worst, surface_z=z0, back=back))


register(Skill("hook_pull", "relocate:object:hook", "hook", frozenset({"arm", "stable_base"}), build_hook_pull,
               "reach inside an open tray and drag it toward the base by hooking its near wall from the inside",
               "retrieving containers, drawers without handles and items out of reach of a top grasp",
               defaults=dict(half=0.06, wall_h=0.03, distance=0.1, tol=0.025, mass=0.1, z_min=0.0, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(distance=(0.08, 0.12), mass=(0.05, 0.2), wall_h=(0.025, 0.04))))


# ------------------------------------------------------------------ carry an object balanced (ungrasped) on the upturned hand
def _palm_up_ik(mp, q, xyz):
    from movement_law.construct import ik as IK
    q0 = np.array(mp.qref)
    for j, v in zip(mp.joints, q): q0[mp.m.jnt_qposadr[j]] = v
    return IK.solve(mp.m, q0, mp.joints, mp.point, np.asarray(xyz, float), axis=mp.axis, axis_target=(0, 0, 1), iters=400)


def build_balance(body, p, dt, seed, pert):
    import mujoco
    from movement_law.construct.traj import Plan
    from movement_law.spec.derive import subtree
    from .library11 import posed, _geom_box
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h, hz, dist = p["half"], p["half_z"], p["distance"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    L = mp0.reach_length(d0); b = mp0.base_xy(d0); qc = mp0.chain_q(d0); line = None
    for z in p["z_carry"]:
        for rf in (0.45, 0.4, 0.5, 0.35, 0.55):
            for an in (0.0, 0.3, -0.3):
                u = np.array([np.cos(an), np.sin(an)]); tn = np.array([-u[1], u[0]]); P0 = b + rf * L * u - tn * dist / 2; q = qc; qs = []
                for k in range(9):
                    q, ep, ea = _palm_up_ik(mp0, q, (*(P0 + tn * dist * k / 8), z))
                    if ep > 2e-3 or ea > 2e-2: break
                    qs.append(q)
                if len(qs) == 9: line = (P0, tn, z, qs); break
            if line: break
        if line: break
    if line is None: raise RuntimeError("no reachable palm-up carry line")
    P0, tn, zc, qs = line
    d2 = posed(mp0, d0, qs[0], "open"); sub = set(subtree(m0, mp0.eb)); tops = []
    for g in range(m0.ngeom):
        if int(m0.geom_bodyid[g]) in sub and not (m0.geom_contype[g] == 0 and m0.geom_conaffinity[g] == 0):
            c, r = _geom_box(m0, d2, g); tops.append((float(c[2] + r[2]), c[:2].copy(), r[:2].copy()))
    ztop = max(t[0] for t in tops); near = [t for t in tops if t[0] > ztop - 0.01]          # the cradle: geoms within 1 cm of the top
    sxy = np.mean([t[1] for t in near], axis=0)
    def scene():
        return Scene(body).add_box("plate", (sxy[0], sxy[1], ztop + hz + 0.0005), (h, h, hz), mass=p["mass"] * p["_mass_scale"], friction=(1.2, 0.05, 0.001))
    mp1, m1, d1 = _probe_manip(body, scene)
    plan = Plan(np.array(qs[0]), grip0="open").add(p["settle_s"], np.array(qs[0]), "open", "settle")
    for k, q in enumerate(qs[1:], 1): plan.add(p["carry_s"] / 8, np.array(q), "open", f"carry {k}/8")
    plan.add(1.0, np.array(qs[-1]), "open", "hold")
    base_init = make_init(body, rng, p["_noise"]); qa_open = np.array(d2.qpos)
    def init(m, d):
        base_init(m, d)
        for j in range(m.njnt):                                                  # start posed: chain at qs[0], fingers settled open
            if int(m.jnt_bodyid[j]) in sub or j in mp1.joints: d.qpos[m.jnt_qposadr[j]] = qa_open[m0.jnt_qposadr[j]]
        for j in mp1.joints: d.qpos[m.jnt_qposadr[j]] += rng.normal(0, p["_noise"]) if p["_noise"] > 0 else 0.0
        mujoco.mj_forward(m, d)
    goal = G.Carried(obj="plate", distance=dist - p["tol"])
    return Episode(lambda: scene().compile(dt), init, Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.3, objects=("plate",), info=dict(start=P0.tolist(), z_carry=zc, support_z=ztop, cradle_geoms=len(near)))


register(Skill("balance_object", "support:object", "push", frozenset({"arm", "stable_base"}), build_balance,
               "turn the hand palm-up, carry a plate resting loose on it along a line without letting it fall or touch anything else",
               "carrying trays and loose items without a grasp, waiter-style transport",
               defaults=dict(half=0.03, half_z=0.004, mass=0.03, distance=0.15, tol=0.02, z_carry=(0.5, 0.45, 0.55, 0.4), settle_s=0.5, carry_s=3.0,
                             offset_m=0.0, noise_rad=0.005, mass_frac=0.3),
               perturbations=("nominal", "init_noise", "mass"),
               ranges=dict(distance=(0.12, 0.2), mass=(0.01, 0.06), carry_s=(2.5, 3.5))))


# ------------------------------------------------------------------ open a hinged door by its handle
def _post_between(mp, d, q, xy, slack=0.004):
    """True when, at chain pose q with the jaws open, the point xy (a vertical post's axis) lies between the two finger bodies:
    its projection falls inside the finger span and its offset across the jaw line is within slack. Bodies without two
    distinct finger bodies: True (nothing to check)."""
    from .library11 import posed
    from movement_law.spec.derive import subtree as _sub
    m = mp.m; bs = []
    for r in mp.fingers:
        b = int(m.jnt_bodyid[r.joint_id]) if r.joint_id is not None and r.joint_id >= 0 else None
        if b is not None and b not in bs: bs.append(b)
    if len(bs) < 2: bs = [b for b in _sub(m, mp.eb) if b != mp.eb and m.body_jntnum[b] > 0][:2]
    if len(bs) < 2: return True
    d2 = posed(mp, d, q, "open"); f0, f1 = np.array(d2.xpos[bs[0]][:2]), np.array(d2.xpos[bs[1]][:2]); v = f1 - f0; L = float(np.linalg.norm(v))
    if L < 1e-6: return True
    s = float(np.dot(np.asarray(xy, float) - f0, v)) / (L * L); w = np.asarray(xy, float) - f0; off = abs(float(v[0] * w[1] - v[1] * w[0])) / L
    return 0.1 < s < 0.9 and off <= slack + 0.25 * L


def build_open_door(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); W, Hd, ang = p["width"], p["height"], p["angle"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    R = W - 0.015; zg_rel = 0.003 + Hd + 0.006 + mp0.tip            # fingertips just above the panel top
    from .library17 import _palm_room                                  # handle post top under the palm (palms that hang below the
    ph = max(0.016, min(mp0.tip + 0.03, zg_rel + _palm_room(mp0, d0, zg_rel) - 0.006 - (0.003 + Hd)))   # point, Franka -7 cm, otherwise
    # land on the post and spin the door; the post stands on the panel top, and keeps >= 1 cm of grip above the fingertips)
    def arc(xy, u, z0):
        tn = np.array([-u[1], u[0]]); hinge = xy - tn * R; yaw = float(np.arctan2(tn[1], tn[0]))
        return hinge, yaw, [hinge + R * np.array([np.cos(yaw + a), np.sin(yaw + a)]) for a in np.linspace(0.0, ang + p["over"], 7)]
    def path(xy, u, z0):
        _, _, pts = arc(xy, u, z0)
        return [(*pts[0], z0 + zg_rel + 0.1)] + [(*q, z0 + zg_rel) for q in pts] + [(*pts[-1], z0 + zg_rel + 0.1)]
    surface = lambda xy, u: (xy - np.array([-u[1], u[0]]) * R, xy, 0.03)
    r = task_spot(mp0, d0, path, surface, z_min=p["z_min"], radii=(0.5, 0.55, 0.45, 0.6))
    if r is None: raise RuntimeError("no reachable door spot")
    z0, spot, u = r; hinge, yaw, pts = arc(spot, u, z0); hinge = hinge + p["_dxy"]; pts = [q + p["_dxy"] for q in pts]
    def scene():
        sc = _table(Scene(body), "table", z0, hinge - u * 0.05, hinge + u * 0.05, R + 0.05) if z0 > 0 else Scene(body)
        return sc.add_door("door", (hinge[0], hinge[1], z0), width=W, height=Hd, post_h=ph, yaw=yaw, damping=p["damping"] * p["_mass_scale"])
    mp1, m1, d1 = _probe_manip(body, scene)
    zg = z0 + 0.003 + Hd + 0.006 + mp1.tip
    def door_wps(kw):
        wps = [(1.2, (*pts[0], zg + 0.1), "open", "pre-grasp", kw(0)), (0.8, (*pts[0], zg), "open", "descend", kw(0)), (0.6, None, "close", "grasp")]
        wps += [(p["turn_s"] / (len(pts) - 1), (*q, zg), "close", f"pull {i}", kw(i)) for i, q in enumerate(pts[1:], 1)]
        return wps + [(0.5, None, "open", "release"), (0.8, (*pts[-1], zg + 0.1), "open", "retreat", kw(len(pts) - 1))]
    # jaw closing axis along the arc tangent: the pull then bears on a finger face; with the jaws across the tangent the post can
    # slide along the jaw slot (narrow-jaw bodies: the pinch alone cannot drag the door). The slot then points radially, so this
    # needs the effector to track the arc's radius closely: fixed-base arms only (a moving base's tracking error walks the post out
    # of the jaws radially: toy_mobile_manip). Falls back to the free-yaw plan (also when the post would not sit between the jaws).
    als = np.linspace(0.0, ang + p["over"], len(pts)); plan = None
    if not getattr(body, "planar_joints", None):
        plan, worst = _ik_plan(mp1, d1, door_wps(lambda i: dict(grip_dir=(-np.sin(yaw + als[i]), np.cos(yaw + als[i]), 0.0))))
        if worst > 2e-3 or not _post_between(mp1, d1, plan.at(2.0)[0], pts[0]): plan = None
    if plan is None: plan, worst = _ik_plan(mp1, d1, door_wps(lambda i: {}))
    goal = G.AllOf(G.JointRotated(joint="door_hinge", angle=ang, sense=1), G.NoForbiddenContact())
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.5, objects=("door",), info=dict(hinge=hinge.tolist(), ik_err=worst, surface_z=z0))


register(Skill("open_door", "constrained_rotation:door", "grasp", frozenset({"arm", "stable_base"}), build_open_door,
               "grasp a door's upright handle post from above and pull the door around its vertical hinge past an angle, then let go",
               "opening cabinet doors, gates and lids on hinges",
               defaults=dict(width=0.12, height=0.08, angle=0.6, over=0.15, damping=0.05, turn_s=2.4, z_min=0.0, offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(width=(0.1, 0.14), angle=(0.5, 0.8), damping=(0.02, 0.1))))
