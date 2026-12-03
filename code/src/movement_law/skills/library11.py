"""Generic skills, eleventh set (step 5, new distinct behaviours; arm form). One file per batch, each skill = builder + register
with its generator ranges attached + a vacuity test (tests/test_mlaw_library11.py): the layout a skill factory can extend.
  slide_to_edge  relocate:object:edge     sliding  push a flat object until it overhangs a raised table edge (for a grasp)
  sweep          relocate:objects:sweep   sliding  sweep a row of objects into a zone in one stroke
Both put the work on a raised table (the edge must be above the floor) found by the same reachability search as COV-01:
every point of the effector path IK-reachable top-down and the table clear of the robot's own geoms."""
import numpy as np
from movement_law.scene import Scene
from movement_law import goals as G
from .base import Skill, Episode, Lazy, register
from .manip import Manip
from .library import perturb, make_init, _probe_manip, _ik_plan, PlanRunner, WIDE_SPOTS, SURFACE_STEP, SURFACE_MAX, _reach_ok, _surface_clear


def task_spot(mp, d, path, surface, z_min=0.1, radii=None, angles=None):
    """(z0, xy, u) of the lowest table height >= z_min and grid spot where every path(xy, u, z0) point is reachable top-down and the
    table (surface(xy, u) -> (a, b, margin)) clears the robot; None when no candidate works (the builder refuses)."""
    L = mp.reach_length(d); b = mp.base_xy(d); qc = mp.chain_q(d)
    for k in range(int(np.ceil(z_min / SURFACE_STEP - 1e-9)), int(round(SURFACE_MAX / SURFACE_STEP)) + 1):
        z0 = k * SURFACE_STEP
        for rf in radii or WIDE_SPOTS["radii"]:
            for an in angles or WIDE_SPOTS["angles"]:
                u = np.array([np.cos(an), np.sin(an)]); xy = b + rf * L * u
                a_, b_, mg = surface(xy, u)
                if not _surface_clear(mp, d, a_, b_, mg, z0): continue
                if all(_reach_ok(mp, qc, pt) for pt in path(xy, u, z0)): return z0, xy, u
    return None


def posed(mp, d, q, grip="close", settle_s=0.4):
    """MjData with the chain at q and the gripper settled in `grip` (simulated on air; every joint outside the effector subtree
    held kinematically, so a floating base does not fall)."""
    import mujoco
    from movement_law.spec.derive import subtree
    m = mp.m; sub = set(subtree(m, mp.eb)); d2 = mujoco.MjData(m); d2.qpos[:] = mp.qref
    for j, qj in zip(mp.joints, q): d2.qpos[m.jnt_qposadr[j]] = qj
    held = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) not in sub]
    qa = np.array(d2.qpos); d2.ctrl[:] = mp.body.initial_ctrl(m); cmd = mp.close_cmd if grip == "close" else mp.open_cmd
    for _ in range(int(settle_s / m.opt.timestep)):
        for i, v in cmd.items(): d2.ctrl[i] = v
        mujoco.mj_step(m, d2)
        for j in held:
            a, dv = m.jnt_qposadr[j], m.jnt_dofadr[j]; nq = {0: 7, 1: 4}.get(int(m.jnt_type[j]), 1); nv = {0: 6, 1: 3}.get(int(m.jnt_type[j]), 1)
            d2.qpos[a:a + nq] = qa[a:a + nq]; d2.qvel[dv:dv + nv] = 0.0
    mujoco.mj_forward(m, d2); return d2


def _geom_box(m, d, g):
    R = d.geom_xmat[g].reshape(3, 3); ab = m.geom_aabb[g]; return d.geom_xpos[g] + R @ ab[:3], np.abs(R) @ ab[3:]


def effector_lead(mp, d, target, u, z_max=np.inf):
    """how far the effector's own geoms that reach below z_max (the pushed object's top) extend ahead of the IK point along u (m)
    with the point at `target` (top-down, gripper closed): the leading surface that actually touches the object. Measured on the
    model (world AABBs of the effector subtree), never declared."""
    from movement_law.spec.derive import subtree
    q, _, _ = mp.solve(mp.chain_q(d), np.asarray(target, float)); d2 = posed(mp, d, q, "close"); m = mp.m; sub = set(subtree(m, mp.eb))
    pt = mp.point_pos(d2); u3 = np.array([u[0], u[1], 0.0]); lead = 0.0
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in sub or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        c, r = _geom_box(m, d2, g)
        if c[2] - r[2] > z_max: continue
        if c[2] + r[2] > z_max and int(m.geom_type[g]) == 7:
            # a mesh straddling z_max: only its vertices below z_max can touch the object (ALOHA's one-mesh finger is
            # set back near its tip and reaches furthest high up; its box would put the lead at that upper part)
            k = int(m.geom_dataid[g]); v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            w = d2.geom_xpos[g] + v @ d2.geom_xmat[g].reshape(3, 3).T; w = w[w[:, 2] <= z_max]
            if len(w): lead = max(lead, float(np.max((w - pt) @ u3)))
            continue
        lead = max(lead, float(np.dot(c - pt, u3) + np.dot(r, np.abs(u3))))
    return lead


def _table(sc, name, z0, a, b, half_t):
    """a static table top at z0 spanning a -> b (its far edge exactly at b), yawed along a -> b; none at floor level (z0 = 0)."""
    if z0 <= 0: return sc
    v = np.asarray(b, float) - np.asarray(a, float); Lh = float(np.linalg.norm(v)) / 2; yaw = float(np.arctan2(v[1], v[0])); c = (np.asarray(a) + np.asarray(b)) / 2
    return sc.add_wall(name, (c[0], c[1], z0 / 2), (Lh, half_t, z0 / 2), quat=(np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)))


def _push_plan(zc, behind, end, u):
    return [(1.2, (*behind, zc + 0.1), "close", "above"), (0.8, (*behind, zc), "close", "lower"), (0.6, (*behind, zc), "close", "dwell"),
            (2.0, (*end, zc), "close", "push"), (0.3, (*end, zc + 0.03), "close", "unload"), (0.4, (*end, zc + 0.1), "close", "lift"),
            (0.6, (*(end - u * 0.05), zc + 0.1), "close", "withdraw")]


# ------------------------------------------------------------------ slide a flat object to overhang a table edge
def build_slide_to_edge(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); hx, hz, gap, f = p["half_xy"], p["half_z"], p["gap"], p["overhang"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zrel = max(hz, 0.004 + mp0.tip) + 0.002; back = hx + 0.06
    shift = gap + f * 2 * hx                                               # object centre travel: from spot to edge + (f L - hx)
    path = lambda xy, u, z0: [(*(xy - u * (hx + 0.04)), z0 + zrel + 0.1), (*(xy - u * (hx + 0.04)), z0 + zrel), (*(xy + u * (shift - hx + 0.004)), z0 + zrel),
                              (*(xy + u * (shift - hx + 0.004)), z0 + zrel + 0.1)]
    surface = lambda xy, u: (xy - u * back, xy + u * (hx + gap), hx + 0.03)
    r = task_spot(mp0, d0, path, surface, z_min=p["z_min"])
    if r is None: raise RuntimeError("no reachable table edge")
    z0, spot, u = r; edge = spot + u * (hx + gap); obj = spot + p["_dxy"]
    yaw = float(np.arctan2(u[1], u[0]))
    def scene():
        sc = _table(Scene(body), "table", z0, spot - u * back, edge, hx + 0.03)
        return sc.add_box("plate", (obj[0], obj[1], z0 + hz), (hx, hx, hz), mass=p["mass"] * p["_mass_scale"], friction=(0.5, 0.02, 0.001))
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + max(hz, 0.004 + mp1.tip) + 0.002
    lead = effector_lead(mp1, d1, (*(spot - u * (hx + 0.04)), zc), u, z_max=z0 + 2 * hz)            # leading finger face, not the IK point, meets the plate
    behind = spot - u * (hx + lead + 0.015); end = spot + u * (shift - hx - lead)
    plan, worst = _ik_plan(mp1, d1, _push_plan(zc, behind, end, u))
    goal = G.Overhang(obj="plate", edge=tuple(edge), u=tuple(u), length=2 * hx, f_min=p["f_min"], f_max=p["f_max"], z=z0 + hz)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.8, objects=("plate",), info=dict(spot=spot.tolist(), edge=edge.tolist(), yaw=yaw, ik_err=worst, surface_z=z0, lead=lead))


register(Skill("slide_to_edge", "relocate:object:edge", "sliding", frozenset({"arm", "stable_base"}), build_slide_to_edge,
               "push a flat plate across a raised table until it overhangs the edge by a fraction of its length, still resting on the table",
               "picking up flat objects (plates, books, phones) that cannot be grasped from the top",
               defaults=dict(half_xy=0.03, half_z=0.008, gap=0.03, overhang=0.35, f_min=0.2, f_max=0.48, mass=0.08, z_min=0.1,
                             offset_m=0.005, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(half_xy=(0.025, 0.035), overhang=(0.3, 0.4), mass=(0.04, 0.15))))


# ------------------------------------------------------------------ sweep a row of objects into a zone
def build_sweep(body, p, dt, seed, pert):
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h, n, dist = p["half"], int(p["n"]), p["distance"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zrel = max(h, 0.004 + mp0.tip) + 0.002; pitch = 2 * h + p["spacing"]; row = (n - 1) * pitch
    end_off = dist - h + 0.004
    path = lambda xy, u, z0: [(*(xy - u * (h + 0.04)), z0 + zrel + 0.1), (*(xy - u * (h + 0.04)), z0 + zrel), (*(xy + u * end_off), z0 + zrel),
                              (*(xy + u * end_off), z0 + zrel + 0.1)]
    surface = lambda xy, u: (xy - u * (h + 0.05), xy + u * (dist + row + h + 0.03), h + 0.03)
    r = task_spot(mp0, d0, path, surface, z_min=p["z_min"], radii=(0.4, 0.45, 0.35, 0.5, 0.3))
    if r is None: raise RuntimeError("no reachable sweep table")
    z0, spot, u = r; first = spot + p["_dxy"]
    names = [f"item{i}" for i in range(n)]
    def scene():
        sc = _table(Scene(body), "table", z0, spot - u * (h + 0.05), spot + u * (dist + row + h + 0.03), h + 0.03)
        for i, nm in enumerate(names):
            c = first + u * i * pitch
            sc.add_box(nm, (c[0], c[1], z0 + h), h, mass=p["mass"] * p["_mass_scale"], friction=(0.4, 0.02, 0.001), rgba=(0.85, 0.3 + 0.2 * i, 0.2, 1))
        return sc
    mp1, m1, d1 = _probe_manip(body, scene)
    zc = z0 + max(h, 0.004 + mp1.tip) + 0.002
    plan, worst = _ik_plan(mp1, d1, _push_plan(zc, spot - u * (h + 0.04), spot + u * end_off, u))
    center = spot + u * (dist + row / 2)
    goal = G.ObjectsInZone(objs=tuple(names), center=tuple(center), radius=row / 2 + p["zone_margin"], z=z0 + h)
    return Episode(lambda: scene().compile(dt), make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.8, objects=tuple(names), info=dict(spot=spot.tolist(), zone=center.tolist(), ik_err=worst, surface_z=z0))


register(Skill("sweep", "relocate:objects:sweep", "sliding", frozenset({"arm", "stable_base"}), build_sweep,
               "sweep a row of small boxes along a table into a zone with one stroke of the closed effector",
               "clearing a table, gathering parts, pushing items into a bin or onto a tray",
               defaults=dict(half=0.016, n=2, spacing=0.008, distance=0.1, zone_margin=0.035, mass=0.04, z_min=0.0,
                             offset_m=0.004, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "offset", "init_noise", "mass"),
               ranges=dict(half=(0.014, 0.02), distance=(0.09, 0.13), mass=(0.02, 0.08))))
