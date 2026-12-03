"""Generic skills, thirty-third set (toward 150 behaviours: strong distinctness only). New path. MIT licence.

  wall_lift  relocate:object:pinned_lift  pin_slide  press a box against a low-friction wall with the side of the closed effector and
             slide it up the wall off the table, then hold it there; it is never grasped and rests on nothing (only the press holds it up).
             New contact mode (support by a normal force against a fixture, lift by the friction difference effector > wall) and a new
             end state (object aloft without grasp or support). Nearest rows: balance_object (object rides ON the effector, gravity
             into the contact), lift_hold / bimanual_lift (grasp or two-sided squeeze), push_object / square_to_wall (object stays on the
             table)."""
import numpy as np
from movement_law import goals as G
from movement_law.scene import Scene
from .base import Skill, Episode, Lazy, register
from .library import make_init


def _lead_at(mp, d, q, u, z_max):
    """effector_lead measured at a GIVEN chain pose q (the planned pose, jaw yaw included) instead of a fresh free-yaw IK solve:
    how far the closed effector's geoms below z_max reach ahead of the IK point along u (AABBs; meshes straddling z_max by vertex)."""
    from .library11 import posed, _geom_box
    from movement_law.spec.derive import subtree
    d2 = posed(mp, d, q, "close"); m = mp.m; sub = set(subtree(m, mp.eb)); pt = mp.point_pos(d2); u3 = np.array([u[0], u[1], 0.0]); lead = 0.0
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in sub or m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0: continue
        c, r = _geom_box(m, d2, g)
        if c[2] - r[2] > z_max: continue
        if c[2] + r[2] > z_max and int(m.geom_type[g]) == 7:
            k = int(m.geom_dataid[g]); v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            w = d2.geom_xpos[g] + v @ d2.geom_xmat[g].reshape(3, 3).T; w = w[w[:, 2] <= z_max]
            if len(w): lead = max(lead, float(np.max((w - pt) @ u3)))
            continue
        lead = max(lead, float(np.dot(c - pt, u3) + np.dot(r, np.abs(u3))))
    return lead


def build_wall_lift(body, p, dt, seed, pert):
    from .library import _probe_manip, _ik_plan, PlanRunner, push_spot, path_surface, perturb
    from .manip import Manip
    from .library11 import effector_lead
    from .library17 import _palm_room
    import mujoco as mj
    rng = np.random.default_rng(seed); p = perturb(p, pert, rng); h = p["half"]
    mp0, m0, d0 = _probe_manip(body, lambda: Scene(body))
    zrel = max(h, 0.004 + mp0.tip) + 0.002; back = h + 0.04; up = p["lift"] + p["lift_margin"]
    path = lambda xy, u, z0: [(*(xy - u * back), z0 + zrel + 0.1), (*(xy - u * back), z0 + zrel), (*(xy - u * (h - p["press"])), z0 + zrel),
                              (*(xy - u * (h - p["press"])), z0 + zrel + up)]
    z0, spot = push_spot(mp0, d0, h + 0.03, path=path, surface=(0.0, h + 0.03, h + 0.04), radii=(0.45, 0.5, 0.4, 0.55), angles=(0.0,))
    if spot is None: raise RuntimeError("no reachable spot")
    b = mp0.base_xy(d0); u = (spot - b) / np.linalg.norm(spot - b); yu = float(np.arctan2(u[1], u[0])); obj = spot + p["_dxy"] * np.array([0.0, 1.0]) * 0
    wt = 0.02; wc = spot + u * (h + wt); WH = 2 * h + up + p["wall_extra"]      # just above the lifted box top: an arm arriving from above clears it
    def scene():
        sc = Scene(body); path_surface(sc, z0, spot - u * (h + 0.06), spot + u * (h + 0.01), h + 0.05)
        sc.add_wall("wall", (wc[0], wc[1], z0 + WH / 2), (wt, p["wall_w"], WH / 2), quat=(np.cos(yu / 2), 0, 0, np.sin(yu / 2)))
        return sc.add_box("box", (obj[0], obj[1], z0 + h), (h, h, h), mass=p["mass"] * p["_mass_scale"], friction=(p["mu_box"], 0.02, 0.001),
                          quat=(np.cos(yu / 2), 0, 0, np.sin(yu / 2)))
    def model():
        m = scene().compile(dt); g = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "wall")
        m.geom_friction[g] = [p["mu_wall"], 0.005, 0.0001]; return m        # a slippery fixture (contact friction = max of the pair)
    mp1, m1, d1 = _probe_manip(body, scene)
    palm = _palm_room(mp1, d1, z0 + 2 * h + 0.05)
    zc = z0 + max(h, 0.004 + mp1.tip, 2 * h + p["palm_clear"] - palm) + 0.002
    lead = effector_lead(mp1, d1, (*(spot - u * back), zc), u, z_max=z0 + 2 * h)
    behind = spot - u * (back + max(lead, 0.0)); press = spot - u * (h + lead - p["press"])
    wps = [(1.2, (*behind, zc + 0.1), "close", "above"), (0.8, (*behind, zc), "close", "lower"), (0.5, None, "close", "dwell"),
           (1.2, (*press, zc), "close", "pin to the wall"), (0.4, None, "close", "settle"), (p["lift_s"], (*press, zc + up), "close", "slide up"),
           (p["hold_s"] + 0.6, None, "close", "hold")]
    n = np.array([-u[1], u[0], 0.0]); kw = dict(grip_dir=tuple(n))         # jaw axis across the push: both closed fingers bear on the face
    def make_plan(wps):
        plan, worst = _ik_plan(mp1, d1, [w[:4] + (kw,) if w[1] is not None else w for w in wps]) if mp1.grip_axis is not None else (None, np.inf)
        return (plan, worst) if worst <= 2e-3 else _ik_plan(mp1, d1, wps)
    plan, worst = make_plan(wps)
    T_PIN = 1.2 + 0.8 + 0.5 + 1.2 + 0.4
    lead2 = _lead_at(mp1, d1, plan.at(1.2 + 0.8)[0], u, z0 + 2 * h)   # the lead in the PLANNED jaw pose (the plan may turn the jaw), measured
    # behind the box, clear of it (at the pin pose the press overlaps the held object and posed() would shove the fingers)
    if abs(lead2 - lead) > 1e-3:
        lead = lead2; behind = spot - u * (back + max(lead, 0.0)); press = spot - u * (h + lead - p["press"])
        wps = [(1.2, (*behind, zc + 0.1), "close", "above"), (0.8, (*behind, zc), "close", "lower"), wps[2], (1.2, (*press, zc), "close", "pin to the wall"),
               wps[4], (p["lift_s"], (*press, zc + up), "close", "slide up"), wps[6]]
        plan, worst = make_plan(wps)
    # press depth from the physics, not a constant: the normal force must carry the weight through the friction difference,
    # N >= safety * m g / (mu_effector - mu_wall), and the servo turns depth into force through the effector's stiffness along u
    # (same servo/Jacobian model as Manip.stiffness_z). Franka at the fixed 6 mm made ~0.2 N and dropped the box.
    from movement_law.spec.derive import subtree as _sub
    eg = [g for g in range(m1.ngeom) if int(m1.geom_bodyid[g]) in set(_sub(m1, mp1.eb)) and (m1.geom_contype[g] or m1.geom_conaffinity[g])]
    mu_f = max([p["mu_box"]] + [float(m1.geom_friction[g][0]) for g in eg])
    if mu_f - p["mu_wall"] < 0.2: raise RuntimeError(f"effector friction {mu_f:.2f} too close to the wall's {p['mu_wall']}: no lift margin")
    N_req = p["safety"] * p["mass"] * p["_mass_scale"] * 9.81 / (mu_f - p["mu_wall"])
    q_pin = plan.at(T_PIN)[0]; dd = mj.MjData(m1); dd.qpos[:] = d1.qpos
    for j, v in zip(mp1.joints, q_pin): dd.qpos[m1.jnt_qposadr[j]] = v
    mj.mj_forward(m1, dd); jp = np.zeros((3, m1.nv))
    if mp1.point[0] == "site": mj.mj_jacSite(m1, dd, jp, None, mp1.point[1])
    elif mp1.point[0] == "bodypoint":
        wpt = dd.xpos[mp1.point[1]] + dd.xmat[mp1.point[1]].reshape(3, 3) @ np.asarray(mp1.point[2], float); mj.mj_jac(m1, dd, jp, None, wpt, mp1.point[1])
    else: mj.mj_jacBody(m1, dd, jp, None, mp1.point[1])
    sv = mp1.servo; kq = np.where(np.array([t == "position" for t in sv.type]), sv.kp, sv.Mii * sv.w ** 2)
    J = jp[:, sv.dof]; Cm = J @ np.diag(1.0 / np.maximum(kq, 1e-9)) @ J.T; u3 = np.r_[u, 0.0]; k_u = float(1.0 / max(u3 @ Cm @ u3, 1e-12))
    pr = min(max(p["press"], N_req / k_u), p["press_max"])
    if pr > p["press"] + 1e-4:
        press = spot - u * (h + lead - pr)
        wps = wps[:3] + [(1.2, (*press, zc), "close", "pin to the wall"), wps[4], (p["lift_s"], (*press, zc + up), "close", "slide up"), wps[6]]
        plan, worst = make_plan(wps)
    if worst > 2e-3: raise RuntimeError(f"IK misses a waypoint by {worst:.3f} m")
    goal = G.PinnedAloft(obj="box", wall="wall", lift=p["lift"], hold_s=p["hold_s"])
    return Episode(model, make_init(body, rng, p["_noise"]), Lazy(lambda m, d: PlanRunner(Manip(body, m, d), plan)), goal,
                   plan.duration + 0.2, objects=("box",), info=dict(spot=spot.tolist(), ik_err=worst, surface_z=z0, press=pr, lead=lead, k_u=k_u, N_req=N_req, mu_eff=mu_f))


register(Skill("wall_lift", "relocate:object:pinned_lift", "pin_slide", frozenset({"arm", "stable_base"}), build_wall_lift,
               "pin a box against a slippery wall with the side of the closed effector and slide it up off the table, then hold it there (never grasped, resting on nothing)",
               "lifting thin or flat items that cannot be grasped from a surface by sliding them up a wall or fixture",
               defaults=dict(half=0.02, mass=0.03, mu_box=0.1, mu_wall=0.1, press=0.006, press_max=0.03, safety=2.5, lift=0.03, lift_margin=0.025, lift_s=1.5, hold_s=1.0,
                             wall_extra=0.03, wall_w=0.1, palm_clear=0.006, offset_m=0.0, noise_rad=0.01, mass_frac=0.3),
               perturbations=("nominal", "init_noise", "mass"), ranges=dict(mass=(0.02, 0.04), lift=(0.025, 0.04))))
