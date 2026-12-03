"""Per-finger grip strength for multi-finger hands (G1 Dex3, any MuJoCo hand), from the hand's own actuator limits and the ACTUAL
contacts it has with the object. MIT licence.

  r = finger_grip(m, d, finger_joints, obj_body, pivot_point, pivot_axis)

What it computes: the largest friction moment about `pivot_axis` (through `pivot_point`) the hand can resist, over every contact
force distribution the fingers can actually produce. A linear programme over the contact normal forces f_i >= 0:
  - joint limits: for every finger joint j, |sum_i (J_i^T n_i)_j f_i| <= tau_j, where J_i is the contact point's translational
    Jacobian and tau_j the joint's torque limit: the sum over the actuators driving it of |gear| x max |forcerange| (or the
    joint's actuatorfrcrange when set), MINUS the joint's frictionloss (it works against closing). No limit known -> error.
  - balance: the squeeze is internal, so sum_i f_i n_i = 0 and sum_i f_i (x_i - p) x n_i = 0 (6 equations). The held object's
    weight is the load being checked, not a squeeze source.
  - objective: sum_i f_i (mu_i r_i |t_i| + mu_t_i |a . n_i|), where r_i is the contact's distance from the pivot line,
    t_i the in-tangent-plane part of the moment direction a x r_i (friction acts only in the contact's tangent plane), mu_i the
    sliding coefficient and mu_t_i the torsional coefficient (0 when the pair's condim < 4), both by MuJoCo's pair rule
    (priority winner, else element-wise max).
Upper bound in one respect (each contact's friction is assumed to align with the needed moment), with
the real geometry, real contacts and real actuator limits; callers apply their SAFETY factor. For a parallel jaw with two pads on
the jaw axis it reduces to 2 F mu_t (jaw_capacity, v3)."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


def joint_torque_limit(m, j):
    """|torque| a hinge/slide joint's actuators can apply (gear x forcerange, summed over actuators on this joint), minus the
    joint's frictionloss; None when nothing bounds it (an unbounded motor would not be a real spec)."""
    mj = _mj(); lim = 0.0; known = False
    if m.jnt_actfrclimited[j]:
        lim = float(max(abs(m.jnt_actfrcrange[j][0]), abs(m.jnt_actfrcrange[j][1]))); known = True
    else:
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) == int(mj.mjtTrn.mjTRN_JOINT) and int(m.actuator_trnid[a][0]) == j:
                if not m.actuator_forcelimited[a]: return None
                lim += abs(float(m.actuator_gear[a][0])) * float(max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1]))); known = True
    if not known: return None
    return max(0.0, lim - float(m.dof_frictionloss[m.jnt_dofadr[j]]))


def _pair_friction(m, g1, g2):
    p1, p2 = int(m.geom_priority[g1]), int(m.geom_priority[g2])
    if p1 != p2:
        w = g1 if p1 > p2 else g2; fr = m.geom_friction[w]; cd = int(m.geom_condim[w])
    else:
        fr = np.maximum(m.geom_friction[g1], m.geom_friction[g2]); cd = max(int(m.geom_condim[g1]), int(m.geom_condim[g2]))
    return float(fr[0]), (float(fr[1]) if cd >= 4 else 0.0)


def finger_grip(m, d, finger_joints, obj_body, pivot_point, pivot_axis, limits=None):
    """finger_joints: joint ids (or names) of the closing finger chains. obj_body: body id/name of the held object. Contacts are
    read from d (the hand must be touching the object, e.g. after closing in a probe). limits: optional {joint: torque} BELOW the
    spec (e.g. what a controller's close command actually produces); values above the spec raise. Returns dict(tau, contacts,
    f, limits, used, why).

    The held object is not pinned to pivot_point: it turns about whichever axis parallel to pivot_axis resists least. So the
    capacity is max over forces of the MIN over candidate rotation axes (through pivot_point, each contact, each contact pair's
    midpoint and the contacts' centroid, projected on the plane normal to the axis): an LP with an epigraph variable."""
    from scipy.optimize import linprog
    mj = _mj()
    js = [int(m.joint(j).id) if isinstance(j, str) else int(j) for j in finger_joints]
    ob = int(m.body(obj_body).id) if isinstance(obj_body, str) else int(obj_body)
    a = np.asarray(pivot_axis, float); a = a / np.linalg.norm(a); p0 = np.asarray(pivot_point, float)
    tau = {}
    for j in js:
        t = joint_torque_limit(m, j)
        if t is None: raise ValueError(f"joint {m.joint(j).name}: no actuator force limit in the model; refusing to assume one")
        if limits is not None:
            nm = m.joint(j).name; v = limits.get(nm, limits.get(j))
            if v is not None:
                if v > t + 1e-9: raise ValueError(f"joint {nm}: limit {v} above the spec {t}")
                t = float(v)
        tau[j] = t
    fing_bodies = {int(m.jnt_bodyid[j]) for j in js}
    from movement_law.spec.derive import subtree
    hand = set()
    for b in fing_bodies: hand |= set(subtree(m, b))
    cons = []
    for i in range(d.ncon):
        c = d.contact[i]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 == ob and b2 in hand: hg, og, sgn = c.geom2, c.geom1, -1.0
        elif b2 == ob and b1 in hand: hg, og, sgn = c.geom1, c.geom2, 1.0
        else: continue
        n = np.array(c.frame[:3]) * sgn                                   # normal pointing from the hand INTO the object
        cons.append((int(hg), int(og), np.array(c.pos), n))
    if len(cons) < 2: return dict(tau=0.0, contacts=len(cons), why="fewer than two hand-object contacts: no squeeze possible")
    dofs = [int(m.jnt_dofadr[j]) for j in js]
    cols, G, MU = [], [], []
    for hg, og, x, n in cons:
        jp = np.zeros((3, m.nv)); mj.mj_jac(m, d, jp, None, x, int(m.geom_bodyid[hg]))
        cols.append(jp[:, dofs].T @ n); G.append(n); MU.append(_pair_friction(m, hg, og))
    X = [c[2] for c in cons]
    cands = [p0] + list(X) + [(X[i] + X[k]) / 2 for i in range(len(X)) for k in range(i + 1, len(X))] + [np.mean(X, axis=0)]
    def row(c):                                                           # resistance per unit normal force, rotation about the
        out = []                                                          # line through c along a
        for (hg, og, x, n), (mu, mut) in zip(cons, MU):
            r = x - c; r_perp = r - (r @ a) * a; rr = float(np.linalg.norm(r_perp))
            if rr > 1e-9:
                mdir = np.cross(a, r_perp / rr); t_in = mdir - (mdir @ n) * n; tf = float(np.linalg.norm(t_in))
            else: tf = 0.0
            out.append(mu * rr * tf + mut * abs(float(a @ n)))
        return out
    nc = len(cons); Cm = np.array(cols).T                                 # (n_joints, n_contacts)
    A_ub, b_ub = [], []
    for k, j in enumerate(js):
        A_ub.append(list(Cm[k]) + [0.0]); b_ub.append(tau[j]); A_ub.append(list(-Cm[k]) + [0.0]); b_ub.append(tau[j])
    for c in cands: A_ub.append([-v for v in row(c)] + [1.0]); b_ub.append(0.0)       # z <= R_c(f)
    Mo = np.array([np.cross(x - p0, n) for (_, _, x, n) in cons]).T        # the squeeze is internal: no net force AND no net moment
    A_eq = np.hstack([np.vstack([np.array(G).T, Mo]), np.zeros((6, 1))]); b_eq = np.zeros(6)
    cost = np.zeros(nc + 1); cost[-1] = -1.0
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * nc + [(0, None)], method="highs")
    if not res.success: return dict(tau=0.0, contacts=nc, why=f"LP: {res.message}")
    pinned = float(np.array(row(p0)) @ res.x[:nc])
    res = type("R", (), dict(x=res.x[:nc], fun=res.fun))()
    f = res.x
    return dict(tau=float(-res.fun), tau_if_pinned_at_pivot=pinned, candidates=len(cands), contacts=len(cons), f=[round(float(v), 4) for v in f], squeeze_total=float(f.sum()),
                limits={m.joint(j).name: round(tau[j], 4) for j in js},
                used={m.joint(j).name: round(float(Cm[k] @ f), 4) for k, j in enumerate(js)},
                geoms=[m.geom(hg).name for hg, _, _, _ in cons],
                why="max over balanced squeezes within the finger joints' actuator limits of the min friction moment over rotation axes")
