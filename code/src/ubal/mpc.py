"""Momentum core, step 2 (first piece): the 0-step recoverability program with angular momentum as a bounded,
borrowed resource. Used first as a predictor; the same program becomes the executor's plan.

Model (exact centroidal dynamics, constant height):
    c̈ = ω²(c − r_cmp) + g_xy,   r_cmp = p_cop + (L̇_y, −L̇_x)/(m g_z)
Resources (body-derived, from the centroidal momentum matrix A_G at the settled posture):
    |L| ≤ L_max   = Σ_j |A_G[:, j]| ω_rated,j                (hips, waist, arms)
    |∫L| ≤ Θ_max  = Σ_j |A_G[:, j]| Δθ_j                     (range to the joint limit, ≤ 60° tipping rule)
Constraints: p_cop in the support polygon, |c̈| ≤ μ g_z (inscribed square), and at the horizon: ċ = 0, L = 0
(momentum repaid), c inside the support. Objective: minimise the L1 slack on those terminal conditions, i.e. the
gap to "at rest". Gap ≈ 0 means recoverable without a step.
"""
import numpy as np
import mujoco
from scipy.optimize import linprog

from balance_law import geom as G

UPPER = ("hip", "waist", "torso", "shoulder", "elbow", "wrist")


def momentum_budget(S, q, tilt_cap=np.radians(60)):
    """(L_max xy, Θ_max xy) from A_G columns: L contribution of each actuated hip/waist/arm joint per unit speed."""
    m = S["m"]
    d = mujoco.MjData(m)
    J = S["rb"].J
    Lmax = np.zeros(2)
    Th = np.zeros(2)
    for name, info in J.items():
        if not any(k in name for k in UPPER):
            continue
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        dof, qa = m.jnt_dofadr[jid], m.jnt_qposadr[jid]
        d.qpos[:] = q
        d.qvel[:] = 0
        d.qvel[dof] = 1.0
        mujoco.mj_forward(m, d)
        mujoco.mj_subtreeVel(m, d)
        col = np.abs(np.array(d.subtree_angmom[1][:2]))
        lo, hi = m.jnt_range[jid]
        room = min(max(hi - q[qa], q[qa] - lo), tilt_cap)
        Lmax += col * float(info["omega"])
        Th += col * room
    return Lmax, Th


def momentum_budget_stance(S, q, feet, tilt_cap=np.radians(60)):
    """Body-derived angular momentum budget from internal motion, feet planted, COM fixed (feet = foot body ids):
        L_max[a]  = max  e_a · A_G q̇   s.t.  J_feet q̇ = 0, J_com q̇ = 0, |q̇_j| ≤ ω_rated,j (actuated), base free
        Θ_max[a]  = max  e_a · A_G Δq  s.t.  J_feet Δq = 0,  Δq_j within its range (≤ tilt cap)   (linearised)
    A_G is built column by column from mj_subtreeVel at q."""
    m = S["m"]
    d = mujoco.MjData(m)
    nv = m.nv
    A = np.zeros((2, nv))
    for k in range(nv):
        d.qpos[:] = q
        d.qvel[:] = 0
        d.qvel[k] = 1.0
        mujoco.mj_forward(m, d)
        mujoco.mj_subtreeVel(m, d)
        A[:, k] = d.subtree_angmom[1][:2]
    d.qpos[:] = q
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    Jf = []
    for b in feet:
        jp = np.zeros((3, nv)); jr = np.zeros((3, nv))
        mujoco.mj_jacBody(m, d, jp, jr, b)
        Jf += [jp, jr]
    Jcom = np.zeros((3, nv))
    mujoco.mj_jacSubtreeCom(m, d, Jcom, 1)
    # internal motion only: the feet stay planted AND the COM does not move (otherwise "momentum" is just falling)
    Jf = np.vstack(Jf + [Jcom])
    J = S["rb"].J
    vb, rb_ = [(None, None)] * nv, [(None, None)] * nv
    for name, info in J.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        dof, qa = m.jnt_dofadr[jid], m.jnt_qposadr[jid]
        w = float(info["omega"])
        vb[dof] = (-w, w)
        lo, hi = m.jnt_range[jid]
        rb_[dof] = (max(lo - q[qa], -tilt_cap), min(hi - q[qa], tilt_cap))
    out = []
    for bnds in (vb, rb_):
        vals = []
        for a in range(2):
            res = linprog(-A[a], A_eq=Jf, b_eq=np.zeros(len(Jf)), bounds=bnds, method="highs")
            vals.append(-res.fun if res.status == 0 else 0.0)
        out.append(np.array(vals))
    return out[0], out[1]


def recover0(support, c0, v0, w, gz, mass, mu, g_xy=np.zeros(2), Lmax=np.zeros(2), Thmax=np.zeros(2),
             T=2.0, dt=0.02, Ldmax=None, w_centre=0.0):
    """0-step program. Returns (gap, plan). gap is the minimal L1 terminal slack (m, m/s, kg m²/s units mixed but
    each ≈ 0 iff recoverable)."""
    N = int(round(T / dt))
    eq = support["eq"]
    nh = len(eq)
    # variable layout per step k: p(2), Ld(2); states c(2), v(2), L(2), Th(2) for k=0..N; terminal slacks s(8)
    nu, nx = 4, 8
    nvar = N * nu + (N + 1) * nx + 8 * 2 + N * 6 + 2   # + |Ld|, |L|, |p − c| per step; |c_N − centre|

    def ui(k):
        return k * nu

    def xi(k):
        return N * nu + k * nx

    sl0 = N * nu + (N + 1) * nx
    Aeq, beq, Aub, bub = [], [], [], []

    def row():
        return np.zeros(nvar)

    # initial state
    for j, val in enumerate(np.concatenate([c0, v0, np.zeros(2), np.zeros(2)])):
        r = row(); r[xi(0) + j] = 1; Aeq.append(r); beq.append(val)
    mg = mass * gz
    for k in range(N):
        u, x, x1 = ui(k), xi(k), xi(k + 1)
        for a in range(2):
            # a_k = w²(c − p − off) + g, off_x = Ld_y/mg, off_y = −Ld_x/mg
            # v_{k+1} = v + a dt ; c_{k+1} = c + v dt + ½ a dt²
            def acc_terms(r, scale):
                r[x + a] += scale * w**2
                r[u + a] -= scale * w**2
                if a == 0:
                    r[u + 3] -= scale * w**2 / mg
                else:
                    r[u + 2] += scale * w**2 / mg
            r = row(); r[x1 + 2 + a] = 1; r[x + 2 + a] = -1; acc_terms(r, -dt)
            Aeq.append(r); beq.append(g_xy[a] * dt)
            r = row(); r[x1 + a] = 1; r[x + a] = -1; r[x + 2 + a] = -dt; acc_terms(r, -0.5 * dt**2)
            Aeq.append(r); beq.append(0.5 * dt**2 * g_xy[a])
            # L_{k+1} = L + Ld dt ; Th_{k+1} = Th + L dt
            r = row(); r[x1 + 4 + a] = 1; r[x + 4 + a] = -1; r[u + 2 + a] = -dt; Aeq.append(r); beq.append(0)
            r = row(); r[x1 + 6 + a] = 1; r[x + 6 + a] = -1; r[x + 4 + a] = -dt; Aeq.append(r); beq.append(0)
            # friction: |a| ≤ μ g_z (inscribed square)
            for sgn in (1, -1):
                r = row(); acc_terms(r, sgn); Aub.append(r); bub.append(mu * gz / np.sqrt(2) - sgn * g_xy[a])
        # CoP in the support
        for h in range(nh):
            r = row(); r[u] = eq[h, 0]; r[u + 1] = eq[h, 1]; Aub.append(r); bub.append(-eq[h, 2])
    # terminal: c in support (soft), v = 0, L = 0 (soft, slacks ≥ 0 on both signs)
    xN = xi(N)
    for h in range(nh):
        r = row(); r[xN] = eq[h, 0]; r[xN + 1] = eq[h, 1]; r[sl0] = -1; Aub.append(r); bub.append(-eq[h, 2])
    k_s = 1
    for j in (2, 3, 4, 5):
        for sgn in (1, -1):
            r = row(); r[xN + j] = sgn; r[sl0 + k_s] = -1; Aub.append(r); bub.append(0); k_s += 1
    # regularisation (tiny next to the terminal gap): use momentum and edge CoPs only when the goal needs them
    ab0 = sl0 + 16
    for k in range(N):
        u, x = ui(k), xi(k)
        for a in range(2):
            for sgn in (1, -1):
                r = row(); r[u + 2 + a] = sgn; r[ab0 + 6 * k + a] = -1; Aub.append(r); bub.append(0)
                r = row(); r[x + 4 + a] = sgn; r[ab0 + 6 * k + 2 + a] = -1; Aub.append(r); bub.append(0)
                r = row(); r[u + a] = sgn; r[x + a] = -sgn; r[ab0 + 6 * k + 4 + a] = -1; Aub.append(r); bub.append(0)
    bounds = [(None, None)] * nvar
    for k in range(N + 1):
        x = xi(k)
        for a in range(2):
            bounds[x + 4 + a] = (-Lmax[a], Lmax[a])
            bounds[x + 6 + a] = (-Thmax[a], Thmax[a])
    for j in range(16):
        bounds[sl0 + j] = (0, None) if j < 9 else (0, 0)
    for j in range(N * 6):
        bounds[ab0 + j] = (0, None)
    # robust rest: the terminal COM goes to the support centre (a well-posed equilibrium, not the edge)
    cz = ab0 + N * 6
    ctr = support["pts"].mean(axis=0) if "pts" in support else np.zeros(2)
    for a in range(2):
        for sgn in (1, -1):
            r = row(); r[xi(N) + a] = sgn; r[cz + a] = -1; Aub.append(r); bub.append(sgn * ctr[a])
        bounds[cz + a] = (0, None)
    if Ldmax is not None:   # torque-limited momentum rate (measured executor capacity)
        for k in range(N):
            for a in range(2):
                bounds[ui(k) + 2 + a] = (-Ldmax[a], Ldmax[a])
    cost = np.zeros(nvar)
    cost[sl0:sl0 + 9] = [1e3] + [1e2] * 8
    for k in range(N):
        cost[ab0 + 6 * k: ab0 + 6 * k + 2] = 1e-4 * dt   # |L̇|
        cost[ab0 + 6 * k + 2: ab0 + 6 * k + 4] = 1e-3 * dt   # |L|
        cost[ab0 + 6 * k + 4: ab0 + 6 * k + 6] = 1e-1 * dt   # |p − c|
    cost[cz:cz + 2] = w_centre                                 # |c_N − centre| (off by default: tested, worse)
    res = linprog(cost, A_ub=np.array(Aub), b_ub=np.array(bub), A_eq=np.array(Aeq), b_eq=np.array(beq),
                  bounds=bounds, method="highs")
    if res.status != 0:
        return np.inf, None
    x = res.x
    gap = float(x[sl0:sl0 + 9].sum())
    plan = dict(p=x[:N * nu].reshape(N, nu)[:, :2], Ld=x[:N * nu].reshape(N, nu)[:, 2:],
                L=np.array([x[xi(k) + 4: xi(k) + 6] for k in range(N + 1)]),
                c=np.array([x[xi(k): xi(k) + 2] for k in range(N + 1)]),
                v=np.array([x[xi(k) + 2: xi(k) + 4] for k in range(N + 1)]), dt=dt, w=w, g_xy=g_xy)
    return gap, plan


class MomentumBalancer:
    """0-step executor: re-solve recover0 from the current state every `replan` s; the WBC tracks the plan
    (COM: c̈ = ω²(c − r_cmp,plan); angular momentum: L̇_ff = L̇_plan, L_ref = L_plan). No stepping."""

    def __init__(self, ctl, S, facts, situation, replan=0.04, use_momentum=True, budget=None, track_states=True,
                 cop_margin=0.0):
        from ubal.capture import _foot_polys, _poly
        self.ctl, self.S, self.facts = ctl, S, facts
        q = S["q_settled"]
        feet = _foot_polys(facts, S, q)
        self.support = _poly(np.vstack(list(feet.values())))
        if cop_margin > 0:   # a CoP at the very edge is not realisable (the foot rolls first)
            eqs = self.support["eq"].copy()
            eqs[:, 2] += cop_margin * np.linalg.norm(eqs[:, :2], axis=1)   # move every edge inward by the margin
            self.support = dict(self.support, eq=eqs)
        self.Ldmax = None
        if not use_momentum:
            self.Lmax, self.Th = np.zeros(2), np.zeros(2)
        elif budget is not None:   # measured executor capacity: (L_max, Θ_max, L̇_max)
            self.Lmax, self.Th, self.Ldmax = (np.asarray(b, float) for b in budget)
        else:
            self.Lmax, self.Th = momentum_budget_stance(S, q, list(feet))
        self.track_states = track_states
        self.m = S["m"]
        self.gz = abs(self.m.opt.gravity[2])
        self.gxy = np.asarray(self.m.opt.gravity[:2], float)
        self.mu = ctl.mu
        self.replan, self.t_next, self.plan, self.t_plan = replan, 0.0, None, 0.0
        self.n_steps, self.kinds, self.events, self.decision = 0, {}, [], None
        self.gaps = []
        ctl.w_L = max(ctl.w_L, 10.0)
        ctl.w["ori"] = min(ctl.w["ori"], 3.0)
        self.root = 1

    def update(self, d, t):
        ctl = self.ctl
        if t >= self.t_next:
            self.t_next = t + self.replan
            com, comv, _ = ctl.com_state(d)
            mujoco.mj_subtreeVel(self.m, d)
            w = np.sqrt(self.gz / max(com[2], 0.2))
            gap, plan = recover0(self.support, com[:2], comv[:2], w, self.gz, ctl.mass, self.mu, self.gxy,
                                 self.Lmax, self.Th, T=1.5, Ldmax=self.Ldmax)
            self.gaps.append((round(t, 3), None if not np.isfinite(gap) else round(gap, 4)))
            if plan is not None:
                self.plan, self.t_plan, self.w = plan, t, w
        if self.plan is None:
            ctl.cmp_ref = None
            return
        k = min(int((t - self.t_plan) / 0.02), len(self.plan["p"]) - 1)
        p = self.plan["p"][k]
        Ld = self.plan["Ld"][k]
        mg = ctl.mass * self.gz
        cmp = p + np.array([Ld[1], -Ld[0]]) / mg
        ground = 0.0
        if self.track_states:
            # track the planned COM state, not only its input: a = a_plan + Kp (c_plan − c) + Kd (v_plan − v)
            com, comv, _ = ctl.com_state(d)
            pl = self.plan
            tau = (t - self.t_plan) - k * pl["dt"]
            c_p = pl["c"][k] + pl["v"][k] * tau
            v_p = pl["v"][k]
            a_plan = pl["w"] ** 2 * (c_p - cmp) + pl["g_xy"]
            a_des = a_plan + 100.0 * (c_p - com[:2]) + 20.0 * (v_p - comv[:2])
            # express as an equivalent CMP for the WBC's COM law: c̈ = ω²(c − r) + g  ->  r = c − (a − g)/ω²
            cmp = com[:2] - (a_des - pl["g_xy"]) / pl["w"] ** 2
        ctl.cmp_ref = np.array([cmp[0], cmp[1], ground])
        ctl.Ldot_ff_plan = np.array([Ld[0], Ld[1], 0.0])
        ctl.L_ref = np.array([self.plan["L"][k][0], self.plan["L"][k][1], 0.0])
