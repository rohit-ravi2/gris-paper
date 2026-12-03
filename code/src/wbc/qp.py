"""Whole-body task-space inverse dynamics as one QP per control tick (J1 substrate).

Variables  x = [q̈ (nv), f̃ (3 per support point)],  f = FS · f̃  (FS = M g / n_points, for conditioning).
Torque     τ = (M q̈ + h − Σ J_iᵀ f_i)[actuated] / gear,   h = qfrc_bias − qfrc_passive − qfrc_applied.
Hard constraints
  * floating-base rows of the dynamics (6 equalities)
  * stance feet do not accelerate: J_foot q̈ + J̇_foot q̇ = −K_hold v_foot (6 per stance foot)
  * unilateral normals f_z ≥ f_min ≥ 0 (no pulling) and friction pyramids |f_x|,|f_y| ≤ μ(1−margin)/√2 · f_z
    (inscribed in the true cone, so ‖f_t‖ ≤ μ f_z with margin)
  * vendor torque bounds with the torque–speed envelope (driving side caps at τ(1−|ω|/ω_rated))
  * joint-acceleration bounds |q̈_j| ≤ qdd_max on actuated joints
Tasks (weighted least squares)
  * centroidal: Σ f / M + g = c̈_des  (exact Newton–Euler for the COM; no J̇ needed)
  * pelvis orientation: J_ω q̈ + J̇_ω q̇ = α_des
  * posture on actuated joints, plus small regularisation
Kinematics and dynamics are recomputed (mj_forward) at the start of every tick, before mj_step:
the stale-Jacobian defect of the wb-* programs (`solve_tick` read kinematics after mj_step) cannot recur.
"""
import time

import numpy as np
import mujoco
import osqp
from scipy import sparse

G = 9.80665


def _quat_err(q_ref, q):
    """World-frame rotation vector taking orientation q to q_ref."""
    qi = np.zeros(4)
    mujoco.mju_negQuat(qi, q)
    qe = np.zeros(4)
    mujoco.mju_mulQuat(qe, q_ref, qi)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, qe, 1.0)
    return v


class WBC:
    def __init__(self, S, R, points, feet, mu, *, margin=0.2, f_min=0.0, qdd_max=200.0,
                 w_com=100.0, w_ori=30.0, w_post=1.0, w_reg=1e-4,
                 kp_com=100.0, kd_com=20.0, kp_ori=200.0, kd_ori=28.0, kp_post=100.0, kd_post=20.0, k_hold=40.0,
                 q_ref=None, com_ref=None, pelvis=1, eps=1e-6, hold="soft", w_hold=1e3, w_L=0.0, k_L=4.0,
                 dcm_cmp=False, k_xi=2.0, cmp_cap=None, syn_V=None, w_par=None, w_perp=None, hold_points=False, w_com_z=None):
        self.m = S["m"]
        m = self.m
        if m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
            raise RuntimeError("floating base expected as joint 0")
        self.S, self.R = S, R
        self.points, self.feet = points, list(feet)
        self.stance = set(self.feet)
        self.mu, self.margin = float(mu), float(margin)
        self.mu_p = self.mu * (1.0 - self.margin) / np.sqrt(2.0)
        self.f_min, self.qdd_max = float(f_min), float(qdd_max)
        self.w = dict(com=w_com, ori=w_ori, post=w_post, reg=w_reg)
        self.w_post_ref = float(w_post)
        self.k = dict(kp_com=kp_com, kd_com=kd_com, kp_ori=kp_ori, kd_ori=kd_ori, kp_post=kp_post, kd_post=kd_post, hold=k_hold)
        self.pelvis = int(pelvis)
        # hold="hard": stance feet do not accelerate (equality). hold="soft": the same rows as a weight-w_hold task,
        # so a foot may roll or slip when keeping it still would need pulling or out-of-cone forces (J2 finding:
        # OSQP primal-infeasibility certificates on hard holds concentrate on the hold and force blocks).
        self.hold, self.w_hold = hold, float(w_hold)
        # hold_points: hold each live contact POINT still (3 rows) instead of the whole body (6 rows), so a rolling contact
        # (a knee or a hand on the floor during a get-up) may rotate about its contact without fighting the hold
        self.hold_points = bool(hold_points)
        # w_com_z: a separate weight for the COM height row (None = w_com); a get-up moves the COM in the plane while the
        # height follows the support geometry, so the height is a weak preference there, not a task of the same rank
        self.w_com_z = w_com_z
        # centroidal angular momentum task (step 1 of the momentum-based core): L̇ = Σ (r_i − c) × f_i is exact and
        # linear in the contact forces, so the task L̇ = L̇_des sits on f. L̇_des = −k_L (L − L_ref) + L̇_ff.
        self.w_L, self.k_L = float(w_L), float(k_L)
        self.L_ref = np.zeros(3)
        # DCM-CMP law (momentum-based balance): r_cmp = ξ + (k_xi/ω)(ξ − ξ_ref); COM xy obeys c̈ = ω²(c − r_cmp);
        # the CoP is r_cmp clipped into the support; the remainder becomes L̇ (CMP − CoP = L̇ / (m g) components).
        self.dcm_cmp, self.k_xi = bool(dcm_cmp), float(k_xi)
        self.cmp_cap = cmp_cap
        # synergy-shaped posture: motion along the shared recovery synergies (columns of syn_V, actuated-joint space)
        # costs w_par, motion orthogonal to them costs w_perp. None = isotropic posture task (J1 behaviour).
        self.syn_P = None
        if syn_V is not None:
            Vs = np.asarray(syn_V, float)
            self.syn_P = Vs @ Vs.T
            self.w_par = float(w_par if w_par is not None else self.w["post"])
            self.w_perp = float(w_perp if w_perp is not None else self.w["post"])   # (dx, dy): how far the CMP may leave the CoP (body-derived hip+arm capacity)
        self.Ldot_ff = np.zeros(3)
        self.root = None
        self.nv, self.np_ = m.nv, len(points)
        self.mass = float(np.sum(m.body_mass))
        self.FS = self.mass * G / self.np_
        self.n = self.nv + 3 * self.np_
        self.act_dof = R["dof"]
        self.q_ref = None if q_ref is None else np.asarray(q_ref, float).copy()
        self.com_ref = None if com_ref is None else np.asarray(com_ref, float).copy()
        self.quat_ref = None
        self.eps = eps
        self._prob = None
        self.tau = np.zeros(m.nu)
        self.stats = dict(ticks=0, fail=0, solve_s=0.0, max_solve_s=0.0)
        self.last = {}
        self.extra_tasks = []  # callables (m, d, wbc) -> (A_qdd [k×nv], b [k], weight); for later jobs
        self.swing = None      # dict(body, ref=fn(t)->(p, v, a), quat=ref quaternion, w=weight); set by a stepper
        self.swings = []       # further swing tasks of the same form (several limbs at once, e.g. both hands in a get-up)
        self.cmp_ref = None    # (x, y, ground z) CMP the active step plan holds; None = COM regulation
        self.com_obs = None    # optional fn(d, com, comv) -> (com, comv): sensing delay lives here, not in the task
        self.t = 0.0
        self.w_swing, self.kp_sw, self.kd_sw = 300.0, 400.0, 40.0

    # ------------------------------------------------------------------ kinematics, fresh each tick
    def _jac_point(self, d, body, p_local):
        R = d.xmat[body].reshape(3, 3)
        p = d.xpos[body] + R @ p_local
        jp = np.zeros((3, self.nv))
        mujoco.mj_jac(self.m, d, jp, None, p, body)
        return jp, p

    def _jac_body(self, d, body):
        jp = np.zeros((3, self.nv))
        jr = np.zeros((3, self.nv))
        mujoco.mj_jacBody(self.m, d, jp, jr, body)
        jdp = np.zeros((3, self.nv))
        jdr = np.zeros((3, self.nv))
        mujoco.mj_jacDot(self.m, d, jdp, jdr, d.xpos[body], body)
        return np.vstack([jp, jr]), np.vstack([jdp, jdr])

    def com_state(self, d):
        J = np.zeros((3, self.nv))
        mujoco.mj_jacSubtreeCom(self.m, d, J, 0)
        return np.array(d.subtree_com[0], float), J @ d.qvel, J

    # ------------------------------------------------------------------ the QP
    def _setup(self, P, q, A, l, u):
        self._Pmask = np.triu(np.ones((self.n, self.n), bool))
        Ppat = sparse.csc_matrix(self._Pmask.astype(float))
        self._Pr, self._Pc = Ppat.nonzero()
        order = np.lexsort((self._Pr, self._Pc))
        self._Pr, self._Pc = self._Pr[order], self._Pc[order]
        Apat = sparse.csc_matrix(np.ones(A.shape))
        self._Ar, self._Ac = Apat.nonzero()
        order = np.lexsort((self._Ar, self._Ac))
        self._Ar, self._Ac = self._Ar[order], self._Ac[order]
        Pm = sparse.csc_matrix((P[self._Pr, self._Pc], (self._Pr, self._Pc)), shape=P.shape)
        Am = sparse.csc_matrix((A[self._Ar, self._Ac], (self._Ar, self._Ac)), shape=A.shape)
        self._prob = osqp.OSQP()
        self._prob.setup(Pm, q, Am, l, u, verbose=False, eps_abs=self.eps, eps_rel=self.eps, max_iter=20000,
                         polishing=True, warm_starting=True, adaptive_rho=True)
        self._shape = A.shape

    def solve(self, P, q, A, l, u):
        if self._prob is None or A.shape != self._shape:
            self._setup(P, q, A, l, u)
        else:
            self._prob.update(Px=P[self._Pr, self._Pc], Ax=A[self._Ar, self._Ac], q=q, l=l, u=u)
        res = self._prob.solve(raise_error=False)
        return res

    def build(self, d):
        """Assemble the QP from the CURRENT state of d (caller must have run mj_forward)."""
        m, nv, n, FS = self.m, self.nv, self.n, self.FS
        M = np.zeros((nv, nv))
        mujoco.mj_fullM(m, M, d.qM)
        h = d.qfrc_bias - d.qfrc_passive - d.qfrc_applied
        qd = d.qvel
        # support points (stance feet only carry force)
        Jc, pts = [], []
        for (b, pl) in self.points:
            jp, p = self._jac_point(d, b, pl)
            Jc.append(jp)
            pts.append(p)
        Jc = np.vstack(Jc)  # (3np × nv)
        live = np.repeat([b in self.stance for (b, _) in self.points], 3)
        eq_A, eq_b = [], []
        # floating-base dynamics: M[:6] q̈ − Jc[:, :6]ᵀ FS f̃ = −h[:6]
        eq_A.append(np.hstack([M[:6], -(Jc[:, :6].T * FS)]))
        eq_b.append(-h[:6])
        # stance feet do not accelerate
        hold_A, hold_b = [], []
        if self.hold_points:
            for i, (b, pl) in enumerate(self.points):
                if b not in self.stance:
                    continue
                jp = Jc[3 * i: 3 * i + 3]
                jdp, jdr = np.zeros((3, nv)), np.zeros((3, nv))
                mujoco.mj_jacDot(m, d, jdp, jdr, pts[i], b)
                hold_A.append(np.hstack([jp, np.zeros((3, 3 * self.np_))]))
                hold_b.append(-jdp @ qd - self.k["hold"] * (jp @ qd))
        else:
            for b in sorted(self.stance):
                J6, Jd6 = self._jac_body(d, b)
                v6 = J6 @ qd
                hold_A.append(np.hstack([J6, np.zeros((6, 3 * self.np_))]))
                hold_b.append(-Jd6 @ qd - self.k["hold"] * v6)
        if self.hold == "hard":
            eq_A += hold_A
            eq_b += hold_b
        Aeq = np.vstack(eq_A)
        beq = np.concatenate(eq_b)
        # contact force rows: normal ≥ f_min (stance) or = 0 (swing); four pyramid faces ≤ 0
        rows, lo, hi = [], [], []
        for i in range(self.np_):
            base = nv + 3 * i
            on = live[3 * i]
            r = np.zeros(n); r[base + 2] = 1.0
            rows.append(r); lo.append(self.f_min / FS if on else 0.0); hi.append(np.inf if on else 0.0)
            for ax in (0, 1):
                for sgn in (1.0, -1.0):
                    r = np.zeros(n); r[base + ax] = sgn; r[base + 2] = -self.mu_p
                    rows.append(r); lo.append(-np.inf); hi.append(0.0)
        Af = np.vstack(rows)
        # torques of the actuated dofs, with the torque-speed envelope
        Ma = M[self.act_dof]
        Jca = Jc[:, self.act_dof].T * FS
        gear = self.R["gear"]
        At = np.hstack([Ma, -Jca]) / gear[:, None]
        w = qd[self.act_dof]
        tmax, om = self.R["tau"], self.R["om"]
        cap = tmax * np.clip(1.0 - np.abs(w) / np.maximum(om, 1e-9), 0.0, 1.0)
        t_hi = np.where(w > 0, cap, tmax)
        t_lo = np.where(w < 0, -cap, -tmax)
        ha = h[self.act_dof] / gear
        lo_t, hi_t = t_lo - ha, t_hi - ha
        # joint-acceleration bounds on actuated dofs
        Aa = np.zeros((len(self.act_dof), n)); Aa[np.arange(len(self.act_dof)), self.act_dof] = 1.0
        A = np.vstack([Aeq, Af, At, Aa])
        n6 = 6
        self._blocks = dict(base=(0, n6), hold=(n6, Aeq.shape[0]), force=(Aeq.shape[0], Aeq.shape[0] + Af.shape[0]),
                            torque=(Aeq.shape[0] + Af.shape[0], Aeq.shape[0] + Af.shape[0] + At.shape[0]),
                            qdd=(Aeq.shape[0] + Af.shape[0] + At.shape[0], A.shape[0]))
        l = np.concatenate([beq, lo, lo_t, -self.qdd_max * np.ones(len(self.act_dof))])
        u = np.concatenate([beq, hi, hi_t, self.qdd_max * np.ones(len(self.act_dof))])
        # ---------------- tasks
        P = np.zeros((n, n)); qv = np.zeros(n)

        def add(Ax, bx, wt):
            nonlocal P, qv
            P += wt * Ax.T @ Ax
            qv += -wt * Ax.T @ bx

        com, comv, _ = self.com_state(d)
        if self.com_obs is not None:
            com, comv = self.com_obs(d, com, comv)
        a_com = self.k["kp_com"] * (self.com_ref - com) - self.k["kd_com"] * comv
        self.Ldot_ff = np.zeros(3)
        if self.dcm_cmp and self.cmp_ref is None:
            gz = -self.m.opt.gravity[2]
            stance_pts = np.array([pts[i][:2] for i in range(self.np_) if live[3 * i]])
            ground = float(np.mean([pts[i][2] for i in range(self.np_) if live[3 * i]]))
            w = np.sqrt(gz / max(com[2] - ground, 0.2))
            xi = com[:2] + comv[:2] / w
            xi_ref = self.com_ref[:2]
            r_cmp = xi + (self.k_xi / w) * (xi - xi_ref)
            from balance_law import geom as _G
            hull = _G.hull(stance_pts)
            cop = _G.closest(hull, r_cmp) if hull is not None else r_cmp
            if self.cmp_cap is not None:
                # the trunk and arms can hold the CMP only cap away from the CoP
                r_cmp = cop + np.clip(r_cmp - cop, -np.asarray(self.cmp_cap), np.asarray(self.cmp_cap))
            a_com[:2] = w**2 * (com[:2] - r_cmp)
            mg = self.mass * gz
            self.Ldot_ff = np.array([-mg * (r_cmp[1] - cop[1]), mg * (r_cmp[0] - cop[0]), 0.0])
            self.last_cmp = dict(xi=xi, r_cmp=r_cmp, cop=cop)
        if self.cmp_ref is not None:
            # track the recoverability plan during a step: horizontal COM obeys c̈ = ω²(c − p_plan), the dynamics the
            # plan assumed when it predicted the touchdown DCM (U6); height is still regulated
            w2 = -self.m.opt.gravity[2] / max(com[2] - self.cmp_ref[2], 0.2)
            a_com[:2] = w2 * (com[:2] - self.cmp_ref[:2]) - self.m.opt.gravity[:2]
        Acom = np.zeros((3, n))
        for i in range(self.np_):
            Acom[:, nv + 3 * i: nv + 3 * i + 3] = np.eye(3) * FS / self.mass
        bcom = a_com - self.m.opt.gravity
        if self.w_com_z is not None:
            sz = np.sqrt(self.w_com_z / self.w["com"]); Acom = Acom.copy(); Acom[2] *= sz; bcom = bcom.copy(); bcom[2] *= sz
        add(Acom, bcom, self.w["com"])  # slope situations tilt gravity
        if self.w_L > 0:
            if self.root is None:
                self.root = int(self.pelvis)
            mujoco.mj_subtreeVel(m, d)
            L = np.array(d.subtree_angmom[self.root], float)    # about the robot's COM
            ALf = np.zeros((3, n))
            for i in range(self.np_):
                r = pts[i] - d.subtree_com[self.root]   # true COM (com may be the delay-sensed value)
                S_ = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
                ALf[:, nv + 3 * i: nv + 3 * i + 3] = S_ * FS
            Ldot_des = -self.k_L * (L - self.L_ref) + self.Ldot_ff + getattr(self, "Ldot_ff_plan", np.zeros(3))
            add(ALf, Ldot_des, self.w_L)
            self.last_L = L
        J6, Jd6 = self._jac_body(d, self.pelvis)
        om_p = J6[3:] @ qd
        e = _quat_err(self.quat_ref, d.xquat[self.pelvis])
        alpha = self.k["kp_ori"] * e - self.k["kd_ori"] * om_p
        add(np.hstack([J6[3:], np.zeros((3, 3 * self.np_))]), alpha - Jd6[3:] @ qd, self.w["ori"])
        qpos_a = d.qpos[self.R["qad"]]
        qdd_post = self.k["kp_post"] * (self.q_ref - qpos_a) - self.k["kd_post"] * qd[self.act_dof]
        if self.syn_P is None:
            add(Aa, qdd_post, self.w["post"])
        else:
            Wp = self.w_par * self.syn_P + self.w_perp * (np.eye(len(self.syn_P)) - self.syn_P)
            Wp *= self.w["post"] / max(self.w_post_ref, 1e-9)   # follows any runtime scaling of the posture weight
            P += Aa.T @ Wp @ Aa
            qv += -Aa.T @ Wp @ qdd_post
        if self.hold == "soft":
            for Ah, bh in zip(hold_A, hold_b):
                add(Ah, bh, self.w_hold)
        for sw in ([self.swing] if self.swing is not None else []) + list(self.swings):
            J6s, Jd6s = self._jac_body(d, sw["body"])
            v6 = J6s @ qd
            p_r, v_r, a_r = sw["ref"](self.t)
            a_lin = a_r + self.kp_sw * (p_r - d.xpos[sw["body"]]) + self.kd_sw * (v_r - v6[:3])
            a_ang = self.kp_sw * _quat_err(sw["quat"], d.xquat[sw["body"]]) - self.kd_sw * v6[3:]
            add(np.hstack([J6s, np.zeros((6, 3 * self.np_))]), np.concatenate([a_lin, a_ang]) - Jd6s @ qd, self.w_swing)
        for task in self.extra_tasks:
            Ax, bx, wt = task(m, d, self)
            add(np.hstack([Ax, np.zeros((Ax.shape[0], 3 * self.np_))]) if Ax.shape[1] == nv else Ax, bx, wt)
        P += self.w["reg"] * np.eye(n)
        self.last = dict(M=M, h=h, Jc=Jc, pts=np.array(pts), com=com, comv=comv, live=live)
        return P, qv, A, l, u

    def tick(self, d, t=None):
        """Fresh kinematics, one QP, actuator torques written to d.ctrl. Returns the torque vector."""
        if t is not None:
            self.t = float(t)
        mujoco.mj_forward(self.m, d)
        if self.quat_ref is None:
            self.quat_ref = d.xquat[self.pelvis].copy()
        if self.q_ref is None:
            self.q_ref = d.qpos[self.R["qad"]].copy()
        if self.com_ref is None:
            self.com_ref = np.array(d.subtree_com[0], float).copy()
        self.last_qpos = d.qpos.copy()
        t0 = time.perf_counter()
        P, qv, A, l, u = self.build(d)
        res = self.solve(P, qv, A, l, u)
        dt = time.perf_counter() - t0
        st = self.stats
        st["ticks"] += 1
        st["solve_s"] += dt
        st["max_solve_s"] = max(st["max_solve_s"], dt)
        ok = res.info.status in ("solved", "solved inaccurate") and res.x is not None and np.all(np.isfinite(res.x))
        self.x = res.x if ok else None              # the solution (q̈, normalised contact forces), for diagnostics
        if not ok:
            st["fail"] += 1
            st.setdefault("fail_status", {}).setdefault(str(res.info.status), 0)
            st["fail_status"][str(res.info.status)] += 1
            cert = getattr(res, "prim_inf_cert", None)
            if cert is not None and np.all(np.isfinite(cert)) and np.any(cert):
                w = np.abs(cert) / np.abs(cert).max()
                blk = {k: round(float(w[a:b].sum()), 3) for k, (a, b) in self._blocks.items()}
                st.setdefault("fail_blocks", []).append(dict(t=round(self.t, 4), blocks=blk))
            d.ctrl[self.R["aid"]] = self.tau  # hold the last torque
            return self.tau
        x = res.x
        qdd, f = x[:self.nv], x[self.nv:] * self.FS
        L = self.last
        f = np.where(L["live"], f, 0.0)  # swing-foot forces are 0 by constraint; remove solver-tolerance residue
        # exact unilateral + friction: project each force onto {f_z ≥ f_min, ‖f_t‖ ≤ μ(1−margin) f_z}. OSQP meets the
        # constraints only to eps (≈1e-4 N here); the torques are computed from the projected forces.
        F = f.reshape(-1, 3)
        F[:, 2] = np.where(L["live"][2::3], np.maximum(F[:, 2], self.f_min), 0.0)
        ftn = np.hypot(F[:, 0], F[:, 1])
        cap = self.mu * (1.0 - self.margin) * F[:, 2]
        sc = np.where(ftn > cap, cap / np.maximum(ftn, 1e-12), 1.0)
        F[:, :2] *= sc[:, None]
        f = F.reshape(-1)
        tau_full = L["M"] @ qdd + L["h"] - L["Jc"].T @ f
        tau = tau_full[self.act_dof] / self.R["gear"]
        tau = np.clip(tau, -self.R["tau"], self.R["tau"])
        self.tau = tau
        d.ctrl[self.R["aid"]] = tau
        on = L["live"][2::3]
        fz = f[2::3][on] if on.any() else np.zeros(1)
        ft = np.hypot(f[0::3], f[1::3])[on] if on.any() else np.zeros(1)
        self.last.update(qdd=qdd, f=f, tau=tau, status=str(res.info.status),
                         min_fz=float(fz.min()), cone_res=float(np.max(ft - self.mu * fz)),
                         tau_util=float(np.max(np.abs(tau) / self.R["tau"])), base_res=float(np.max(np.abs(
                             L["M"][:6] @ qdd + L["h"][:6] - L["Jc"][:, :6].T @ f))))
        return tau
