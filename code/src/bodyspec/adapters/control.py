"""Spec-derived HOLD controllers for the compile-and-settle smoke test (not a skill, not a construction).

One rule per actuator class, all gains derived from the model (joint-space inertia) and two declared smoke constants:
  position  ctrl = the command whose servo equilibrium is the initial actuator length:
            gain*ctrl + b0 + b1*L0 = 0  ->  ctrl = -(b0 + b1*L0)/gain   (joint OR tendon; clipped to ctrlrange)
  velocity  ctrl = 0
  torque    joint motor: tau = qfrc_bias + M_jj*(WN^2 (q0 - q) - 2 WN qd); ctrl = tau / (gain*gear)  (clipped)
            tendon motor: same in tendon length with the effective tendon inertia
  thrust /  site actuators on a floating root: the 6 x n allocation matrix (site frames x gear, about the root) solved by
  wrench    bounded least squares for  F = M (WP^2 (p0 - p) - 2 WP v) + M g z,  T = I (WA^2 e_R - 2 WA w)
  other     (muscle, adhesion, general) ctrl = 0, reported
  stance    legged floating bodies with torque motors also get a QUASI-STATIC SUPPORT feed-forward (the nleg_sim / W3
            idea, body-general): foot forces f >= 0 (vertical, one point per declared foot) solve the 6 floating-base rows
            of  qfrc_bias = sum_i J_i^T f_i  by non-negative least squares, and every actuated joint adds -J^T f to its
            gravity/bias term. Without it a joint-space hold only carries the legs' own weight (Go2 sank 12 cm, 1st run).
WN = 25 rad/s, WP = 4 rad/s, WA = 12 rad/s: INVENTED smoke constants (declared here, identical for every body, never tuned).
"""
import numpy as np
from . import mjcf as X

WN, WP, WA = 25.0, 4.0, 12.0


def _mj():
    import mujoco
    return mujoco


def _reg_lsq(A, b, lo, hi):
    """Bounded least squares with a small Tikhonov term (STATIC_REG) so null-space splits stay finite."""
    from scipy.optimize import lsq_linear
    lam = STATIC_REG*max(float(np.linalg.norm(A, 2)), 1e-9); n = A.shape[1]
    Aa = np.vstack([A, lam*np.eye(n)]); ba = np.r_[b, np.zeros(n)]
    return lsq_linear(Aa, ba, bounds=(lo, hi), method="bvls" if n <= 200 else "trf").x


def _reg_lsq_scaled(A, b, lo, hi, x_ref=None):
    """Bounded LSQ on column-normalised unknowns (y = x ||a_i||) with Tikhonov STATIC_REG x ||A_s|| toward y_ref = x_ref ||a_i||
    (default 0), so the weight acts on each column's generalized force, not its native unit (activation vs N vs multiplier). HoldM only."""
    from scipy.optimize import lsq_linear
    s = np.linalg.norm(A, axis=0); s[s < 1e-12] = 1.0; As = A/s; n = A.shape[1]
    lam = STATIC_REG*max(float(np.linalg.norm(As, 2)), 1e-9); yr = np.zeros(n) if x_ref is None else np.asarray(x_ref)*s
    with np.errstate(invalid="ignore"): lo_s, hi_s = lo*s, hi*s
    y = lsq_linear(np.vstack([As, lam*np.eye(n)]), np.r_[b, lam*yr], bounds=(lo_s, hi_s), method="bvls" if n <= 200 else "trf").x
    return y/s


def _rotvec(R):
    """Axis-angle vector of rotation matrix R."""
    c = np.clip((np.trace(R) - 1)/2, -1, 1); th = np.arccos(c)
    if th < 1e-9: return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])/(2*np.sin(th))
    return w*th


class Hold:
    def __init__(self, m, d, root_name, feet=None):
        mj = _mj(); self.m = m
        mj.mj_forward(m, d)
        self.root = X.nid(m, "BODY", root_name)
        self.kind = [X.actuator_kind(m, a) for a in range(m.nu)]
        self.ctl = [X.control_class(m, a) for a in range(m.nu)]
        self.trn = [X.transmission(m, a) for a in range(m.nu)]
        self.L0 = np.array(d.actuator_length).copy()
        self.q0 = np.array(d.qpos).copy()
        M = np.zeros((m.nv, m.nv)); mj.mj_fullM(m, M, d.qM); self.M0 = M
        self.fixed = np.zeros(m.nu); self.unsupported = []
        for a in range(m.nu):
            k, c = self.kind[a], self.ctl[a]
            if c == "pid":                               # mujoco.pid plugin: ctrl is the joint setpoint
                self.fixed[a] = self._clip(a, float(self.L0[a]))
            elif c == "position" and k not in ("thrust", "wrench"):
                g = float(m.actuator_gainprm[a][0]); b0, b1 = float(m.actuator_biasprm[a][0]), float(m.actuator_biasprm[a][1])
                u = -(b0 + b1*self.L0[a])/g if g != 0 else 0.0
                self.fixed[a] = self._clip(a, u)
            elif k in ("muscle", "adhesion", "general"):
                self.unsupported.append(X.nm(m, "ACTUATOR", a) or str(a))
        self.sites = [a for a in range(m.nu) if self.kind[a] in ("thrust", "wrench")]
        self.feet = list(feet or [])          # [(body_id, geom_id or -1)] declared feet
        self.fb = None
        fj = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == self.root and int(m.jnt_type[j]) == 0]
        if self.feet and fj and any(k == "torque" for k in self.kind): self.fb = int(m.jnt_dofadr[fj[0]])
        if self.sites:
            fj = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == self.root and int(m.jnt_type[j]) == 0]
            if not fj: raise ValueError("site actuators need a floating root for the hover hold")
            self.fq, self.fv = int(m.jnt_qposadr[fj[0]]), int(m.jnt_dofadr[fj[0]])
            st = X.subtree(m, self.root) + [self.root]; self.mass = float(sum(m.body_mass[b] for b in set(st)))
            self.p0 = np.array(d.xpos[self.root]).copy(); self.R0 = np.array(d.xmat[self.root]).reshape(3, 3).copy()
            self.Ib = M[self.fv + 3:self.fv + 6, self.fv + 3:self.fv + 6].copy()
            self.g = -float(m.opt.gravity[2])

    def _clip(self, a, u):
        m = self.m
        if m.actuator_ctrllimited[a]: return float(np.clip(u, m.actuator_ctrlrange[a][0], m.actuator_ctrlrange[a][1]))
        return float(u)

    def _stance(self, m, d):
        """-J^T f per dof from the quasi-static NNLS support split (zero vector if no feet / not floating)."""
        from scipy.optimize import nnls
        mj = _mj(); Js = []
        for b, g in self.feet:
            p = d.geom_xpos[g] if g >= 0 else d.xpos[b]
            jp = np.zeros((3, m.nv)); mj.mj_jac(m, d, jp, None, p, b); Js.append(jp[2])   # vertical force only
        J = np.array(Js)                                    # nfeet x nv
        base = slice(self.fb, self.fb + 6)
        f, _ = nnls(J[:, base].T, np.array(d.qfrc_bias[base]))
        return -(J.T @ f)

    def __call__(self, m, d):
        u = self.fixed.copy()
        ff = self._stance(m, d) if self.fb is not None else None
        for a in range(m.nu):
            if self.kind[a] != "torque": continue
            g = float(m.actuator_gainprm[a][0]) * float(m.actuator_gear[a][0])
            if g == 0: continue
            if self.trn[a] == "joint":
                j = int(m.actuator_trnid[a][0]); dof = int(m.jnt_dofadr[j]); qa = int(m.jnt_qposadr[j])
                Mjj = self.M0[dof, dof]
                tau = d.qfrc_bias[dof] + Mjj*(WN*WN*(self.q0[qa] - d.qpos[qa]) - 2*WN*d.qvel[dof])
                if ff is not None: tau += ff[dof]
            elif self.trn[a] == "tendon":
                t = int(m.actuator_trnid[a][0]); J = np.array(d.ten_J[t])
                den = float(J @ np.linalg.solve(self.M0 + 1e-9*np.eye(m.nv), J)); meff = 1/den if den > 0 else 0
                tau = meff*(WN*WN*(self.L0[a] - d.ten_length[t]) - 2*WN*float(J @ d.qvel)) + float(J @ d.qfrc_bias)
            else: continue
            u[a] = self._clip(a, tau/g)
        if self.sites: u = self._hover(m, d, u)
        return u

    def _hover(self, m, d, u):
        from scipy.optimize import lsq_linear
        p = d.xpos[self.root]; R = d.xmat[self.root].reshape(3, 3)
        v = d.qvel[self.fv:self.fv + 3]; wb = d.qvel[self.fv + 3:self.fv + 6]
        F = self.mass*(WP*WP*(self.p0 - p) - 2*WP*v) + np.array([0, 0, self.mass*self.g])
        e = R @ _rotvec(R.T @ self.R0)               # world-frame attitude error R -> R0
        T = R @ (self.Ib @ (R.T @ (WA*WA*e) - 2*WA*wb))
        B = np.zeros((6, len(self.sites))); lo = []; hi = []
        for i, a in enumerate(self.sites):
            s = int(m.actuator_trnid[a][0]); Rs = d.site_xmat[s].reshape(3, 3); gear = m.actuator_gear[a]
            gain = float(m.actuator_gainprm[a][0]); f = Rs @ gear[:3]*gain
            B[:3, i] = f; B[3:, i] = Rs @ gear[3:]*gain + np.cross(d.site_xpos[s] - p, f)
            lo.append(m.actuator_ctrlrange[a][0] if m.actuator_ctrllimited[a] else -np.inf)
            hi.append(m.actuator_ctrlrange[a][1] if m.actuator_ctrllimited[a] else np.inf)
        r = lsq_linear(B, np.concatenate([F, T]), bounds=(np.array(lo), np.array(hi)))
        for i, a in enumerate(self.sites): u[a] = float(r.x[i])
        return u


class HoldV2(Hold):
    """Hold v2 (2026-11-23, engineering; NOT the frozen P-B1 controller, which stays `Hold`).

    One body-general change: the feed-forward is a WHOLE-BODY STATIC SOLVE instead of 'joint bias + one vertical point per
    foot'. Unknowns: every joint/tendon actuator's force (torque motors AND position servos), every equality constraint's
    force (joint couplings such as ToddlerBot's gear pairs, connect/weld loops), and a vertical force >= 0 at every CURRENT
    contact point between a declared foot and the world. Equation: qfrc_bias = B^T a + J_eq^T lam + J_c^T f (all nv rows),
    bounded least squares. Then
      torque motor  ctrl = (a + M_jj (WN^2 (q0 - q) - 2 WN qd)/moment) / gain           (joint; tendon via its inertia)
      position servo ctrl = (a - b0 - b1 L0)/gain   (setpoint shifted so the stock servo makes the static force at L0)
    Why: H1 / N1 (flat feet declared as foot bodies) got one point per foot -> 2 collinear points cannot carry a pitch moment,
    the base rows stayed unbalanced and the joint PD sagged; Berkeley Humanoid / ToddlerBot servos held the setpoint with no
    gravity term; ToddlerBot's driven joints load their drives through joint equalities the per-dof bias never saw.
    Same declared constants WN/WP/WA; nothing per body. Falls back to the body-origin points if fewer than 3 foot contacts."""

    def __init__(self, m, d, root_name, feet=None, floor_geom=-1):
        super().__init__(m, d, root_name, feet=feet)
        self.st = set(X.subtree(m, self.root)) | {self.root}
        self.foot_bodies = set()
        for b, g in self.feet: self.foot_bodies |= set(X.subtree(m, b)) | {b}
        self.acts = [a for a in range(m.nu) if self.trn[a] in ("joint", "tendon") and self.kind[a] not in ("thrust", "wrench", "muscle", "adhesion")
                     and (self.kind[a] == "torque" or self.ctl[a] == "position")]
        self.last_residual = None

    def _moment(self, m, d, a):
        row = np.zeros(m.nv); g = float(m.actuator_gear[a][0]); t = int(m.actuator_trnid[a][0])
        if self.trn[a] == "joint": row[int(m.jnt_dofadr[t])] = g
        else: row[:] = g*np.array(d.ten_J[t])
        return row

    def _eq_rows(self, m, d):
        mj = _mj(); R = []
        for e in range(m.neq):
            if not d.eq_active[e]: continue
            t = int(m.eq_type[e]); o1, o2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
            if t == 2:                                     # joint: q1 = poly(q2)
                r = np.zeros(m.nv); r[int(m.jnt_dofadr[o1])] = 1.0
                if o2 >= 0:
                    c = m.eq_data[e]; q2 = d.qpos[int(m.jnt_qposadr[o2])]
                    r[int(m.jnt_dofadr[o2])] -= c[1] + 2*c[2]*q2 + 3*c[3]*q2**2 + 4*c[4]*q2**3
                R.append(r)
            elif t in (0, 1):                              # connect / weld (position rows; weld adds rotation rows)
                site = int(m.eq_objtype[e]) == int(mj.mjtObj.mjOBJ_SITE)
                b1 = int(m.site_bodyid[o1]) if site else o1; b2 = int(m.site_bodyid[o2]) if site else o2
                p1 = d.site_xpos[o1] if site else d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[e][0:3]
                j1 = np.zeros((3, m.nv)); j2 = np.zeros((3, m.nv)); mj.mj_jac(m, d, j1, None, p1, b1); mj.mj_jac(m, d, j2, None, p1, b2)
                R.extend(list(j1 - j2))
                if t == 1:
                    r1 = np.zeros((3, m.nv)); r2 = np.zeros((3, m.nv)); mj.mj_jacBody(m, d, None, r1, b1); mj.mj_jacBody(m, d, None, r2, b2)
                    R.extend(list(r1 - r2))
        return R

    def _contacts(self, m, d):
        mj = _mj(); pts = []
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2); b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 in self.foot_bodies and b2 not in self.st: pts.append((b1, np.array(c.pos)))
            elif b2 in self.foot_bodies and b1 not in self.st: pts.append((b2, np.array(c.pos)))
        if len(pts) < 3 or not self._com_inside(d, [p for _b, p in pts]):   # COM outside the contacts' xy box (e.g. Apollo's
            pts = [(b, d.geom_xpos[g] if g >= 0 else d.xpos[b]) for b, g in self.feet]   # stand keyframe: heel line only) -> v1 points
        rows = []
        for b, p in pts:
            jp = np.zeros((3, m.nv)); mj.mj_jac(m, d, jp, None, p, b); rows.append(jp[2])
        return rows

    def _com_inside(self, d, P):
        P = np.array(P)[:, :2]; c = np.array(d.subtree_com[self.root][:2])
        return bool(np.all(c >= P.min(0) - 1e-3) and np.all(c <= P.max(0) + 1e-3))

    def static(self, m, d):
        from scipy.optimize import lsq_linear
        Ba = [self._moment(m, d, a) for a in self.acts]; Eq = self._eq_rows(m, d); Fc = self._contacts(m, d) if self.feet else []
        cols = Ba + Eq + Fc
        if not cols: return {}
        A = np.array(cols).T; b = np.array(d.qfrc_bias)
        lo = np.r_[np.full(len(Ba) + len(Eq), -np.inf), np.zeros(len(Fc))]; hi = np.full(len(cols), np.inf)
        x = _reg_lsq(A, b, lo, hi) if REG_ON else lsq_linear(A, b, bounds=(lo, hi), lsmr_tol="auto", method="bvls" if A.shape[1] <= 200 else "trf").x
        self.last_residual = float(np.linalg.norm(A @ x - b))
        return {a: float(x[i]) for i, a in enumerate(self.acts)}

    def __call__(self, m, d):
        u = self.fixed.copy(); F = self.static(m, d)
        for a in self.acts:
            g = float(m.actuator_gainprm[a][0])
            if g == 0: continue
            if self.kind[a] == "torque":
                gear = float(m.actuator_gear[a][0])
                if self.trn[a] == "joint":
                    j = int(m.actuator_trnid[a][0]); dof = int(m.jnt_dofadr[j]); qa = int(m.jnt_qposadr[j])
                    pd = self.M0[dof, dof]*(WN*WN*(self.q0[qa] - d.qpos[qa]) - 2*WN*d.qvel[dof])/gear
                else:
                    t = int(m.actuator_trnid[a][0]); J = np.array(d.ten_J[t])
                    den = float(J @ np.linalg.solve(self.M0 + 1e-9*np.eye(m.nv), J)); meff = 1/den if den > 0 else 0
                    pd = meff*(WN*WN*(self.L0[a] - d.ten_length[t]) - 2*WN*float(J @ d.qvel))/gear
                u[a] = self._clip(a, (F.get(a, 0.0) + pd)/g)
            else:                                          # position servo: shift the setpoint
                b0, b1 = float(m.actuator_biasprm[a][0]), float(m.actuator_biasprm[a][1])
                u[a] = self._clip(a, (F.get(a, 0.0) - b0 - b1*self.L0[a])/g)
        if self.sites: u = self._hover(m, d, u)
        return u


STATIC_REG = 1e-4  # INVENTED (declared 2026-11-23, engineering): Tikhonov weight (x ||A||) on the static-solve unknowns; picks the
                   # minimum-norm split where actuators and closed-loop/equality forces trade off (ToddlerBot neck 4-bar: CTRL -> inf)
import os as _os
REG_ON = _os.environ.get("HOLD_REG", "1") == "1"   # engineering switch for A/B diagnosis
HOLDM_SCALED = _os.environ.get("HOLDM_SCALED", "1") == "1"   # engineering switch (A/B diagnosis)
HOLDM_ACTREF = _os.environ.get("HOLDM_ACTREF", "1") == "1"   # Tikhonov target for muscle columns = w x current activation (anti-chatter)
HOLDM_ACTREF_W = float(_os.environ.get("HOLDM_ACTREF_W", "1.0"))   # INVENTED (declared, engineering; A/B 0.5 | 0.8 | 1.0 stood 0.5 | 1.2 | 2.3 s on ms_human): weight of the pull toward the
                                                                    # current activation (smoothness) vs toward 0 (co-contraction creep)
NEAR_CONTACT = 0.01  # INVENTED (declared 2026-11-23, engineering; HoldM only): foot geoms within this floor distance count as predicted contacts
V3_FALLBACK = 0.05   # INVENTED (declared 2026-11-23, engineering): relative static-solve residual above which v3 falls back to v2


class HoldV3(HoldV2):
    """Hold v3 (2026-11-23, engineering; ungraded). HoldV2 + two body-general changes for floating legged bodies:
      base regulation  the static solve's right-hand side adds M[:, base] @ a_base, with
                       a_base = [WP^2 (p0 - p) - 2 WP v ; WA^2 e_R - 2 WA w]  (root position / attitude, the hover gains),
                       so the joints + contacts push the base back toward its start pose. Diagnosis (H1, HoldV2): the joint-space
                       PD stiffness of an ankle is M_jj WN^2 with M_jj ~ the foot's own inertia (a few N m/rad), far below
                       m g h ~ 500 N m/rad. So the static solve makes every pose an equilibrium (neutral) and the body
                       tips slowly backward until the COM leaves the heel (2 s) and it falls (3.3 s).
      friction pyramid each foot contact gets 4 edge directions n +- mu t1, n +- mu t2 (coefficients >= 0, mu = the contact's
                       own friction), so horizontal base forces can be produced.
    Same declared constants WN/WP/WA; nothing per body."""

    def __init__(self, m, d, root_name, feet=None, floor_geom=-1):
        super().__init__(m, d, root_name, feet=feet, floor_geom=floor_geom)
        fj = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == self.root and int(m.jnt_type[j]) == 0]
        self.free = None
        if fj and self.feet:
            self.free = (int(m.jnt_qposadr[fj[0]]), int(m.jnt_dofadr[fj[0]]))
            self.p0 = np.array(d.qpos[self.free[0]:self.free[0] + 3]).copy()
            q = d.qpos[self.free[0] + 3:self.free[0] + 7]; R = np.zeros(9); _mj().mju_quat2Mat(R, q); self.R0b = R.reshape(3, 3).copy()

    def _contacts(self, m, d):
        mj = _mj(); cols = []; pos = []
        for i in range(d.ncon):
            c = d.contact[i]; g1, g2 = int(c.geom1), int(c.geom2); b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if b1 in self.foot_bodies and b2 not in self.st: b, sgn = b1, -1.0
            elif b2 in self.foot_bodies and b1 not in self.st: b, sgn = b2, 1.0
            else: continue
            F = np.array(c.frame).reshape(3, 3); n, t1, t2 = sgn*F[0], F[1], F[2]; mu = float(c.friction[0])
            jp = np.zeros((3, m.nv)); mj.mj_jac(m, d, jp, None, np.array(c.pos), b); pos.append(np.array(c.pos))
            for t in (t1, -t1, t2, -t2):
                cols.append(jp.T @ (n + mu*t))
        if len(cols) < 12 or not self._com_inside(d, pos): return super()._contacts(m, d)
        return cols

    def static(self, m, d):
        if self.free is None: return super().static(m, d)
        from scipy.optimize import lsq_linear
        qa, va = self.free; mj = _mj()
        p = d.qpos[qa:qa + 3]; q = d.qpos[qa + 3:qa + 7]; R = np.zeros(9); mj.mju_quat2Mat(R, q); R = R.reshape(3, 3)
        v = d.qvel[va:va + 3]; w = d.qvel[va + 3:va + 6]                       # free joint: linear world, angular local
        e_loc = _rotvec(R.T @ self.R0b)
        a_base = np.r_[WP*WP*(self.p0 - p) - 2*WP*v, WA*WA*e_loc - 2*WA*w]
        M = np.zeros((m.nv, m.nv)); mj.mj_fullM(m, M, d.qM)
        b = np.array(d.qfrc_bias) + M[:, va:va + 6] @ a_base
        Ba = [self._moment(m, d, a) for a in self.acts]; Eq = self._eq_rows(m, d); Fc = self._contacts(m, d)
        cols = Ba + Eq + Fc; A = np.array(cols).T
        lo = np.r_[np.full(len(Ba) + len(Eq), -np.inf), np.zeros(len(Fc))]; hi = np.full(len(cols), np.inf)
        x = _reg_lsq(A, b, lo, hi) if REG_ON else lsq_linear(A, b, bounds=(lo, hi), method="bvls" if A.shape[1] <= 200 else "trf").x
        res = float(np.linalg.norm(A @ x - b))
        if res > V3_FALLBACK*float(np.linalg.norm(b)):     # the current contacts cannot carry the regulating wrench (e.g. Apollo's
            self.n_fallback = getattr(self, "n_fallback", 0) + 1   # stand keyframe touches only along the heel line): HoldV2 for this tick
            return super().static(m, d)
        self.last_residual = res
        return {a: float(x[i]) for i, a in enumerate(self.acts)}


def _actuator_moment_dense(m, d, a):
    """Row a of the actuator moment matrix (nv), from MuJoCo's own transmission (sparse in MuJoCo >= 3.2; dense fallback)."""
    if hasattr(m, "nJmom") or hasattr(d, "moment_rownnz"):
        row = np.zeros(m.nv); adr, nnz = int(d.moment_rowadr[a]), int(d.moment_rownnz[a])
        row[np.array(d.moment_colind[adr:adr + nnz], int)] = d.actuator_moment[adr:adr + nnz]
        return row
    return np.array(d.actuator_moment[a]).copy()


class HoldM(HoldV3):
    """Hold M (2026-11-23, engineering; ungraded): muscle-capable whole-body static hold, opt-in (smoke hold="vm").
    Changes vs HoldV3, all body-general:
      muscle columns   each muscle actuator a (MuJoCo muscle gain/bias) contributes the column moment_a * gain_a(L, V) with its
                       activation in [ctrlrange] (normally [0, 1]) as the unknown; moment_a * bias_a(L) (passive force) moves to the
                       right-hand side. ctrl = the solved activation (activation dynamics then lag it by the model's own tau).
      reference accel  muscles have no PD channel, so the right-hand side carries M @ a_ref for EVERY dof:
                       root dofs: free joint as HoldV3; slide/hinge roots (e.g. ms_human_700's pelvis tx/ty/tz + 3 hinges) use
                       WP / WA per dof; other independent dofs WN^2 (q0 - q) - 2 WN qd; dofs that are the dependent side (obj1) of a
                       joint equality get 0 (the equality row carries them).
    Same declared constants WN/WP/WA/STATIC_REG/V3_FALLBACK; nothing per body. Other actuator kinds keep the HoldV2 treatment."""

    def __init__(self, m, d, root_name, feet=None, floor_geom=-1):
        super().__init__(m, d, root_name, feet=feet, floor_geom=floor_geom)
        self.mus = [a for a in range(m.nu) if self.ctl[a] == "muscle"]
        self.unsupported = [u for u in self.unsupported if not any(u == (X.nm(m, "ACTUATOR", a) or str(a)) for a in self.mus)]
        dep = {int(m.jnt_dofadr[int(m.eq_obj1id[e])]) for e in range(m.neq) if int(m.eq_type[e]) == 2}
        self.gain_ref = np.full(m.nv, WN); self.free_dofs = set()
        for j in range(m.njnt):
            if int(m.jnt_bodyid[j]) != self.root: continue
            t = int(m.jnt_type[j]); v = int(m.jnt_dofadr[j])
            if t == 0: self.free_dofs |= set(range(v, v + 6))
            elif t == 2: self.gain_ref[v] = WP
            elif t == 3: self.gain_ref[v] = WA
        for v in dep: self.gain_ref[v] = 0.0
        self.floor = int(floor_geom)
        self.foot_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in self.foot_bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.qa_of_dof = np.full(m.nv, -1)
        for j in range(m.njnt):
            if int(m.jnt_type[j]) in (2, 3): self.qa_of_dof[int(m.jnt_dofadr[j])] = int(m.jnt_qposadr[j])

    def _contacts(self, m, d):
        """Friction-pyramid columns at the current foot contacts PLUS predicted contacts: the floor-nearest point of every foot
        collision geom within NEAR_CONTACT of the floor (MuJoCo mj_geomDistance). Diagnosis (ms_human_700 'init'): the keyframe
        touches only at the toes and forefoot, the COM is 8 cm behind them and the heel geom hovers ~4 mm up, so the current-contact
        support cannot carry the weight and the v2/v3 fallback (body-origin points, one 2.5 cm above the floor) is fictitious."""
        mj = _mj()
        if self.floor < 0 or not self.foot_geoms: return HoldV3._contacts(self, m, d)
        cols = []; pos = []
        P = [(int(m.geom_bodyid[g]), np.array(c.pos), np.array(c.frame).reshape(3, 3)[0]*(-1.0 if int(c.geom1) == g else 1.0), float(c.friction[0]))
             for c in d.contact[:d.ncon] for g in (int(c.geom1), int(c.geom2)) if g in self.foot_geoms and self.floor in (int(c.geom1), int(c.geom2))]
        touching = {g for c in d.contact[:d.ncon] for g in (int(c.geom1), int(c.geom2)) if self.floor in (int(c.geom1), int(c.geom2))}
        ft = np.zeros(6)
        for g in self.foot_geoms:
            if g in touching: continue
            dist = mj.mj_geomDistance(m, d, g, self.floor, NEAR_CONTACT, ft)
            if dist < NEAR_CONTACT:
                P.append((int(m.geom_bodyid[g]), ft[:3].copy(), np.array([0.0, 0.0, 1.0]), float(m.geom_friction[g][0])))
        for b, p, n, mu in P:
            t1 = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
            jp = np.zeros((3, m.nv)); mj.mj_jac(m, d, jp, None, p, b); pos.append(p)
            for t in (t1, -t1, t2, -t2): cols.append(jp.T @ (n + mu*t))
        self.last_npred = len(P)
        if len(cols) < 12 or not self._com_inside(d, pos): return HoldV3._contacts(self, m, d)
        return cols

    def _muscle_gb(self, m, d, a):
        mj = _mj(); L, V = float(d.actuator_length[a]), float(d.actuator_velocity[a])
        lr = np.array(m.actuator_lengthrange[a]); acc0 = float(m.actuator_acc0[a])
        g = mj.mju_muscleGain(L, V, lr, acc0, np.array(m.actuator_gainprm[a][:9]))
        bb = mj.mju_muscleBias(L, lr, acc0, np.array(m.actuator_biasprm[a][:9]))
        return float(g), float(bb)

    def static(self, m, d):
        mj = _mj()
        M = np.zeros((m.nv, m.nv)); mj.mj_fullM(m, M, d.qM)
        a_ref = np.zeros(m.nv)
        for v in range(m.nv):
            qa = self.qa_of_dof[v]
            if v in self.free_dofs or qa < 0: continue
            k = self.gain_ref[v]; a_ref[v] = k*k*(self.q0[qa] - d.qpos[qa]) - 2*k*d.qvel[v]
        if self.free is not None:
            qa, va = self.free
            p = d.qpos[qa:qa + 3]; q = d.qpos[qa + 3:qa + 7]; R = np.zeros(9); mj.mju_quat2Mat(R, q); R = R.reshape(3, 3)
            a_ref[va:va + 6] = np.r_[WP*WP*(self.p0 - p) - 2*WP*d.qvel[va:va + 3], WA*WA*_rotvec(R.T @ self.R0b) - 2*WA*d.qvel[va + 3:va + 6]]
        b = np.array(d.qfrc_bias) - np.array(d.qfrc_passive) + M @ a_ref    # joint springs/dampers (biomech models carry them)
        Bm = []; lo_m = []; hi_m = []
        for a in self.mus:
            r = _actuator_moment_dense(m, d, a); g, bb = self._muscle_gb(m, d, a)
            Bm.append(r*g); b = b - r*bb
            lo_m.append(m.actuator_ctrlrange[a][0] if m.actuator_ctrllimited[a] else 0.0)
            hi_m.append(m.actuator_ctrlrange[a][1] if m.actuator_ctrllimited[a] else 1.0)
        Ba = [self._moment(m, d, a) for a in self.acts]; Eq = self._eq_rows(m, d)
        Fc = self._contacts(m, d) if self.feet else []
        cols = Bm + Ba + Eq + Fc
        if not cols: return {}
        A = np.array(cols).T
        lo = np.r_[lo_m, np.full(len(Ba) + len(Eq), -np.inf), np.zeros(len(Fc))]
        hi = np.r_[hi_m, np.full(len(Ba) + len(Eq) + len(Fc), np.inf)]
        x_ref = np.r_[HOLDM_ACTREF_W*np.array(d.act)[[int(m.actuator_actadr[a]) for a in self.mus]] if (HOLDM_ACTREF and m.na) else np.zeros(len(Bm)),
                      np.zeros(len(Ba) + len(Eq) + len(Fc))]
        x = (_reg_lsq_scaled(A, b, lo, hi, x_ref) if HOLDM_SCALED else _reg_lsq(A, b, lo, hi)) if REG_ON else __import__("scipy.optimize", fromlist=["x"]).lsq_linear(A, b, bounds=(lo, hi)).x
        self.last_resvec = A @ x - b; self.last_x = x; self.last_ncols = (len(Bm), len(Ba), len(Eq), len(Fc))
        self.last_residual = float(np.linalg.norm(A @ x - b)); self.last_rel = self.last_residual/max(float(np.linalg.norm(b)), 1e-9)
        out = {a: float(x[i]) for i, a in enumerate(self.mus)}
        out.update({a: float(x[len(Bm) + i]) for i, a in enumerate(self.acts)})
        return out

    def __call__(self, m, d):
        F = self.static(m, d); u = self.fixed.copy()
        for a in self.mus: u[a] = self._clip(a, F.get(a, 0.0))
        for a in self.acts:
            g = float(m.actuator_gainprm[a][0])
            if g == 0: continue
            if self.kind[a] == "torque": u[a] = self._clip(a, F.get(a, 0.0)/(g*float(m.actuator_gear[a][0])))
            else:
                b0, b1 = float(m.actuator_biasprm[a][0]), float(m.actuator_biasprm[a][1])
                u[a] = self._clip(a, (F.get(a, 0.0) - b0 - b1*self.L0[a])/g)
        if self.sites: u = self._hover(m, d, u)
        return u
