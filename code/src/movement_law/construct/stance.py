"""Legged stance from the spec: hold the start posture on the declared support contacts.

Feed-forward: static support forces f (per contact, vertical, f >= 0) that balance the body's weight and keep the COM moment
zero, found by NNLS (the W3 nleg pattern), mapped to joint torques tau_ff = bias - J_c^T f. Feedback: joint PD with stiffness
k_i = rated_i / compliance (the declared stance compliance, default 0.15 rad at the rated torque) and critical damping on the
joint's effective inertia (its own M_ii plus the body mass share carried at its lever arm to the foot)."""
import numpy as np


def _mj():
    import mujoco
    return mujoco


def lowest_point(m, d, g):
    """World position of the lowest point of geom g at the current pose (sphere, capsule, cylinder, box, ellipsoid, mesh)."""
    c = np.array(d.geom_xpos[g]); R = d.geom_xmat[g].reshape(3, 3); sz = m.geom_size[g]; t = int(m.geom_type[g])
    if t == 2: return c - np.array([0, 0, sz[0]])                                             # sphere
    if t == 3:                                                                                # capsule: lower end of the segment
        ends = [c + R[:, 2] * sz[1], c - R[:, 2] * sz[1]]; e = min(ends, key=lambda p: p[2]); return e - np.array([0, 0, sz[0]])
    if t in (6, 5, 4):                                                                        # box / cylinder / ellipsoid: corners (conservative)
        hs = np.array([sz[0], sz[0] if t == 5 else sz[1], sz[1] if t == 5 else sz[2]])
        pts = [c + R @ (hs * np.array([a, b_, z])) for a in (-1, 1) for b_ in (-1, 1) for z in (-1, 1)]; return min(pts, key=lambda p: p[2])
    if t == 7 and m.geom_dataid[g] >= 0:                                                      # mesh
        mid = int(m.geom_dataid[g]); v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = c + v @ R.T; return np.array(w[int(np.argmin(w[:, 2]))])
    return c - np.array([0, 0, float(m.geom_rbound[g])])


def _x2(a, b): return float(a[0] * b[1] - a[1] * b[0])


def _hull2(P):
    """2-D convex hull (monotone chain), counter-clockwise."""
    P = sorted(set(map(tuple, np.round(np.asarray(P)[:, :2], 6))))
    if len(P) <= 2: return np.array(P)
    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and _x2(np.subtract(h[-1], h[-2]), np.subtract(p, h[-2])) <= 0: h.pop()
            h.append(p)
        return h
    lo = half(P); up = half(P[::-1]); return np.array(lo[:-1] + up[:-1])


def ground_points(m, d, g, tol=0.005):
    """World points of geom g within tol of its lowest point: the patch it stands on (corners of a flat sole, a sphere's bottom)."""
    c = np.array(d.geom_xpos[g]); R = d.geom_xmat[g].reshape(3, 3); sz = m.geom_size[g]; t = int(m.geom_type[g])
    if t == 2: pts = [c - np.array([0, 0, sz[0]])]
    elif t == 3: pts = [e - np.array([0, 0, sz[0]]) for e in (c + R[:, 2] * sz[1], c - R[:, 2] * sz[1])]
    elif t in (6, 5, 4):
        hs = np.array([sz[0], sz[0] if t == 5 else sz[1], sz[1] if t == 5 else sz[2]])
        pts = [c + R @ (hs * np.array([a, b_, z])) for a in (-1, 1) for b_ in (-1, 1) for z in (-1, 1)]
    elif t == 7 and m.geom_dataid[g] >= 0:
        mid = int(m.geom_dataid[g]); v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]; pts = list(c + v @ R.T)
    else: pts = [c - np.array([0, 0, float(m.geom_rbound[g])])]
    pts = np.array(pts); z0 = pts[:, 2].min(); low = pts[pts[:, 2] <= z0 + tol]
    if len(low) > 2:
        h = _hull2(low); low = np.array([np.r_[p, z0] for p in h])
    return low


def foot_patches(m, d, body, tol=0.005):
    """{foot body id: [world contact points]} for the declared support contacts (body or geom contacts): points of the foot's
    collidable geoms within tol of the foot's lowest point."""
    out = {}
    for b, gs in body.support_feet(m):
        if not gs: continue
        P = np.vstack([ground_points(m, d, g, tol) for g in gs]); z0 = P[:, 2].min(); P = P[P[:, 2] <= z0 + tol]
        if len(P) > 2: h = _hull2(P); P = np.array([np.r_[p, z0] for p in h])
        if len(P) > 8: P = P[np.linspace(0, len(P) - 1, 8).round().astype(int)]     # 8 hull points are enough for a sole
        out[b] = P
    return out


def support_polygon_margin(body, m=None, d=None):
    """Signed distance (m) from the COM's floor projection to the edge of the support polygon spanned by every foot patch at the
    initial pose (> 0: inside). A biped with flat soles has a polygon; point or line feet give a degenerate one (-inf)."""
    mj = _mj(); m = m or body.model()
    if d is None:
        d = mj.MjData(m); d.qpos[:] = body.initial_qpos(m); mj.mj_forward(m, d)
    pts = [p for P in foot_patches(m, d, body).values() for p in P]
    if len(pts) < 3: return float("-inf")
    H = _hull2(np.array(pts))
    if len(H) < 3: return float("-inf")
    from movement_law.spec.derive import body_id
    com = d.subtree_com[body_id(m, body.root_body)][:2]; best = float("inf")
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]; e = b - a; n = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-12)   # inward normal (ccw)
        best = min(best, float(np.dot(com - a, n)))
    return best


def foot_point_local(m, d, bid, geoms=None):
    """Body-local position of a foot's contact point: the lowest point over its collidable geoms (or the declared foot geoms) at the
    current pose (Menagerie-style legs carry the foot geom on the shank, whose origin is the joint above it, so the body origin is not the foot)."""
    gs = list(geoms) if geoms else [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid and (m.geom_contype[g] or m.geom_conaffinity[g])]
    if not gs: return np.zeros(3)
    p = min((lowest_point(m, d, g) for g in gs), key=lambda p: p[2])
    R = d.xmat[bid].reshape(3, 3); return R.T @ (p - d.xpos[bid])


def _inside2(H, x):
    best = np.inf
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]; e = b - a; n = np.array([-e[1], e[0]]) / max(1e-12, np.linalg.norm(e))
        best = min(best, float(n @ (x - a)))
    return best


def _project2(H, x):
    """closest point of the convex polygon H (CCW) to x (x outside)."""
    best, bp = np.inf, x
    for i in range(len(H)):
        a, b = H[i], H[(i + 1) % len(H)]; e = b - a; t = float(np.clip((x - a) @ e / max(1e-12, e @ e), 0, 1)); q = a + t * e
        dd = float(np.linalg.norm(x - q))
        if dd < best: best, bp = dd, q
    return bp


def _hull_area(P):
    H = _hull2(np.asarray(P))
    if len(H) < 3: return 0.0
    x, y = H[:, 0], H[:, 1]; return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def foot_point(d, bid, local):
    return d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ local


def leg_joints(m, body, foot_body):
    mj = _mj(); f = foot_body if isinstance(foot_body, (int, np.integer)) else mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, foot_body); root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body); out = []
    b = f
    while b > 0 and b != root:
        out += [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == b and int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))]
        b = int(m.body_parentid[b])
    return out[::-1]


def posture_q(body, m, q_start, dz=0.0, pitch=0.0, steps=8, dx=0.0, dy=0.0, roll=0.0, yaw=0.0, foot_offsets=None):
    """Joint targets that move the base by (dx, dy, dz) and rotate it about its own origin (world-frame yaw * pitch * roll) while every declared foot (its contact point) keeps
    its world position. Solved by continuation (steps warm-started sub-poses) so long legs do not jump to a bad IK branch.
    foot_offsets {foot body id: (dx, dy, dz)} moves that foot's target by a world offset instead (lifting or placing a foot)."""
    mj = _mj(); d = mj.MjData(m); d.qpos[:] = q_start; mj.mj_forward(m, d)
    sf = body.support_feet(m); feet = [b for b, _ in sf]; fgeoms = dict(sf)
    fid = {f: f for f in feet}; loc = {f: foot_point_local(m, d, f, fgeoms[f]) for f in feet}
    fp = {f: np.array(foot_point(d, fid[f], loc[f])) for f in feet}
    off = {f: np.asarray(v, float) for f, v in (foot_offsets or {}).items()}
    root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
    jf = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == root and int(m.jnt_type[j]) == int(mj.mjtJoint.mjJNT_FREE)][0]; a = int(m.jnt_qposadr[jf])
    from movement_law.construct import ik as IK
    q = np.array(q_start); quat0 = np.array(q_start[a + 3:a + 7]); legs = {f: leg_joints(m, body, f) for f in feet}
    pat = foot_patches(m, d, body)
    flat = {f: (_hull_area(pat[fid[f]]) > 1e-4 if fid[f] in pat else False) for f in feet}       # flat soles also keep their attitude
    up_local = {f: d.xmat[fid[f]].reshape(3, 3).T @ np.array([0.0, 0.0, 1.0]) for f in feet}
    for k in range(1, steps + 1):
        s_ = k / steps; q[a + 2] = q_start[a + 2] + dz * s_; q[a] = q_start[a] + dx * s_; q[a + 1] = q_start[a + 1] + dy * s_
        if pitch and not roll and not yaw:
            dq = np.zeros(4); mj.mju_axisAngle2Quat(dq, np.array([0.0, 1.0, 0.0]), pitch * s_); out = np.zeros(4); mj.mju_mulQuat(out, dq, quat0); q[a + 3:a + 7] = out
        elif roll or yaw:
            dq = np.array([1.0, 0, 0, 0])
            for axv, ang in ((np.array([0.0, 0.0, 1.0]), yaw), (np.array([0.0, 1.0, 0.0]), pitch), (np.array([1.0, 0.0, 0.0]), roll)):
                if ang:
                    r_ = np.zeros(4); mj.mju_axisAngle2Quat(r_, axv, ang * s_); t_ = np.zeros(4); mj.mju_mulQuat(t_, dq, r_); dq = t_
            out = np.zeros(4); mj.mju_mulQuat(out, dq, quat0); q[a + 3:a + 7] = out
        worst = 0.0
        for f in feet:
            js = legs[f]
            if not js: continue
            tgt = fp[f] + off[f] * s_ if f in off else fp[f]
            if flat[f]:
                qj, err, ea = IK.solve(m, q, js, ("bodypoint", fid[f], loc[f]), tgt, axis=up_local[f], axis_target=np.array([0.0, 0.0, 1.0]), iters=300, w_axis=0.5)
                err = max(err, 0.1 * ea)                     # 0.01 rad of sole tilt counts as 1 mm
            else:
                qj, err, _ = IK.solve(m, q, js, ("bodypoint", fid[f], loc[f]), tgt, iters=200)
            for j, v in zip(js, qj): q[m.jnt_qposadr[j]] = v
            worst = max(worst, err)
    return q, worst


class Stance:
    def __init__(self, body, m, d, compliance=0.15, zeta=1.0, q_des=None, balance=None):
        mj = _mj(); mj.mj_forward(m, d)
        self.body = body; rows = [r for r in body.actuators(m) if r.transmission == "joint" and r.type in ("torque", "position", "velocity")]
        if not rows: raise RuntimeError("no joint-driven torque/position/velocity actuators (muscle- or tendon-driven body): stance control not supported")
        self.rows = rows; self.idx = [r.index for r in rows]; self.dof = np.array([r.dof for r in rows]); self.qadr = np.array([m.jnt_qposadr[r.joint_id] for r in rows])
        self.q_des = np.array(d.qpos[self.qadr]) if q_des is None else np.asarray(q_des, float)
        self.root = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, body.root_body)
        sf = body.support_feet(m); self.feet = [b for b, _ in sf]; self.foot_geoms = dict(sf)
        self.foot_local = [foot_point_local(m, d, f, self.foot_geoms.get(f)) for f in self.feet]
        # contact points: one per point foot; the patch corners for a flat sole (so two flat feet can hold moments)
        patches = foot_patches(m, d, body); self.pts = []
        for f, loc in zip(self.feet, self.foot_local):
            P = patches.get(f)
            R = d.xmat[f].reshape(3, 3)
            if P is not None and len(P) >= 3 and _hull_area(P) > 1e-4: self.pts += [(f, R.T @ (p - d.xpos[f])) for p in P]
            else: self.pts.append((f, loc))
        sub = [b for b in range(m.nbody) if self._in(m, b, self.root)]
        self.mass = float(sum(m.body_mass[b] for b in sub)); self.gz = float(-m.opt.gravity[2])
        M = np.zeros((m.nv, m.nv)); mj.mj_fullM(m, M, d.qM)
        share = self.mass / max(1, len(self.feet))
        self.k = np.zeros(len(rows)); self.kd = np.zeros(len(rows))
        for i, r in enumerate(rows):
            rated = r.rated if r.rated else 10.0
            self.k[i] = rated / compliance
            jb = int(m.jnt_bodyid[r.joint_id]); anchor = d.xanchor[r.joint_id]
            foot = [f for f in self.feet if self._in(m, f, jb)]
            if foot:
                # support joints carry the body as an inverted pendulum: the stiffness must beat the gravity stiffness
                # (supported mass share) x g x (COM height above the joint), with margin 3, or the stance tips over. Capped where
                # the rated torque is reached at 0.02 rad (no stiffer than the actuator can be).
                h = max(0.0, float(d.subtree_com[self.root][2] - anchor[2]))
                k_g = 3.0 * (self.mass / max(1, len(self.feet))) * self.gz * h
                self.k[i] = min(max(self.k[i], k_g), rated / 0.02)
            if foot:                                             # lever = distance of the foot from the joint AXIS (not its anchor)
                v = foot_point(d, foot[0], self.foot_local[self.feet.index(foot[0])]) - anchor; ax = np.asarray(d.xaxis[r.joint_id])
                lever = float(np.linalg.norm(v - np.dot(v, ax) * ax))
            else: lever = 0.0
            I = M[r.dof, r.dof] + share * lever ** 2
            self.kd[i] = 2 * zeta * np.sqrt(self.k[i] * I)
        self.lo = np.array([r.ctrlrange[0] if r.ctrlrange else -np.inf for r in rows]); self.hi = np.array([r.ctrlrange[1] if r.ctrlrange else np.inf for r in rows])
        self.type = [r.type for r in rows]; self.kp_servo = np.array([r.kp for r in rows]); self.gear = np.array([r.gear or 1.0 for r in rows])
        self.jac = np.zeros((3, m.nv))
        # two-foot stance: capture-point balance. The joint change that shifts the base by (dx, dy) with both feet fixed is found by
        # the posture IK (finite difference, 1 cm); online the base is shifted against the capture point xi = e + v / omega.
        self.balance = (len(self.feet) == 2) if balance is None else bool(balance); self.Jb = None
        if self.balance:
            try:
                q0 = np.array(d.qpos); h = 0.01; cols = []
                for ax in (0, 1):
                    qp, ep_ = posture_q(body, m, q0, dx=h if ax == 0 else 0.0, dy=h if ax == 1 else 0.0, steps=2)
                    qm, em_ = posture_q(body, m, q0, dx=-h if ax == 0 else 0.0, dy=-h if ax == 1 else 0.0, steps=2)
                    # an axis the legs cannot shift along with the soles flat (e.g. no ankle roll) gets no balance action
                    cols.append((qp[self.qadr] - qm[self.qadr]) / (2 * h) if max(ep_, em_) <= 2e-3 else np.zeros(len(self.qadr)))
                if not np.any(cols[0]) and not np.any(cols[1]): raise RuntimeError("base shift infeasible on both axes")
                self.Jb = np.stack(cols, axis=1); self.balance_axes = [bool(np.any(c)) for c in cols]
                self.com_ref = np.array(d.subtree_com[self.root][:2]); hc = max(0.05, float(d.subtree_com[self.root][2]) - float(min(foot_point(d, f, l)[2] for f, l in zip(self.feet, self.foot_local))))
                self.omega = float(np.sqrt(self.gz / hc)); self.kb = 1.0; self.lim = 0.05
                self.jcom = np.zeros((3, m.nv))
            except Exception as ex: self.Jb = None; self.balance_error = f"{type(ex).__name__}: {ex}"

    @staticmethod
    def _in(m, b, r):
        while b > 0 and b != r: b = int(m.body_parentid[b])
        return b == r

    def set_support(self, feet=None, m=None, d=None):
        """Restrict the support-force distribution to these foot bodies (None: every declared foot). A lifted foot carries no load.
        With balance on and (m, d) given, the balance Jacobian is recomputed for the new support: the base shift with the support
        feet fixed and the free feet carried along with the base (single support balances over the one sole)."""
        if not hasattr(self, "pts_all"): self.pts_all = list(self.pts); self.Jb_all = self.Jb
        self.pts = list(self.pts_all) if feet is None else [(f, l) for f, l in self.pts_all if f in set(feet)]
        if not self.balance or m is None or d is None: return
        if feet is None or set(feet) >= set(self.feet): self.Jb = self.Jb_all; return
        free = [f for f in self.feet if f not in set(feet)]; q0 = np.array(d.qpos); h = 0.01; cols = []
        for ax in (0, 1):
            e = np.zeros(3); e[ax] = h
            qp, ep_ = posture_q(self.body, m, q0, dx=e[0], dy=e[1], steps=2, foot_offsets={f: e for f in free})
            qm, em_ = posture_q(self.body, m, q0, dx=-e[0], dy=-e[1], steps=2, foot_offsets={f: -e for f in free})
            cols.append((qp[self.qadr] - qm[self.qadr]) / (2 * h) if max(ep_, em_) <= 2e-3 else np.zeros(len(self.qadr)))
        self.Jb = np.stack(cols, axis=1) if (np.any(cols[0]) or np.any(cols[1])) else None

    def support_forces(self, m, d):
        from scipy.optimize import nnls
        com = d.subtree_com[self.root]; n = len(self.pts)
        A = np.zeros((3, n)); 
        for i, (f, loc) in enumerate(self.pts):
            r = foot_point(d, f, loc) - com; A[0, i] = 1.0; A[1, i] = r[1]; A[2, i] = -r[0]      # sum fz, moment about x (y fz), about y (-x fz)
        w = np.array([self.mass * self.gz, 0.0, 0.0])
        cop = getattr(self, "cop_des", None)
        if cop is not None:                    # BIP-01 fix: a commanded centre of pressure (capture-point law) instead of the COM's projection
            w[1] = self.mass * self.gz * (cop[1] - com[1]); w[2] = -self.mass * self.gz * (cop[0] - com[0])
        # equilibrium (weighted) + a small ridge: the most even non-negative load split (several points per sole make it non-unique)
        W = 1e3; lam = 1e-2 * self.mass * self.gz / max(1, n)
        Aa = np.vstack([W * A, np.sqrt(1e-6) * np.eye(n)]); wa = np.concatenate([W * w, np.zeros(n)])
        f, _ = nnls(Aa, wa, maxiter=50 * n + 100); return f

    def tau_ff(self, m, d):
        mj = _mj(); f = self.support_forces(m, d); from movement_law.construct.servo import static_bias; tau = np.array(static_bias(m, d))
        for fz, (b, loc) in zip(f, self.pts):
            mj.mj_jac(m, d, self.jac, None, foot_point(d, b, loc), b); tau -= self.jac[2] * fz
        return tau[self.dof]

    def shift(self, m, d):
        """Joint-target offset of the capture-point balance (zero for bodies with >= 3 feet)."""
        if self.Jb is None: return 0.0
        mj = _mj(); mj.mj_jacSubtreeCom(m, d, self.jcom, self.root)
        e = d.subtree_com[self.root][:2] - self.com_ref; v = (self.jcom @ d.qvel)[:2]
        delta = np.clip(-self.kb * (e + v / self.omega), -self.lim, self.lim)
        return self.Jb @ delta

    def enable_cop(self, k_xi=3.0, margin=0.01, kb=None):
        """BIP-01 fix (g1-ports, 2026-11-27): capture-point control through the centre of pressure, for single support on a biped.
        Each step: capture point xi = c + v / omega; commanded CoP p = xi + (k_xi / omega) (xi - xi_ref), xi_ref = the balance COM
        reference, clamped into the support soles' hull shrunk by `margin`; the support forces then put the CoP there (ankle
        torque), so xi converges to xi_ref at rate k_xi (xi' = omega (xi - p) = -k_xi (xi - xi_ref) while p is inside the sole).
        kb scales the kinematic (hip) base shift that runs alongside (None: unchanged)."""
        self.cop_k = float(k_xi); self.cop_margin = float(margin); self.cop_on = True
        if kb is not None: self.kb = float(kb)

    def _cop_update(self, m, d):
        mj = _mj()
        if not hasattr(self, "jcom"): self.jcom = np.zeros((3, m.nv))
        mj.mj_jacSubtreeCom(m, d, self.jcom, self.root); c = np.array(d.subtree_com[self.root]); v = (self.jcom @ d.qvel)
        z0 = min(foot_point(d, f, l)[2] for f, l in self.pts); w = float(np.sqrt(self.gz / max(0.05, c[2] - z0)))
        xi = c[:2] + v[:2] / w; ref = getattr(self, "com_ref", c[:2])
        p = xi + (self.cop_k / w) * (xi - ref)
        P = np.array([foot_point(d, f, l)[:2] for f, l in self.pts]); H = _hull2(P) if len(P) >= 3 else P
        if len(H) >= 3:
            ctr = H.mean(axis=0); Hs = ctr + (H - ctr) * np.clip(1 - self.cop_margin / np.maximum(1e-6, np.linalg.norm(H - ctr, axis=1))[:, None], 0.1, 1.0)
            if _inside2(Hs, p) < 0: p = _project2(Hs, p)
        self.cop_des = p; self.cop_xi = xi

    def __call__(self, m, d):
        if getattr(self, "cop_on", False): self._cop_update(m, d)
        q = d.qpos[self.qadr]; qd = d.qvel[self.dof]; ff = self.tau_ff(m, d)
        qdes = self.q_des + self.shift(m, d)
        u = self.k * (qdes - q) - self.kd * qd + ff
        for i, a in enumerate(self.idx):
            t = self.type[i]
            if t == "torque": c = u[i] / self.gear[i]
            elif t == "position": c = qdes[i] + ff[i] / self.kp_servo[i] if self.kp_servo[i] > 0 else qdes[i]
            else: c = (qdes[i] - q[i]) * 5.0
            d.ctrl[a] = float(np.clip(c, self.lo[i], self.hi[i]))
