"""S1e KNEEL REACH (laundry program, 2026-10-27). Stock G1H (G1 + Dex3), simulator only. Adds to S1 (engine.wholebody), S1b
(engine.wholebody_balance), S1c (engine.stance) and S1d (engine.reach_motion); all four are frozen, imported, never edited. No
task names, no object names, no per-target constants: targets are hand frames in the world. Robot collision geometry and the
menagerie files are untouched.

WHY. S1d's sealed result: 0/84 falls, 28/42 pass; floor-pair 1/10 (7/10 have no executable plan: the trunk fold, real
pelvis/hip-roll geometry + the waist-pitch limit); 4 self-contact runs that S1d attributed to a trunk-pitch transient inside the
frozen 8 s clip of S1's plan_times; repaired paths with high-acceleration bumps the static dense check cannot see.

1. TIMED SEGMENTS (the timing rule, the same for every target and every segment).
   * The reference's own dynamic centre of pressure: inverse dynamics of the timed reference with contacts disabled; the free-joint
     wrench is what the support must supply; the reference hand forces are subtracted (contact_wrench, cop_of_wrench).
   * Under a uniform time scaling the dynamic part of that wrench scales exactly as 1/T^2, so the smallest admissible duration is
     closed-form per polygon edge (dyn_duration).
   * Requirement: the dynamic CoP stays inside the support polygon by DYN_MARGIN = S1's COM_MARGIN (40 mm) minus evaluate's 2 mm
     tolerance; transition phases (kneel / rise) use S1c's transition margin (SS_COP_MIN 12 mm minus 2 mm).
   * The rule binds in narrow windows at PCHIP knots of boundary-riding plans (and at S1d's repaired-path bumps). Retiming: a
     monotone time warp s = sigma(minjerk(t/T)) slows down only where it binds; the GEOMETRIC path is unchanged, so S1d's dense
     clearance / envelope check stays valid (time_segment). T >= S1's speed-based duration without its 8 s clip; a segment that needs
     more than T_SEG_CAP is not executable.
   * The executor (Runner) is S1b's control law step for step (identity tested against wholebody_balance.run_target under S1's own
     timing), generalised to per-segment durations / warps and to a declared support.
2. KNEEL STANCES. A support spec is a set of floor contacts: flat feet (6D), toes (the 2 front sole spheres), a knee point (a vertex
   of the shank hull's knee zone: within KNEE_ZONE of the knee joint). Kneel candidates follow every standing candidate (S1c's grid,
   searched by S1d's code): one knee, then both; the leg nearer the targets first; the stagger made by ONE S1c step (KNEEL_STEPS).
   * Transition (CoP-safe, S1b / S1c conventions): shift (the CoM into the support that remains while the kneeling foot pivots on its
     toes, both feet flat), down (the knee joint lowered along one IK family, the foot pitching about its toe line), touch (the knee
     reference continues below the floor and stops at the first TOUCH_LOAD), settle (re-solved for the MEASURED contacts, CoM to the
     kneel support's centre). Every keyframe: contacts hard, LIM_KNEEL inside every joint range, checked with the interpolated
     reference between keyframes (contact drift, static CoP margin, admissible contact forces, static torques within ratings, leg-leg /
     arm-body / floor clearances). The rise retraces the descent, re-solved for the measured contacts; a kneel the robot cannot get up
     from is not admissible.
   * The reach from a kneel: S1's solver, S1b's solve and S1d's motion planner on the kneel support (support_ctx patches
     wholebody._qp_iter / evaluate / static_torques and reach_motion.envelope_ok: contact rows instead of two flat feet, the CoP
     polygon of the support points, multi-contact static torques; floor requirements capped at half their distance in the kneel
     posture, S1's own nominal-stance convention; the knee zone exempt).
   * Balance on a kneel: S1b's correction QP with the support's contact rows and the multi-contact feed-forward (MCBalance).
   * Selection: S1c / S1d's rule over the combined ordered list: the first plan that is feasible and passes the path check; else the
     smallest-residual executable plan; else refuse (no motion).
3. FALL RULE (spec, decisions 2026-10-27): knee-floor contact is allowed only while a planned kneel of that knee is active (from its
   descent to the end of its rise); every other non-foot, non-hand robot contact with the floor is a fall. Plus S1's tilt / CoM-height
   rule against the reference.
4. GETTING UP. After the 2 s hold the reach is run backwards (same timing law, mirrored), then the rise for a kneel, then STAND_HOLD:
   g_stand = no fall, both feet flat and each carrying >= STAND_LOAD of body weight, nothing else on the floor, CoM height within
   STAND_COMZ of the standing posture.

GATES (both dt, fresh plants): S1's (pose < 5 mm / < 3 deg over the 2 s hold, no arm self-contact at ANY time, no fall, support travel
< 3 cm during the reach, pelvis drift, actuator envelope), S1c's step gates, the kneel gates (knee placement within 2 cm, no slip > 3 cm
of any loaded sole sphere or knee point), g_stand. ok = all; ok_s1 = S1d's gates over S1d's window (to the end of the hold) for the
paired comparison. Development record: results/kneel_reach/SMOKE_NOTES.md.

usage: python -m engine.kneel_reach plan <id> | dev_plans [tag] | dev [tag] | probe [tag] | sealed
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, hashlib, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import wholebody as WB
from engine import wholebody_balance as WBB
from engine import stance as ST
from engine import reach_motion as RM

OUT = f"{_REPO}/results/kneel_reach"
G = WB.G; SIDES = WB.SIDES; FEET = ST.FEET


def code_sha():
    h = hashlib.sha256()
    for f in (os.path.abspath(__file__), os.path.abspath(WB.__file__), os.path.abspath(WBB.__file__), os.path.abspath(ST.__file__),
              os.path.abspath(RM.__file__)):
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def _stamp(): return datetime.datetime.now().isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------------ dynamic centre of pressure
def minjerk(x):
    x = np.clip(x, 0.0, 1.0); return x**3*(10 - 15*x + 6*x*x)


class Timeline:
    """A reference q(t): segments in sequence from t0, each PCHIP through its waypoints in its own path parameter s, with a
    minimum-jerk s(t) over the segment's duration T (S1/S1b's reference form; only the durations differ)."""
    def __init__(self, segments, Ts, t0=0.0):
        self.segs = []; t = float(t0)
        for sg, T in zip(segments, Ts):
            f = RM.ref_fn([np.asarray(q, float) for q in sg["path"]], sg["s"])
            self.segs.append(dict(ts=t, T=float(T), f=f, q0=np.asarray(sg["path"][0], float))); t += float(T)
        self.t0 = float(t0); self.t_end = t

    def at(self, t):
        for k, sg in enumerate(self.segs):
            if t < sg["ts"] + sg["T"] or k == len(self.segs) - 1:
                if sg["T"] <= 0: return sg["q0"].copy()
                return sg["f"](float(minjerk((t - sg["ts"])/sg["T"])))
        return self.segs[-1]["f"](1.0)


def q_derivs(m, f, t, h=2e-3):
    """q(t), qvel, qacc of a reference by central differences in the tangent space (free-joint quaternion handled)."""
    qm, q0, qp = f(t - h), f(t), f(t + h)
    v1 = np.zeros(m.nv); v2 = np.zeros(m.nv)
    mujoco.mj_differentiatePos(m, v1, h, qm, q0); mujoco.mj_differentiatePos(m, v2, h, q0, qp)
    return q0, 0.5*(v1 + v2), (v2 - v1)/h


def contact_wrench(m, d, q, v, a, kin, wrenches=()):
    """The external wrench the support contacts must supply for the robot to follow (q, v, a): inverse dynamics with contacts
    disabled, minus the reference hand forces (the world pushes back with -f at each hand point). Returns (f, tau) in the world
    frame about the world origin."""
    d.qpos[:] = q; d.qvel[:] = v; d.qacc[:] = a
    old = m.opt.disableflags; m.opt.disableflags = old | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    try:
        mujoco.mj_inverse(m, d)
    finally:
        m.opt.disableflags = old
    qf = d.qfrc_inverse.copy()
    for side, p, fa in wrenches:
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, np.asarray(p, float), kin.hand_body[side]); qf -= jp.T @ (-np.asarray(fa, float))
    R = d.xmat[kin.pelvis].reshape(3, 3); po = d.xpos[kin.pelvis].copy()
    f = qf[:3].copy(); tau_o = R @ qf[3:6]                 # free joint: force (world), torque (pelvis frame) about the pelvis origin
    return f, tau_o + np.cross(po, f)


def cop_of_wrench(f, tau, z=0.0):
    """Point on the plane z where the contact wrench (f, tau about the origin) has no horizontal moment."""
    if f[2] <= 1e-6: return None
    # tau = c x f + (0, 0, tau_n), c = (cx, cy, z): tau_x = cy fz - z fy, tau_y = z fx - cx fz
    return np.array([(z*f[0] - tau[1])/f[2], (tau[0] + z*f[1])/f[2]])


# ------------------------------------------------------------------------------------------------ support contacts
KNEE_ZONE = 0.12              # m: the knee support zone of the shank hull = its vertices within this of the knee joint along the shank
                              # (knee cap and upper shin; the hull runs 0.315 m down to below the ankle joint, which is not a knee)
SHANK_CLEAR = 0.005           # m: the rest of the shank hull stays at least this high in a planned kneel


class Contacts:
    """The robot's support contacts on the floor, for one model. A support spec is a tuple of items:
      ("flat", f)            foot f flat: its 4 sole spheres (the foot site fixed 6D)
      ("toes", f)            foot f on its toes: its 2 front sole spheres (body points fixed 3D each; the foot may rotate about
                             the toe line)
      ("knee", f, p_local)   leg f's knee: a point of the knee_link (shank) collision hull, in the knee body frame, fixed 3D.
    The knee point is where the shank hull touches the floor in the planned kneel posture (its lowest vertex there)."""
    def __init__(self, m, kin):
        self.m = m; self.kin = kin; self.feet = ST.Feet(m, kin)
        B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.foot_body = {f: B(f"{f}_ankle_roll_link") for f in FEET}; self.knee_body = {f: B(f"{f}_knee_link") for f in FEET}
        self.ankle_body = {f: B(f"{f}_ankle_pitch_link") for f in FEET}
        self.sole = {}; self.toes = {}
        for f in FEET:
            gs = self.feet.geoms[f]; loc = {g: np.asarray(m.geom_pos[g], float) for g in gs}
            self.sole[f] = [(self.foot_body[f], loc[g]) for g in gs]
            xmax = max(loc[g][0] for g in gs); self.toes[f] = [(self.foot_body[f], loc[g]) for g in gs if loc[g][0] > xmax - 1e-6]
            self.sphere_r = float(m.geom_size[gs[0]][0])
        self.knee_geom = {f: [g for g in kin.robot_geom_set if int(m.geom_bodyid[g]) == self.knee_body[f]][0] for f in FEET}
        self.knee_verts = {}
        for f in FEET:
            g = self.knee_geom[f]; mid = int(m.geom_dataid[g]); a = int(m.mesh_vertadr[mid]); k = int(m.mesh_vertnum[mid])
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); V = m.mesh_vert[a:a + k] @ R.reshape(3, 3).T + m.geom_pos[g]
            from scipy.spatial import ConvexHull
            self.knee_verts[f] = V[ConvexHull(V).vertices]                 # hull vertices in the knee body frame
        self.ankle_geom = {f: [g for g in kin.robot_geom_set if int(m.geom_bodyid[g]) == self.ankle_body[f]] for f in FEET}

    def knee_lowest(self, d, f, zone=True):
        """(world point, body-frame point) of the lowest vertex of the knee hull's knee zone (zone=True: the hull vertices within
        KNEE_ZONE of the knee joint along the shank, i.e. the knee cap and upper shin) or of the whole shank hull."""
        R = d.xmat[self.knee_body[f]].reshape(3, 3); p = d.xpos[self.knee_body[f]]; V = self.knee_verts[f]
        if zone: V = V[V[:, 2] >= -KNEE_ZONE]
        W = V @ R.T + p; i = int(np.argmin(W[:, 2])); return W[i].copy(), V[i].copy()

    def shank_low(self, d, f):
        """Lowest world point of the shank hull OUTSIDE the knee zone (it must stay off the floor)."""
        R = d.xmat[self.knee_body[f]].reshape(3, 3); p = d.xpos[self.knee_body[f]]; V = self.knee_verts[f]; V = V[V[:, 2] < -KNEE_ZONE]
        W = V @ R.T + p; i = int(np.argmin(W[:, 2])); return W[i].copy(), V[i].copy()

    def points(self, d, spec):
        """Support points [(body, local, world)] of a spec (flat feet: the 4 sole spheres; toes: 2; knee: 1)."""
        out = []
        for it in spec:
            if it[0] == "flat": pts = self.sole[it[1]]
            elif it[0] == "toes": pts = self.toes[it[1]]
            else: pts = [(self.knee_body[it[1]], np.asarray(it[2], float))]
            for b, loc in pts:
                R = d.xmat[b].reshape(3, 3); out.append((b, loc, d.xpos[b] + R @ loc))
        return out

    def polygon(self, d, spec):
        """Half-planes (A x <= b) and vertices of the convex hull of the spec's support points (xy)."""
        from scipy.spatial import ConvexHull
        P = np.array([w[:2] for _, _, w in self.points(d, spec)]); h = ConvexHull(P); A = h.equations[:, :2]; b = -h.equations[:, 2]
        n = np.linalg.norm(A, axis=1); return A/n[:, None], b/n, P[h.vertices]

    def eq_rows(self, d, spec, dofs):
        """Jacobian rows (restricted to dofs) and current world positions of the spec's contact constraints: flat = foot site 6D,
        toes / knee = 3D point positions. Returns (J, ref) with J (k x len(dofs)); ref = list of world quantities to hold."""
        m = self.m; rows = []
        for it in spec:
            if it[0] == "flat":
                sid = self.feet.site[it[1]]; a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, a, r, sid)
                rows += [a[:, dofs], r[:, dofs]]
            else:
                for b, loc, w in self.points(d, (it,)):
                    a = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, a, None, w, b); rows.append(a[:, dofs])
        return np.vstack(rows)

    def eq_err(self, d, spec, ref):
        """Errors (target - current) of the contact constraints against ref = snapshot(d0, spec)."""
        e = []; k = 0
        for it in spec:
            if it[0] == "flat":
                sid = self.feet.site[it[1]]; p0, R0 = ref[k]; k += 1
                e += [p0 - d.site_xpos[sid], WB.rotvec(R0 @ d.site_xmat[sid].reshape(3, 3).T)]
            else:
                for b, loc, w in self.points(d, (it,)):
                    e.append(ref[k] - w); k += 1
        return np.concatenate(e)

    def snapshot(self, d, spec):
        out = []
        for it in spec:
            if it[0] == "flat":
                sid = self.feet.site[it[1]]; out.append((d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3).copy()))
            else:
                for b, loc, w in self.points(d, (it,)): out.append(w.copy())
        return out


def reduce_rows(J, e, tol=1e-6):
    """Remove redundant equality rows (a toe line plus a knee point over-determine a leg): project onto the row space."""
    if len(J) == 0: return J, e
    U, s, Vt = np.linalg.svd(J, full_matrices=False); k = int(np.sum(s > tol*max(s[0], 1e-12)))
    return (np.diag(s[:k]) @ Vt[:k]), (U[:, :k].T @ e)


def chebyshev_centre(A, b):
    """Centre and radius of the largest circle inside {x: A x <= b} (rows of A unit length)."""
    from scipy.optimize import linprog
    r = linprog(c=[0, 0, -1], A_ub=np.hstack([A, np.ones((len(A), 1))]), b_ub=b, bounds=[(None, None), (None, None), (0, None)], method="highs")
    return r.x[:2], float(r.x[2])


def contact_ik(m, kin, C, q0, spec, ref, com_xy=None, pelvis_up=True, pelvis_yaw=None, pelvis_z=None, extra=(), q_pull=None,
               dofs=None, iters=80, tol=2e-4, lim_margin=0.0, w_pull=1e-3):
    """Base + leg IK from q0 (waist and arms fixed unless dofs says otherwise): the support spec's contacts at ref (C.snapshot
    form), the robot CoM over com_xy, the pelvis upright (and at yaw / height if given), extra targets [("pose6", site, p, R) |
    ("lowest_z", foot, z)] and a weak pull toward q_pull. Weighted least squares with joint-limit bounds (stance.posture_ik's
    weights). Returns (q, worst residual, parts)."""
    d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d); q_pull = q0 if q_pull is None else q_pull
    fe = C.feet
    if dofs is None: dofs = np.array(list(range(6)) + fe.leg_dof["left"] + fe.leg_dof["right"])
    n = len(dofs); W_C, W_COM, W_PEL, W_POST, LAMB = 1e6, 1e3, 1e2, w_pull, 1e-6; parts = {}   # contacts hard (1e6)
    for it in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        H = np.eye(n)*LAMB; g = np.zeros(n); parts = {}
        J = C.eq_rows(d, spec, dofs); e = C.eq_err(d, spec, ref); H += W_C*J.T @ J; g -= W_C*J.T @ e; parts["contacts"] = float(np.max(np.abs(e)))
        for x in extra:
            if x[0] == "pose6":
                _, sid, p_t, R_t = x; a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, a, r, sid)
                Jx = np.vstack([a[:, dofs], r[:, dofs]]); ex = np.concatenate([p_t - d.site_xpos[sid], WB.rotvec(R_t @ d.site_xmat[sid].reshape(3, 3).T)])
            elif x[0] == "body_z":
                _, b_, z_t = x; a = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, a, None, b_); Jx = a[2:3, dofs]; ex = np.array([z_t - d.xpos[b_][2]])
            else:
                _, f, z_t = x; w, loc = C.knee_lowest(d, f); a = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, a, None, w, C.knee_body[f])
                Jx = a[2:3, dofs]; ex = np.array([z_t - w[2]])
                w2, _ = C.shank_low(d, f)
                if w2[2] < z_t + SHANK_CLEAR:      # one-sided: the lower shank above the knee contact
                    a2 = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, a2, None, w2, C.knee_body[f])
                    Jx = np.vstack([Jx, a2[2:3, dofs]]); ex = np.concatenate([ex, [z_t + SHANK_CLEAR - w2[2]]])
            H += W_C*Jx.T @ Jx; g -= W_C*Jx.T @ ex; parts[x[0] + str(x[1])] = float(np.max(np.abs(ex)))
        if com_xy is not None:
            Jc = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d, Jc, kin.pelvis); ec = np.asarray(com_xy) - d.subtree_com[kin.pelvis][:2]
            H += W_COM*Jc[:2, dofs].T @ Jc[:2, dofs]; g -= W_COM*Jc[:2, dofs].T @ ec; parts["com"] = float(np.max(np.abs(ec)))
        r = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, None, r, kin.pelvis); Rp = d.xmat[kin.pelvis].reshape(3, 3)
        if pelvis_up:
            z = Rp[:, 2]; ep = np.cross(z, np.array([0, 0, 1.0]))[:2]; H += W_PEL*r[:2, dofs].T @ r[:2, dofs]; g -= W_PEL*r[:2, dofs].T @ ep
            parts["pelvis_up"] = float(np.max(np.abs(ep)))
        if pelvis_yaw is not None:
            yaw = float(np.arctan2(Rp[1, 0], Rp[0, 0])); ey = np.array([np.angle(np.exp(1j*(pelvis_yaw - yaw)))])
            H += W_PEL*r[2:3, dofs].T @ r[2:3, dofs]; g -= W_PEL*r[2:3, dofs].T @ ey; parts["pelvis_yaw"] = float(abs(ey[0]))
        if pelvis_z is not None:
            a = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, a, None, kin.pelvis); ez = np.array([pelvis_z - d.xpos[kin.pelvis][2]])
            H += W_C*a[2:3, dofs].T @ a[2:3, dofs]; g -= W_C*a[2:3, dofs].T @ ez; parts["pelvis_z"] = float(abs(ez[0]))
        dqp = np.zeros(m.nv); mujoco.mj_differentiatePos(m, dqp, 1.0, d.qpos, q_pull); dqp[:6] = 0
        H += W_POST*np.diag((dofs >= 6).astype(float)); g -= W_POST*dqp[dofs]
        lo = np.full(n, -0.1); hi = np.full(n, 0.1)
        for i, dof in enumerate(dofs):
            if dof >= 6 and np.isfinite(kin.lo[dof]):
                qa = int(m.jnt_qposadr[int(m.dof_jntid[dof])]); l_, h_ = kin.lo[dof] + lim_margin, kin.hi[dof] - lim_margin
                lo[i] = max(-0.1, min(0.0, l_ - d.qpos[qa])); hi[i] = min(0.1, max(0.0, h_ - d.qpos[qa]))
        x, _ = WB.qp_solve(H, g, None, None, None, None, lo, hi, iters=40)
        full = np.zeros(m.nv); full[dofs] = x; mujoco.mj_integratePos(m, d.qpos, full, 1.0)
        if np.max(np.abs(x)) < 1e-8: break
    mujoco.mj_forward(m, d)
    worst = max(parts.values()) if parts else 0.0
    return d.qpos.copy(), float(worst), parts


# ------------------------------------------------------------------------------------------------ timed segments
DYN_SAMPLES = 600             # samples of the normalised time of a segment for the dynamic CoP (bumps are ~1% of a segment wide)
DYN_MARGIN = WB.COM_MARGIN - 0.002   # the reference's dynamic CoP stays this far inside the support polygon: S1's CoP margin with
                                     # wholebody.evaluate's own 2 mm tolerance (the static plans ride the 40 mm boundary within it)
T_SEG_MIN = 1.0               # s, S1's minimum motion duration
T_SEG_CAP = 40.0              # s, longest admissible segment: a segment whose dynamic CoP needs more is not executable (a reference
                              # that slow is a planning artefact; dev measurement: smooth floor reaches need 10-19 s)


def speed_time(m, path):
    """S1's speed-based duration (wholebody.plan_times: mean joint speed V_JOINT, CoM speed V_COM) WITHOUT its 8 s clip."""
    P = np.array(path); hinge = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    if len(P) < 2: return 0.0
    dq = np.abs(np.diff(P[:, hinge], axis=0)).sum(0).max(); dk = mujoco.MjData(m); coms = []
    for q in (P[0], P[-1]):
        dk.qpos[:] = q; mujoco.mj_forward(m, dk); coms.append(dk.subtree_com[1].copy())
    return float(max(dq/WB.V_JOINT, float(np.linalg.norm(coms[1] - coms[0]))/WB.V_COM, T_SEG_MIN))


def dyn_terms(m, kin, seg, wrench_fn=None, n=DYN_SAMPLES, sigma=None):
    """Per sample of the normalised time tau of a segment (min-jerk s(tau), PCHIP q(s)): the support wrench split into its static
    part (gravity + reference hand forces) and its dynamic part at unit duration. Under a uniform time scaling T the dynamic part
    scales exactly as 1/T^2. Returns (taus, qs, [(f0, t0, f1, t1)])."""
    f = RM.ref_fn([np.asarray(q, float) for q in seg["path"]], seg["s"]); d = mujoco.MjData(m); h = 1e-4
    taus = np.linspace(0.0, 1.0, n + 1); out = []; qs = []
    sg = (lambda u: u) if sigma is None else (lambda u: float(np.clip(sigma(u), 0.0, 1.0)))
    qf = lambda tau: f(sg(float(minjerk(tau))))
    for tau in taus:
        q0 = qf(tau); qm = qf(tau - h) if tau - h >= 0 else None; qp = qf(tau + h) if tau + h <= 1 else None
        v1 = np.zeros(m.nv); v2 = np.zeros(m.nv)
        if qm is None: qm, q0_ = q0, q0
        if qp is None: qp = q0
        mujoco.mj_differentiatePos(m, v1, h, qm, q0); mujoco.mj_differentiatePos(m, v2, h, q0, qp)
        v = 0.5*(v1 + v2) if (tau - h >= 0 and tau + h <= 1) else (v1 + v2)
        a = (v2 - v1)/h if (tau - h >= 0 and tau + h <= 1) else np.zeros(m.nv)
        wr = wrench_fn(sg(float(minjerk(tau))), q0) if wrench_fn else ()
        fs, ts = contact_wrench(m, d, q0, np.zeros(m.nv), np.zeros(m.nv), kin, wr)
        fa, ta = contact_wrench(m, d, q0, v, a, kin, wr)
        out.append((fs, ts, fa - fs, ta - ts)); qs.append(q0)
    return taus, qs, out


def dyn_duration(m, kin, seg, poly, margin=DYN_MARGIN, wrench_fn=None, n=DYN_SAMPLES, sigma=None, per_sample=False):
    """Smallest uniform duration T of a segment (min-jerk s(t)) whose reference dynamic CoP stays inside poly = (A, b) shrunk by
    margin at every sample. Exact under uniform scaling: wrench(T) = static + dynamic(1)/T^2, so each polygon edge gives a linear
    bound on x = 1/T^2. Returns (T or None if the static CoP itself violates, worst static margin, per-sample arrays)."""
    A, b = poly; taus, qs, W = dyn_terms(m, kin, seg, wrench_fn, n, sigma); smin = np.inf; Tj = np.zeros(len(W)); bad = False
    for j, (fs, ts, fd, td) in enumerate(W):
        N0 = np.array([-ts[1], ts[0]]); N1 = np.array([-td[1], td[0]]); x = np.inf      # cop * fz (z = 0)
        for k in range(len(b)):
            rhs = (b[k] - margin)*fs[2] - A[k] @ N0                          # >= 0 iff the static CoP meets the margin
            smin = min(smin, float(b[k] - A[k] @ N0/fs[2]))
            coef = A[k] @ N1 - (b[k] - margin)*fd[2]
            if rhs < -1e-9: bad = True
            elif coef > 1e-12: x = min(x, rhs/coef)
        Tj[j] = 0.0 if not np.isfinite(x) else 1.0/np.sqrt(max(x, 1e-12))
    T = None if bad else float(Tj.max())
    if per_sample: return T, smin, (taus, W), Tj
    return T, smin, (taus, W)


def dyn_margin_at(W, poly, T):
    """Worst margin of the dynamic CoP over the samples W (dyn_terms) at duration T."""
    A, b = poly; worst = np.inf; x = 1.0/T**2
    for (fs, ts, fd, td) in W:
        f = fs + x*fd; t = ts + x*td; c = cop_of_wrench(f, t)
        if c is None: return -np.inf
        worst = min(worst, float(np.min(b - A @ c)))
    return worst


WARP_NW = 400                 # grid of the time warp's density in s
WARP_SMOOTH = 0.02            # Gaussian smoothing of the density (in s): the warp itself must not add accelerations
WARP_ITERS = 30


def make_warp(w):
    """Monotone C1 map sigma: u -> s whose density du/ds is proportional to w (on a uniform s grid): time spent per unit of path
    is proportional to w. w = 1 is the identity (S1's timing)."""
    from scipy.interpolate import PchipInterpolator
    sg = np.linspace(0.0, 1.0, len(w)); u = np.concatenate([[0.0], np.cumsum(0.5*(w[1:] + w[:-1])*np.diff(sg))]); u /= u[-1]
    return PchipInterpolator(u, sg)


def _smooth(x, width):
    n = len(x); k = max(1, int(round(width*(n - 1)))); ker = np.exp(-0.5*(np.arange(-3*k, 3*k + 1)/k)**2); ker /= ker.sum()
    xp = np.concatenate([np.full(3*k, x[0]), x, np.full(3*k, x[-1])]); return np.convolve(xp, ker, mode="valid")


def time_segment(m, kin, seg, poly, wrench_fn=None, T_min=T_SEG_MIN, margin=DYN_MARGIN):
    """THE TIMING RULE for one segment (the same for every target and every segment): the geometric path is kept (so S1d's dense
    clearance / envelope check stays valid); its time law is s = sigma(minjerk(t / T)). Start from S1's uniform law (sigma = id)
    and the duration T the reference's dynamic CoP needs (dyn_duration); then iteratively slow down only where the rule binds
    (density w(s) *= the local excess of the per-sample required duration over the segment's 75th percentile, smoothed), keeping
    the law with the smallest T. T >= the speed-based duration. Returns dict(T, sigma (None = uniform), T_uniform, T_speed,
    static_min, dyn_margin, iters)."""
    T_sp = max(speed_time(m, seg["path"]), T_min) if len(seg["path"]) > 1 else 0.0
    if len(seg["path"]) < 2: return dict(T=0.0, sigma=None, w=None, T_uniform=0.0, T_speed=0.0, static_min=None, dyn_margin=None, iters=0)
    T0, smin, (taus, W), Tj = dyn_duration(m, kin, seg, poly, margin=margin, wrench_fn=wrench_fn, per_sample=True)
    if T0 is None: return dict(T=None, sigma=None, w=None, T_uniform=None, T_speed=T_sp, static_min=smin, dyn_margin=None, iters=0)
    best = dict(T=max(T0, T_sp), w=None); w = np.ones(WARP_NW + 1); sg = np.linspace(0, 1, WARP_NW + 1); it = 0
    while best["T"] > T_sp + 1e-6 and it < WARP_ITERS:
        it += 1; sig = make_warp(w) if it > 1 else None
        s_j = minjerk(taus) if sig is None else np.clip(sig(minjerk(taus)), 0, 1)
        if it > 1:
            T1, _, _, Tj = dyn_duration(m, kin, seg, poly, margin=margin, wrench_fn=wrench_fn, sigma=sig, per_sample=True)
            if T1 is None: break
            if max(T1, T_sp) < best["T"] - 1e-6: best = dict(T=max(T1, T_sp), w=w.copy())
        ref = max(float(np.percentile(Tj, 75)), T_sp*0.5, 1e-3)
        fac = np.ones(WARP_NW + 1)
        for sj, tj in zip(s_j, Tj):
            if tj > ref: i = int(round(sj*WARP_NW)); fac[i] = max(fac[i], min(tj/ref, 3.0))
        w = w*_smooth(fac, WARP_SMOOTH)
    sig = None if best["w"] is None else make_warp(best["w"])
    T = best["T"]; _, _, (taus2, W2) = dyn_duration(m, kin, seg, poly, margin=margin, wrench_fn=wrench_fn, sigma=sig)
    return dict(T=float(T), sigma=sig, w=None if best["w"] is None else best["w"].tolist(), T_uniform=float(max(T0, T_sp)), T_speed=float(T_sp),
                static_min=float(smin), dyn_margin=float(dyn_margin_at(W2, poly, T)), iters=it)


# ------------------------------------------------------------------------------------------------ S1's solver on a kneel support
MU_PLAN = 0.6                 # friction coefficient used in the planned contact-force split (the sole spheres' own value; the plant
                              # combines geom frictions by max, so the floor's 1.0 applies: 0.6 is the conservative side)


def contact_forces(m, kin, C, d, spec, wrenches=(), mu=MU_PLAN):
    """Static contact forces holding the posture in d (qvel = 0) on the support spec: point forces at every support point
    (flat foot: 4 sole spheres; toes: 2; knee: 1), minimum norm, unilateral, friction pyramid mu, base equilibrium exact.
    Returns (forces list [(body, local, world, f3)], tau (nv), util, ok)."""
    dd = mujoco.MjData(m); dd.qpos[:] = d.qpos; dd.qvel[:] = 0; mujoco.mj_forward(m, dd)
    gq = dd.qfrc_bias.copy(); ext = np.zeros(m.nv)
    for side, p, fa in wrenches:
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, dd, jp, None, p, kin.hand_body[side]); ext += jp.T @ (-np.asarray(fa, float))
    pts = C.points(dd, spec); n = 3*len(pts); Js = []
    for b, loc, w in pts:
        a = np.zeros((3, m.nv)); mujoco.mj_jac(m, dd, a, None, w, b); Js.append(a)
    Jc = np.vstack(Js)                                           # (3k x nv): force f stacked -> generalised J'f
    Ae = Jc[:, :6].T; be = (gq - ext)[:6]
    Ai = []; bi = []
    for i in range(len(pts)):
        r = np.zeros(n); r[3*i + 2] = 1.0; Ai.append(r); bi.append(0.0)
        for ax in (0, 1):
            for sg in (1.0, -1.0):
                r = np.zeros(n); r[3*i + 2] = mu; r[3*i + ax] = -sg; Ai.append(r); bi.append(0.0)
    x, ok = WB.qp_solve(np.eye(n), np.zeros(n), Ae, be, np.array(Ai), np.array(bi), np.full(n, -1e4), np.full(n, 1e4), iters=80)
    ok = bool(ok and np.max(np.abs(Ae @ x - be)) < 1e-3*max(1.0, np.max(np.abs(be))))
    tau = gq - ext - Jc.T @ x; tau[:6] = 0.0
    util = np.where(np.isfinite(kin.rating) & (kin.rating > 0), np.abs(tau)/np.where(kin.rating > 0, kin.rating, 1.0), 0.0)
    return [(b, loc, w, x[3*i:3*i + 3]) for i, (b, loc, w) in enumerate(pts)], tau, util, ok


class _Ctx:
    """The active support of the patched S1 solver (set by support_ctx)."""
    C = None; spec = None; ref = None; centre = None; skip = set(); knees = (); floor_cap = {}


def _support_geoms(C, spec):
    return {C.knee_geom[it[1]] for it in spec if it[0] == "knee"}


def _poly_c(d):
    A, b, V = _Ctx.C.polygon(d, _Ctx.spec); return A, b, V


def _qp_iter_c(kin, d, tasks, dofs, mode, foot_ref, mass, opts, ft):
    """wholebody._qp_iter with the support contacts of _Ctx instead of two flat feet: the contact constraints (flat foot 6D, toe
    points, knee point; redundant rows removed) as equalities; the static CoP inside the polygon of the support points by
    COM_MARGIN; the lateral window around the polygon's centre; the knee contact geoms exempt from the floor clearance (their
    lower shank kept SHANK_CLEAR above the floor). Everything else is S1's."""
    m = kin.m; n = len(dofs); mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); C = _Ctx.C
    w = kin.dof_w[dofs]; H = np.diag(WB.LAM*w + WB.MU_POST*w); g = np.zeros(n)
    dqn = np.zeros(m.nv); mujoco.mj_differentiatePos(m, dqn, 1.0, d.qpos, kin.q_nom); dqn[:6] = 0
    g -= WB.MU_POST*w*dqn[dofs]; errs = []
    for t in tasks:
        p, R = WB.hand_pose(kin, d, t["side"], t["point"]); ep = t["pos"] - p; er = WB.rotvec(t["R"] @ R.T)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, p, kin.hand_body[t["side"]])
        Jt = np.vstack([jp[:, dofs], WB.W_ROT*jr[:, dofs]]); et = np.concatenate([ep, WB.W_ROT*er])
        H += Jt.T @ Jt; g -= Jt.T @ et; errs.append((float(np.linalg.norm(ep)), float(np.linalg.norm(er))))
    Aeq = None; beq = None; Ain = []; bin_ = []
    if mode == "wholebody":
        Aeq, beq = reduce_rows(C.eq_rows(d, _Ctx.spec, dofs), C.eq_err(d, _Ctx.spec, _Ctx.ref))
    if opts.get("collision", True) and mode != "armonly":
        rows, _ = WB._pair_rows(kin, d, dofs, kin.pairs, ft)
        rows_f, _ = WB._pair_rows(kin, d, dofs, [(kin.floor, g_, r_) for g_, r_ in _floor_geoms_c(kin)], ft)
        for a, b_, key in rows + rows_f: Ain.append(a); bin_.append(b_)
        for f in _Ctx.knees:
            w2, _ = C.shank_low(d, f)
            if w2[2] < SHANK_CLEAR + WB.INFLUENCE:
                a2 = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, a2, None, w2, C.knee_body[f]); Ain.append(a2[2, dofs]); bin_.append(SHANK_CLEAR - w2[2])
    if opts.get("manip", True):
        for t in tasks:
            sg, gr = WB._sigma_grad(kin, d, t["side"], t["point"])
            if sg < WB.SIGMA_MIN + 0.01:
                row = np.zeros(n); idx = {dof: i for i, dof in enumerate(dofs)}
                for k_, dof in enumerate(kin.arm_dof[t["side"]]):
                    if dof in idx: row[idx[dof]] = gr[k_]
                Ain.append(row); bin_.append(WB.SIGMA_MIN - sg)
    if mode != "armonly" and opts.get("balance", True):
        wr = [(t["side"], WB.hand_pose(kin, d, t["side"], t["point"])[0], t["wrench"]) for t in tasks if t.get("wrench") is not None]
        cop, Jcop, _ = WB.cop_and_jac(kin, d, wr, mass); Jc_ = Jcop[:, dofs]
        ec = _Ctx.centre - cop; H += WB.MU_COM*(Jc_.T @ Jc_); g -= WB.MU_COM*(Jc_.T @ ec)
        z = d.xmat[kin.torso].reshape(3, 3)[:, 2]; jr_t = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, None, jr_t, kin.torso)
        W_ = jr_t[:, dofs]; dz1 = W_[2]*z[0] - W_[0]*z[2]; dz2 = W_[0]*z[1] - W_[1]*z[0]
        roll = -np.arctan2(z[1], z[2]); droll = -(z[2]*dz1 - z[1]*dz2)/(z[1]**2 + z[2]**2)
        Ain.append(droll); bin_.append(-WB.TRUNK_ROLL_MAX - roll); Ain.append(-droll); bin_.append(roll - WB.TRUNK_ROLL_MAX)
        dz0 = W_[1]*z[2] - W_[2]*z[1]; pitch = np.arctan2(z[0], z[2]); dpitch = (z[2]*dz0 - z[0]*dz2)/(z[0]**2 + z[2]**2)
        Ain.append(dpitch); bin_.append(-WB.TRUNK_BACK_MAX - pitch)
        A, b, V = _poly_c(d)
        for k in range(len(b)):
            Ain.append(-(A[k] @ Jc_)); bin_.append(float(A[k] @ cop - b[k] + WB.COM_MARGIN))
        yc = 0.5*(V[:, 1].min() + V[:, 1].max())
        Ain.append(-Jc_[1]); bin_.append(float(cop[1] - yc - WB.COM_Y_MAX)); Ain.append(Jc_[1]); bin_.append(float(yc - WB.COM_Y_MAX - cop[1]))
    q = d.qpos; lo = np.full(n, -WB.STEP); hi = np.full(n, WB.STEP)
    for i, dof in enumerate(dofs):
        if np.isfinite(kin.lo[dof]):
            qa = int(m.jnt_qposadr[int(m.dof_jntid[dof])])
            lo[i] = max(-WB.STEP, min(0.0, kin.lo[dof] - q[qa])); hi[i] = min(WB.STEP, max(0.0, kin.hi[dof] - q[qa]))
    dq, ok = WB.qp_solve(H, g, Aeq, beq, np.vstack(Ain) if Ain else None, np.array(bin_) if Ain else None, lo, hi)
    if not ok and Ain:
        Ai = np.vstack(Ain); bi = np.array(bin_); viol = bi > 0
        if Aeq is not None: M_ = np.vstack([Aeq, Ai[viol]]); r_ = np.concatenate([beq, bi[viol]])
        else: M_ = Ai[viol]; r_ = bi[viol]
        dq = np.clip(np.linalg.lstsq(M_, r_, rcond=None)[0], lo, hi) if len(r_) else dq
    full = np.zeros(m.nv); full[dofs] = dq
    mujoco.mj_integratePos(m, d.qpos, full, 1.0)
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]:
            qa = m.jnt_qposadr[j]; d.qpos[qa] = np.clip(d.qpos[qa], m.jnt_range[j][0], m.jnt_range[j][1])
    return dq, errs, ok


def _floor_geoms_c(kin):
    """S1's floor-clearance requirements on the declared support: the support (knee) geoms are exempt; every other requirement is
    capped at half its distance in the planned support posture (S1's own convention for its nominal stance, wholebody.Kin)."""
    return [(g_, min(r_, _Ctx.floor_cap.get(g_, r_))) for g_, r_ in kin.floor_geoms if g_ not in _Ctx.skip]


def _static_torques_c(kin, d, wrenches):
    _, tau, util, ok = contact_forces(kin.m, kin, _Ctx.C, d, _Ctx.spec, wrenches)
    if not ok: util = np.maximum(util, 2.0*WB.TORQUE_UTIL_MAX)*(kin.rating > 0)     # no admissible contact forces: not statically held
    return tau, util


def _evaluate_c(kin, d, tasks, mode="wholebody", mass=None, opts=None):
    """wholebody.evaluate on the _Ctx support (polygon of the support points, lateral window about its centre, multi-contact static
    torques, knee contact geoms exempt from the floor clearance, the lower shank above the floor)."""
    m = kin.m; opts = opts or {}; mujoco.mj_forward(m, d); ft = np.zeros(6)
    res = []
    for t in tasks:
        p, R = WB.hand_pose(kin, d, t["side"], t["point"]); res.append((float(np.linalg.norm(t["pos"] - p)), WB.rot_angle(t["R"], R)))
    _, st = WB._pair_rows(kin, d, np.arange(m.nv), kin.pairs, ft)
    fg = _floor_geoms_c(kin)
    _, sf = WB._pair_rows(kin, d, np.arange(m.nv), [(kin.floor, g_, r_) for g_, r_ in fg], ft)
    sf = list(sf) + [float(_Ctx.C.shank_low(d, f)[0][2] - SHANK_CLEAR) for f in _Ctx.knees]
    A, b, V = _poly_c(d)
    wr = [(t["side"], WB.hand_pose(kin, d, t["side"], t["point"])[0], t["wrench"]) for t in tasks if t.get("wrench") is not None]
    cop, _, com = WB.cop_and_jac(kin, d, wr, mass or 1.0)
    com_margin = float(np.min(b - A @ cop)); com_y_off = float(cop[1] - 0.5*(V[:, 1].min() + V[:, 1].max()))
    tau, util = _static_torques_c(kin, d, wr)
    binding = []; dofs = kin.dofs(mode, [t["side"] for t in tasks])
    for dof in dofs:
        if dof < 6 or not np.isfinite(kin.lo[dof]): continue
        qa = int(m.jnt_qposadr[int(m.dof_jntid[dof])])
        if d.qpos[qa] <= kin.lo[dof] + 0.02 or d.qpos[qa] >= kin.hi[dof] - 0.02: binding.append("limit:" + kin.dof_name[dof])
    for (ga, gb, req), s in zip(kin.pairs, st):
        if s < 0.002: binding.append(f"clear:{kin.bname(int(m.geom_bodyid[ga]))}|{kin.bname(int(m.geom_bodyid[gb]))}")
    for k, s in enumerate(sf):
        if s < 0.002: binding.append(f"floor:{kin.bname(int(m.geom_bodyid[fg[k][0]]))}" if k < len(fg) else "floor:shank")
    sig = [WB.arm_sigma(kin, d, t["side"], t["point"]) for t in tasks]
    for t, sg in zip(tasks, sig):
        if sg < WB.SIGMA_MIN + 0.0005: binding.append(f"manip:{t['side']}")
    if com_margin < WB.COM_MARGIN + 0.002: binding.append("balance")
    if abs(com_y_off) > WB.COM_Y_MAX - 0.002: binding.append("balance_lateral")
    zt = d.xmat[kin.torso].reshape(3, 3)[:, 2]; trunk_roll = float(-np.arctan2(zt[1], zt[2])); trunk_pitch = float(np.arctan2(zt[0], zt[2]))
    if trunk_pitch < -WB.TRUNK_BACK_MAX + 0.005: binding.append("trunk_back")
    if abs(trunk_roll) > WB.TRUNK_ROLL_MAX - 0.005: binding.append("trunk_roll")
    for dof in np.where(util > 0.95*WB.TORQUE_UTIL_MAX)[0]: binding.append("torque:" + kin.dof_name[dof])
    min_self = float(min(st)) if len(st) else 1.0; min_floor = float(min(sf)) if len(sf) else 1.0
    reach_ok = all(e[0] <= WB.POS_TOL and e[1] <= WB.ROT_TOL for e in res)
    manip_ok = (not opts.get("manip", True)) or min(sig) >= WB.SIGMA_MIN - 0.0005
    cons_ok = manip_ok and (min_self >= -0.001 and min_floor >= -0.001 and com_margin >= WB.COM_MARGIN - 0.002 and abs(trunk_roll) <= WB.TRUNK_ROLL_MAX + 0.005
                            and trunk_pitch >= -WB.TRUNK_BACK_MAX - 0.005 and abs(com_y_off) <= WB.COM_Y_MAX + 0.002)
    torque_ok = float(np.max(util)) <= WB.TORQUE_UTIL_MAX
    return dict(residual_pos=[e[0] for e in res], residual_rot=[e[1] for e in res], feasible=bool(reach_ok and cons_ok and torque_ok), reach_ok=reach_ok,
                cons_ok=bool(cons_ok), torque_ok=bool(torque_ok), min_self_clear_excess=min_self, min_floor_clear_excess=min_floor,
                com_margin=com_margin, cop=cop.tolist(), com=com.tolist(), torque_util_max=float(np.max(util)),
                torque_util_joint=kin.dof_name[int(np.argmax(util))], trunk_roll=trunk_roll, trunk_pitch=trunk_pitch, com_y_off=com_y_off,
                sigma_min=min(sig), binding=sorted(set(binding)))


def _envelope_ok_c(m, kin, d):
    A, b, V = _poly_c(d); c = d.subtree_com[kin.pelvis][:2]; yc = 0.5*(V[:, 1].min() + V[:, 1].max())
    z = d.xmat[kin.torso].reshape(3, 3)[:, 2]; roll = float(-np.arctan2(z[1], z[2])); pitch = float(np.arctan2(z[0], z[2]))
    return bool(float(np.min(b - A @ c)) >= WB.COM_MARGIN - 0.002 and abs(float(c[1] - yc)) <= WB.COM_Y_MAX + 0.002
                and abs(roll) <= WB.TRUNK_ROLL_MAX + 0.005 and pitch >= -WB.TRUNK_BACK_MAX - 0.005)


class support_ctx:
    """Run S1's solver (wholebody), S1b's solve and S1d's motion planner on a declared support: patches wholebody._qp_iter /
    evaluate / static_torques and reach_motion.envelope_ok for the duration (restored on exit; single process). spec: a
    Contacts spec; d_ref: the posture whose contact points are held."""
    def __init__(self, C, spec, d_ref):
        self.C, self.spec = C, tuple(tuple(x) if x[0] != "knee" else (x[0], x[1], tuple(np.asarray(x[2], float))) for x in spec)
        self.ref = C.snapshot(d_ref, self.spec); A, b, V = C.polygon(d_ref, self.spec); self.centre = chebyshev_centre(A, b)[0]
        m = C.m; ft = np.zeros(6); self.floor_cap = {}
        for g in C.kin.robot_geom_set:
            if g in C.kin.foot_geoms: continue
            self.floor_cap[g] = 0.5*max(float(mujoco.mj_geomDistance(m, d_ref, C.kin.floor, g, 1.0, ft)), 0.0)
    def __enter__(self):
        self.old = (WB._qp_iter, WB.evaluate, WB.static_torques, RM.envelope_ok, _Ctx.C, _Ctx.spec, _Ctx.ref, _Ctx.centre, _Ctx.skip, _Ctx.knees, _Ctx.floor_cap)
        _Ctx.C, _Ctx.spec, _Ctx.ref, _Ctx.centre, _Ctx.floor_cap = self.C, self.spec, self.ref, self.centre, self.floor_cap
        _Ctx.skip = _support_geoms(self.C, self.spec); _Ctx.knees = tuple(it[1] for it in self.spec if it[0] == "knee")
        WB._qp_iter, WB.evaluate, WB.static_torques, RM.envelope_ok = _qp_iter_c, _evaluate_c, _static_torques_c, _envelope_ok_c
        return self
    def __exit__(self, *a):
        (WB._qp_iter, WB.evaluate, WB.static_torques, RM.envelope_ok, _Ctx.C, _Ctx.spec, _Ctx.ref, _Ctx.centre, _Ctx.skip, _Ctx.knees, _Ctx.floor_cap) = self.old


# ------------------------------------------------------------------------------------------------ balance on a declared support
STAND = (("flat", "left"), ("flat", "right"))


def norm_spec(spec):
    return tuple((it[0], it[1]) if it[0] != "knee" else ("knee", it[1], tuple(float(x) for x in it[2])) for it in spec)


def anchor_xy(C, d, spec):
    """Reference point of a support (the CoM offset of the balance loop is measured from it): the mean over its items of the foot
    site (flat), the toe-line midpoint (toes) or the knee point (knee). Two flat feet: S1b's feet centre exactly."""
    pts = []
    for it in spec:
        if it[0] == "flat": pts.append(d.site_xpos[C.feet.site[it[1]]][:2])
        else: pts.append(np.mean([w[:2] for _, _, w in C.points(d, (it,))], 0))
    return np.mean(pts, 0)


class MCBalance(WBB.WholeBodyBalance):
    """S1b's whole-body balance correction QP and static feed-forward on a declared support. On two flat feet it IS S1b's (the
    parent's methods); on any other spec the foot rows are the spec's contact rows (redundant rows removed) and the feed-forward
    uses the multi-contact force split (contact_forces)."""
    def __init__(self, m, kin, C, body_act, mass):
        super().__init__(m, kin, body_act, mass); self.C = C; self.spec = STAND

    def feedforward(self, q_ref, wrenches):
        if self.spec == STAND: return super().feedforward(q_ref, wrenches)
        dr = self._ref(q_ref); mujoco.mj_forward(self.m, dr)
        _, tau, _, ok = contact_forces(self.m, self.kin, self.C, dr, self.spec, wrenches)
        tau = tau.copy()
        return np.array([tau[dof]/self.m.actuator_gainprm[a][0] for a, dof in zip(self.act, self.act_dof)]), tau

    def correction(self, q_ref, dc, dth, base_off, hands=()):
        if self.spec == STAND: return super().correction(q_ref, dc, dth, base_off, hands)
        m = self.m; kin = self.kin; dr = self._ref(q_ref)
        arm = sum((kin.arm_dof[sd] for sd, _ in hands), []) if WBB.HAND_HOLD else []
        D = np.concatenate([self.dofs, np.array(arm, int)]).astype(int); n = len(D)
        wd = np.concatenate([self.wdof, np.full(len(arm), WBB.ARM_W)])
        Jcom = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, dr, Jcom, kin.pelvis)
        jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, dr, None, jr, kin.torso)
        Jt = np.vstack([jr[1], jr[0]])[:, D]; Jc = Jcom[:2, D]
        Je = [self.C.eq_rows(dr, self.spec, D)]
        if WBB.HAND_HOLD:
            for sd, pt in hands:
                p, _ = WB.hand_pose(kin, dr, sd, pt); a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv))
                mujoco.mj_jac(m, dr, a, r, p, kin.hand_body[sd]); Je += [a[:, D], r[:, D]]
        Je, _ = reduce_rows(np.vstack(Je), np.zeros(sum(len(x) for x in Je)))
        lam = np.full(n, 1e-6); lo = np.full(n, -0.2); hi = np.full(n, 0.2)
        for i, dof in enumerate(D):
            if dof < 6: continue
            jq = int(m.jnt_qposadr[int(m.dof_jntid[dof])]); off = base_off[self.act_dof.index(dof)] if dof in self.act_dof else 0.0
            room_lo = min((kin.lo[dof] - 0.01) - (q_ref[jq] + off), 0.0); room_hi = max((kin.hi[dof] + 0.01) - (q_ref[jq] + off), 0.0)
            dist = max(min(-room_lo, room_hi), 0.0); lam[i] = WBB.LAM_JOINT*wd[i]*(1.0 + (WBB.LIM_SOFT/max(dist, 0.01))**2)
            lo[i] = max(-WBB.DQ_MAX, room_lo); hi[i] = min(WBB.DQ_MAX, room_hi)
        H = WBB.W_COM*Jc.T @ Jc + WBB.W_TILT*Jt.T @ Jt + np.diag(lam); gvec = -(WBB.W_COM*Jc.T @ dc + WBB.W_TILT*Jt.T @ dth)
        x, ok = WB.qp_solve(H, gvec, Je, np.zeros(len(Je)), None, None, lo, hi, iters=40, tol=1e-9)
        full = np.zeros(m.nv); full[D] = x
        self.last = dict(dq=np.array([full[dof] for dof in self.act_dof]), ok=ok)
        return self.last["dq"]


# ------------------------------------------------------------------------------------------------ references
class SegRef:
    """A sequence of posture segments as a reference r(t) -> (q, info, s_total, frac): S1b's form (each segment PCHIP in its path
    parameter, min-jerk in time, the balance infos PCHIP-interpolated over the waypoints) with per-segment durations Ts and time
    warps sigmas (None = S1's uniform law). Before t0 it holds the first posture; after the end, the last (s_total = 1).
    stot_max < 1 keeps the hand loop on the reference hand pose (return / transitions)."""
    def __init__(self, m, C, spec, segments, Ts, sigmas=None, t0=0.0, stot_max=1.0, f01=None):
        from scipy.interpolate import PchipInterpolator
        self.segs = []; t = float(t0); self.t0 = float(t0); self.stot_max = stot_max; dk = mujoco.MjData(m)
        sigmas = sigmas or [None]*len(segments)
        for k, (sg, T, sig) in enumerate(zip(segments, Ts, sigmas)):
            path = np.array([np.asarray(q, float) for q in sg["path"]]); sv = np.asarray(sg["s"], float)
            infos = []
            for q in path:
                dk.qpos[:] = q; mujoco.mj_forward(m, dk); zt = dk.xmat[C.kin.torso].reshape(3, 3)[:, 2]
                infos.append(np.concatenate([dk.subtree_com[0][:2] - anchor_xy(C, dk, spec), [np.arctan2(zt[0], zt[2]), -np.arctan2(zt[1], zt[2])],
                                             [dk.subtree_com[C.kin.pelvis][2]]]))
            fq = PchipInterpolator(sv, path, axis=0) if len(sv) > 1 else None
            fi = PchipInterpolator(sv, np.array(infos), axis=0) if len(sv) > 1 else None
            f0, f1 = (sg.get("f0", 0.0), sg.get("f1", 0.0))
            self.segs.append(dict(ts=t, T=float(T), fq=fq, fi=fi, path=path, info0=infos[0], infoN=infos[-1], sig=sig, f0=f0, f1=f1)); t += float(T)
        self.t_end = t; self.T_move = max(t - self.t0, 1.0)

    def __call__(self, t):
        for k, sr in enumerate(self.segs):
            last = k == len(self.segs) - 1
            if t < sr["ts"] + sr["T"] or last:
                if sr["fq"] is None or sr["T"] <= 0:
                    i0 = sr["info0"]
                    return sr["path"][0], dict(cp_off=i0[:2], tilt=i0[2:4], com_z=float(i0[4])), (min(1.0, self.stot_max) if t >= self.t0 + self.T_move else 0.0), sr["f1"] if t >= sr["ts"] else sr["f0"]
                tau = np.clip((t - sr["ts"])/sr["T"], 0, 1); u = tau**3*(10 - 15*tau + 6*tau*tau)
                s = u if sr["sig"] is None else float(np.clip(sr["sig"](u), 0.0, 1.0))
                q = sr["fq"](s); q[3:7] /= np.linalg.norm(q[3:7]); v = sr["fi"](s)
                stot = float(np.clip((t - self.t0)/self.T_move, 0, 1)) if not last else (1.0 if tau >= 1 else min(0.999, float(np.clip((t - self.t0)/self.T_move, 0, 1))))
                return q, dict(cp_off=v[:2], tilt=v[2:4], com_z=float(v[4])), min(stot, self.stot_max), sr["f0"] + s*(sr["f1"] - sr["f0"])
        raise RuntimeError


def reverse_segments(segments):
    """The reach run backwards (the return to the start posture): segments in reverse order, each path reversed in its parameter."""
    out = []
    for sg in reversed(segments):
        path = [np.asarray(q, float) for q in sg["path"]][::-1]; sv = [1.0 - x for x in sg["s"]][::-1]
        out.append(dict(path=path, s=sv, f0=sg.get("f1", 0.0), f1=sg.get("f0", 0.0)))
    return out


# ------------------------------------------------------------------------------------------------ the runner
TOUCH_LOAD = ST.TOUCH_LOAD    # fraction of body weight on a lowering knee that latches its touchdown (S1c's foot convention)
KNEE_LOAD_FRAC = 0.02         # a knee counts as loaded (slip monitor) above this fraction of body weight
SPHERE_LOAD = 0.025           # a sole sphere counts as loaded (slip monitor) above this fraction of body weight (S1c's foot threshold 0.10
                              # split over a foot's 4 spheres)
STAND_HOLD = 1.0              # s, the robot must stand still this long after it has got up
FF_BLEND = 0.3                # s: when the support changes between phases, the static feed-forward blends from the old split to the new
                              # one over this (an instant switch from a toe split to a flat-foot split tipped the 0.5 ms kneel probe)
STAND_COMZ = 0.05             # m: standing again = CoM height within this of the standing reference, both feet flat and loaded,
STAND_LOAD = 0.15             #    each foot carrying >= this fraction of body weight, nothing but the feet on the floor


class Runner:
    """One plant (S, d) driven through a program of phases by S1b's controller (frozen constants; the control law of
    wholebody_balance.run_target, body='wb', step for step), generalised to a declared support per phase. Monitors run over the
    whole program; the fall rule is the spec's amended one: knee-floor contact is allowed only while a planned kneel of that knee
    is active (self.kneel_ok); any other non-foot, non-hand robot contact with the floor is a fall."""
    def __init__(self, S, d, record=False):
        import branch_i as BI, balance as B_, plant as P_
        from engine import core
        self.BI, self.B_, self.P_ = BI, B_, P_
        self.S = S; self.m = m = S["m"]; self.d = d; self.dt = m.opt.timestep
        self.kin = kin = WB.Kin(m, S["q_settled"]); self.C = C = Contacts(m, kin)
        self.mass = float(sum(m.body_mass[b] for b in kin.robot_bodies)); self.Mg = self.mass*G
        ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; ctl._kc = None
        ctl.p["k_cp"] = WB.K_CP; ctl.p["k_trunk"] = WB.K_TRUNK; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy()
        self.ctl = ctl; self.arm_a = WB._servo_setup(S, ctl, kin); self.q_fing = d.qpos.copy()
        self.fing = [a for a in range(m.nu) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) or "")]
        self.arm_all = set(self.arm_a["right"]) | set(self.arm_a["left"])
        self.body_act = [a for a in range(m.nu) if a not in self.fing and a not in self.arm_all]
        self.wbb = MCBalance(m, kin, C, self.body_act, self.mass)
        self.act_q = {a: int(m.jnt_qposadr[int(m.actuator_trnid[a][0])]) for a in range(m.nu)}
        self.lo_arm = {s: np.array([kin.lo[i] for i in kin.arm_dof[s]]) for s in SIDES}; self.hi_arm = {s: np.array([kin.hi[i] for i in kin.arm_dof[s]]) for s in SIDES}
        J = S["jarr"]; self.J = J; self.om = J["om"] if len(J["om"]) == len(J["dof"]) else np.asarray(J["om"])[J["ti"]]
        self.alpha = self.dt/(WB.LAG + self.dt)
        # controller state (S1b's run_target locals), persistent across phases
        self.k = 0; self.k_last = None; self.tgt_f = None; self.tg = None; self.t_prog0 = 0.0
        self.corr = {s: np.zeros(7) for s in SIDES}; self.sag = {s: np.zeros(7) for s in SIDES}; self.qk = {}; self.qref_prev = {}
        self.integ = np.zeros(2); self.e_f = None; self.dq_bal = np.zeros(len(self.body_act)); self.dq_cmd = np.zeros(len(self.body_act))
        self.ff_off = np.zeros(len(self.body_act)); self.dk = mujoco.MjData(m); self.dc = mujoco.MjData(m)
        self.knee_act = {f: next(a for a in range(m.nu) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) == f"{f}_knee_joint") for f in FEET}
        # monitors
        self.kneel_ok = set(); self.record = record; self.trace = []
        self.mon = dict(self_contact=None, leg_contact=None, fall=None, hand_floor=False, tilt_dev=0.0, comz_dev=0.0, overspeed=0.0, slip_max=0.0,
                        slip_where=None, knee=({f: dict(f_max=0.0, f_sum=0.0, n=0, z_loc=[], x_loc=[], tau_max=0.0, t_first=None) for f in FEET}),
                        sat=np.zeros(m.nu), n=0, cp_err_max=np.zeros(2), qp_fail=0)
        self.slip_anchor = {}
        self.phase_log = []
        self.hold_tasks = None; self.hold = dict(pos=0.0, rot=0.0, n=0, sat=np.zeros(m.nu))
        self.travel_ref = None; self.travel = 0.0

    @property
    def t(self): return self.k*self.dt

    def contacts_now(self):
        """(per-geom floor contact force sums, knee contact (force, local point) per leg, self/leg contact events)."""
        m, d, kin = self.m, self.d, self.kin; fl = kin.floor; fv = np.zeros(6)
        load = {}; knee = {f: [0.0, np.zeros(3)] for f in FEET}; ev = []
        for ci in range(d.ncon):
            c = d.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
            if fl in (g1, g2):
                o = g2 if g1 == fl else g1
                if o not in kin.robot_geom_set: continue
                mujoco.mj_contactForce(m, d, ci, fv); load[o] = load.get(o, 0.0) + float(fv[0])
                for f in FEET:
                    if o == self.C.knee_geom[f]: knee[f][0] += float(fv[0]); knee[f][1] += float(fv[0])*c.pos
            elif g1 in kin.robot_geom_set and g2 in kin.robot_geom_set:
                ev.append((g1, g2, float(c.dist)))
        return load, knee, ev

    def foot_load(self, f):
        load, _, _ = self.contacts_now(); return sum(load.get(g, 0.0) for g in self.C.feet.geoms[f])

    def run(self, ref, T, spec, tasks=(), hold_from=None, kind="", until=None, until_hold=0.0, wr_side=None):
        """Advance the plant by T seconds (or until `until(self)` holds for until_hold s) tracking ref(t_local) on support `spec`
        with the hand loop on `tasks` (S1b's: reference hand pose until s_total reaches 1, then the target with the sag integral).
        Returns (completed, elapsed)."""
        m, d, kin, C = self.m, self.d, self.kin, self.C; BI, B_, P_ = self.BI, self.B_, self.P_
        new_spec = norm_spec(spec); blend = getattr(self, "last_spec", new_spec) != new_spec; ff_old = self.ff_off.copy()
        self.wbb.spec = new_spec; self.last_spec = new_spec; tasks = list(tasks); t_ph = self.t; nsteps = int(round(T/self.dt)); ok_since = None
        wr_side = wr_side or {}
        for t_ in tasks:
            sd = t_["side"]
            if sd not in self.qk: q0, _, _, _ = ref(0.0); self.qk[sd] = q0[kin.arm_q[sd]].copy(); self.qref_prev[sd] = self.qk[sd].copy()
        wr_ref = lambda frac, dsrc: [(sd, WB.hand_pose(kin, dsrc, sd, [x for x in tasks if x["side"] == sd][0]["point"])[0], frac*np.asarray(f, float)) for sd, f in wr_side.items()]
        self.phase_log.append(dict(kind=kind, t0=round(t_ph, 3), T=round(T, 3), spec=[list(x[:2]) for x in spec]))
        for _ in range(nsteps):
            t = self.t; tl = t - t_ph; k_c = int(round(t/WB.CTRL_DT, 6))
            if k_c != self.k_last:
                self.k_last = k_c; tc = k_c*WB.CTRL_DT; tlc = tc - t_ph
                q_ref, inf, s, frac = ref(tlc)
                h_ = WB.CTRL_DT; vref = (ref(tlc + h_)[1]["cp_off"] - ref(tlc - h_)[1]["cp_off"])/(2*h_)
                w0_ = np.sqrt(G/max(inf["com_z"], 0.2))
                self.tg = np.zeros(m.nu) if self.tg is None else self.tg; tg = self.tg
                for a in self.fing: tg[a] = self.q_fing[self.act_q[a]]
                if k_c % WBB.BAL_EVERY == 0:
                    self.dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, self.dk); mujoco.mj_comPos(m, self.dk)
                    ff, _ = self.wbb.feedforward(q_ref, wr_ref(frac, self.dk))
                    self.ff_off = ff*float(np.clip((tc - self.t_prog0)/WBB.FF_RAMP, 0, 1))*float(WBB.FF_ON)
                    if blend and tlc < FF_BLEND: w_ = tlc/FF_BLEND; self.ff_off = (1 - w_)*ff_old + w_*self.ff_off
                    com = d.subtree_com[kin.pelvis]; vcom = P_.com_velocity(m, d); w0m = np.sqrt(G/max(inf["com_z"], 0.2))
                    cp = com[:2] + vcom[:2]/w0m; fc = anchor_xy(C, d, self.wbb.spec)
                    e_raw = cp - fc - (inf["cp_off"] + vref/w0_)
                    self.e_f = e_raw.copy() if self.e_f is None else self.e_f + min(1.0, WBB.BAL_EVERY*WB.CTRL_DT/WBB.TAU_E)*(e_raw - self.e_f); e = self.e_f
                    self.mon["cp_err_max"] = np.maximum(self.mon["cp_err_max"], np.abs(e))
                    self.integ = self.integ + e*WBB.BAL_EVERY*WB.CTRL_DT
                    kcp = np.broadcast_to(np.asarray(WBB.K_CP, float), (2,)); ki = np.broadcast_to(np.asarray(WBB.K_I, float), (2,))
                    self.integ = np.clip(self.integ, -WBB.I_MAX/np.maximum(ki, 1e-9), WBB.I_MAX/np.maximum(ki, 1e-9))
                    dcom = -(kcp*e + ki*self.integ)*np.asarray(WBB.AXES); dth = -WBB.K_TILT*(WB._tilt(d, kin.torso) - inf["tilt"])
                    self.dq_bal = self.wbb.correction(q_ref, dcom, dth, self.ff_off, hands=[(t_["side"], t_["point"]) for t_ in tasks]); self.mon["qp_fail"] += (not self.wbb.last["ok"])
                self.dq_cmd += min(1.0, WB.CTRL_DT/WBB.TAU_DQ)*(self.dq_bal - self.dq_cmd)
                for i, a in enumerate(self.body_act):
                    tg[a] = np.clip(q_ref[self.act_q[a]] + self.ff_off[i] + self.dq_cmd[i], *m.actuator_ctrlrange[a])
                if k_c % WB.LOOP_EVERY == 0 and tasks and (hold_from is None or tlc >= hold_from):
                    self.dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, self.dk)
                    for t_ in tasks:
                        sd = t_["side"]; qa = kin.arm_q[sd]; ad = kin.arm_dof[sd]
                        if s >= 1.0 and t_.get("feasible", True): pr, Rr = t_["pos"], t_["R"]
                        else: pr, Rr = WB.hand_pose(kin, self.dk, sd, t_["point"])
                        self.qk[sd] = self.qk[sd] + (q_ref[qa] - self.qref_prev[sd]); self.qref_prev[sd] = q_ref[qa].copy()
                        self.dc.qpos[:] = d.qpos
                        for _ in range(2):
                            self.dc.qpos[qa] = self.qk[sd]; mujoco.mj_kinematics(m, self.dc); mujoco.mj_comPos(m, self.dc)
                            p, R = WB.hand_pose(kin, self.dc, sd, t_["point"]); ep = pr - p; er = WB.rotvec(Rr @ R.T)
                            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, self.dc, jp, jr, p, kin.hand_body[sd])
                            Ja = np.vstack([jp[:, ad], WB.W_ROT*jr[:, ad]]); e_ = np.concatenate([ep, WB.W_ROT*er])
                            dqk = np.linalg.solve(Ja.T @ Ja + WB.LOOP_DAMP**2*np.eye(7), Ja.T @ e_ + WB.LOOP_DAMP**2*(q_ref[qa] - self.qk[sd]))
                            self.qk[sd] = np.clip(self.qk[sd] + dqk, self.lo_arm[sd], self.hi_arm[sd])
                        if s >= 1.0:
                            p, R = WB.hand_pose(kin, d, sd, t_["point"]); ep = pr - p; er = WB.rotvec(Rr @ R.T)
                            jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, p, kin.hand_body[sd])
                            Ja = np.vstack([jp[:, ad], WB.W_ROT*jr[:, ad]]); e_ = np.concatenate([ep, WB.W_ROT*er])
                            self.sag[sd] = np.clip(self.sag[sd] + WB.K_I*(Ja.T @ np.linalg.solve(Ja @ Ja.T + WB.LOOP_DAMP**2*np.eye(6), e_)), -WB.CORR_MAX, WB.CORR_MAX)
                        elif t_.get("sag_out"):
                            self.sag[sd] *= max(0.0, 1.0 - WB.LOOP_EVERY*WB.CTRL_DT/t_["sag_out"])
                        self.corr[sd] = self.qk[sd] + self.sag[sd] - q_ref[qa]
                elif not tasks:
                    for sd in SIDES: self.corr[sd] *= max(0.0, 1.0 - WB.CTRL_DT/0.5)
                for sd in SIDES:
                    cmd = q_ref[kin.arm_q[sd]] + self.corr[sd]
                    tg[self.arm_a[sd]] = np.clip(cmd, m.actuator_ctrlrange[self.arm_a[sd], 0], m.actuator_ctrlrange[self.arm_a[sd], 1])
                self.tgt_f = tg.copy() if self.tgt_f is None else self.tgt_f
                self.cur = (q_ref, inf, s)
            self.tgt_f += self.alpha*(self.tg - self.tgt_f); d.ctrl[:] = self.tgt_f
            ff = d.qfrc_bias.copy()
            for sd in SIDES:
                for a, dof in zip(self.arm_a[sd], kin.arm_dof[sd]):
                    d.ctrl[a] = np.clip(self.tgt_f[a] + ff[dof]/m.actuator_gainprm[a][0], *m.actuator_ctrlrange[a])
            BI.backemf_brake(m, d, self.S); mujoco.mj_step(m, d); self.k += 1
            self._monitor(ref, t_ph, spec, kind)
            if until is not None and self.k % max(1, int(round(0.002/self.dt))) == 0:
                if until(self): ok_since = self.t if ok_since is None else ok_since
                else: ok_since = None
                if ok_since is not None and self.t - ok_since >= until_hold - 1e-9: return True, self.t - t_ph
            if self.mon["fall"] is not None: return False, self.t - t_ph
        return until is None, self.t - t_ph

    def _monitor(self, ref, t_ph, spec, kind):
        # S1b's monitors run after mj_step on the PRE-step index and time (step, step*dt): kk / t below
        m, d, kin, C = self.m, self.d, self.kin, self.C; mon = self.mon; kk = self.k - 1; t = kk*self.dt
        load, knee, ev = self.contacts_now()
        for g, f_ in load.items():
            if g in kin.foot_geoms: continue
            if g in kin.hand_geoms["right"] or g in kin.hand_geoms["left"]: mon["hand_floor"] = True; continue
            kf = [f for f in FEET if g == C.knee_geom[f]]
            if kf and kf[0] in self.kneel_ok: continue
            if mon["fall"] is None: mon["fall"] = (round(t, 3), "floor:" + kin.bname(int(m.geom_bodyid[g])), kind)
        for g1, g2, dist in ev:
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            if g1 in kin.arm_geom_set or g2 in kin.arm_geom_set:
                same = any(b1 in kin.arm_bodies[s_] and b2 in kin.arm_bodies[s_] for s_ in SIDES)
                if not same and mon["self_contact"] is None: mon["self_contact"] = (round(t, 3), kin.bname(b1), kin.bname(b2), round(dist*1000, 2), kind)
            elif ((g1 in C.feet.leg_geoms["left"] and g2 in C.feet.leg_geoms["right"]) or (g2 in C.feet.leg_geoms["left"] and g1 in C.feet.leg_geoms["right"])) and mon["leg_contact"] is None:
                mon["leg_contact"] = (round(t, 3), kin.bname(b1), kin.bname(b2), kind)
        for f in FEET:
            kf, kp = knee[f]; km = mon["knee"][f]
            if kf > 0:
                km["f_max"] = max(km["f_max"], kf); km["f_sum"] += kf; km["n"] += 1; km["t_first"] = km["t_first"] if km["t_first"] is not None else round(t, 3)
                pw = kp/kf; R = d.xmat[C.knee_body[f]].reshape(3, 3); loc = R.T @ (pw - d.xpos[C.knee_body[f]])
                if km["n"] % 20 == 1: km["z_loc"].append(float(loc[2])); km["x_loc"].append(float(loc[0]))
            km["tau_max"] = max(km["tau_max"], abs(float(d.actuator_force[self.knee_act[f]])))
        mon["overspeed"] = max(mon["overspeed"], float(np.max(np.abs(d.qvel[self.J["dof"]])/self.om)))
        mon["n"] += 1; mon["sat"] += (np.abs(d.actuator_force) >= 0.99*m.actuator_forcerange[:, 1]) & (m.actuator_forcelimited > 0)
        if kk % max(1, int(round(0.002/self.dt))) == 0:      # slip of every LOADED support point (S1c's slip gate, per loaded interval):
            # each sole sphere while it carries >= SPHERE_LOAD of body weight (a foot pivoting on its toes keeps its toes still while its
            # ankle moves), each knee's contact point while the knee carries >= KNEE_LOAD_FRAC
            items = [(("sphere", g), d.geom_xpos[g][:2].copy(), load.get(g, 0.0) > SPHERE_LOAD*self.Mg) for g in kin.foot_geoms]
            for f in FEET:
                kf, kp = knee[f]; items.append((("knee", f), (kp/kf)[:2].copy() if kf > 0 else None, kf > KNEE_LOAD_FRAC*self.Mg))
            for key, p, loaded in items:
                if loaded:
                    if self.slip_anchor.get(key) is None: self.slip_anchor[key] = p
                    sl = float(np.linalg.norm(p - self.slip_anchor[key]))
                    if sl > mon["slip_max"]: mon["slip_max"] = sl; mon["slip_where"] = (key[0] if key[0] == "knee" else kin.bname(int(m.geom_bodyid[key[1]])), str(key[1]), round(t, 3), kind)
                else: self.slip_anchor[key] = None
        if kk % max(1, int(round(0.01/self.dt))) == 0:
            q_ref, inf, s, _ = ref(t - t_ph); dk = self.dk
            dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
            td = float(np.arccos(np.clip(d.xmat[kin.torso].reshape(3, 3)[:, 2] @ dk.xmat[kin.torso].reshape(3, 3)[:, 2], -1, 1)))
            cz = float(abs(d.subtree_com[kin.pelvis][2] - dk.subtree_com[kin.pelvis][2]))
            mon["tilt_dev"] = max(mon["tilt_dev"], td); mon["comz_dev"] = max(mon["comz_dev"], cz)
            if (td > WB.FALL_TILT or cz > WB.FALL_COMZ) and mon["fall"] is None: mon["fall"] = (round(t, 3), "tilt" if td > WB.FALL_TILT else "comz", kind)
            if self.hold_tasks:      # S1's hold window: hand pose error and actuator saturation
                for t_ in self.hold_tasks:
                    p, R = WB.hand_pose(kin, d, t_["side"], t_["point"])
                    self.hold["pos"] = max(self.hold["pos"], float(np.linalg.norm(t_["pos"] - p))); self.hold["rot"] = max(self.hold["rot"], WB.rot_angle(t_["R"], R))
                self.hold["n"] += 1; self.hold["sat"] += (np.abs(d.actuator_force) >= 0.99*m.actuator_forcerange[:, 1]) & (m.actuator_forcelimited > 0)
            if self.travel_ref is not None:   # S1's foot travel: the support's flat feet / toes / knees vs their position at the reach start
                for key, p0 in self.travel_ref.items():
                    self.travel = max(self.travel, float(np.linalg.norm(self._support_pt(key) - p0)))
            if self.record and kk % max(1, int(round(0.02/self.dt))) == 0:
                self.trace.append(dict(t=round(t, 3), kind=kind, q=d.qpos.copy(), knee={f: round(knee[f][0], 1) for f in FEET},
                                       load={f: round(sum(load.get(g, 0.0) for g in C.feet.geoms[f]), 1) for f in FEET}))

    def _support_pt(self, key):
        it = key; d = self.d
        if it[0] == "flat": return d.site_xpos[self.C.feet.site[it[1]]].copy()
        return np.mean([w for _, _, w in self.C.points(d, (it,))], 0)

    def start_travel(self, spec):
        self.travel_ref = {norm_spec((it,))[0]: self._support_pt(norm_spec((it,))[0]) for it in spec}; self.travel = 0.0

    def summary(self):
        mon = self.mon; out = {k: v for k, v in mon.items() if k not in ("sat", "n", "knee", "cp_err_max")}
        out["sat_frac"] = float(np.max(mon["sat"]/max(mon["n"], 1)))
        out["sat_actuator"] = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(np.argmax(mon["sat"]))) if out["sat_frac"] > 0 else None
        out["cp_err_max_mm"] = np.round(1000*mon["cp_err_max"], 1).tolist(); out["slip_max_mm"] = round(1000*mon["slip_max"], 2)
        kn = {}
        for f in FEET:
            km = mon["knee"][f]
            if km["n"] == 0 and km["tau_max"] == 0: continue
            kn[f] = dict(f_max_N=round(km["f_max"], 1), f_mean_loaded_N=round(km["f_sum"]/max(km["n"], 1), 1), t_first=km["t_first"],
                         loc_z_mm=[round(1000*min(km["z_loc"]), 1), round(1000*max(km["z_loc"]), 1)] if km["z_loc"] else None,
                         loc_x_mm=[round(1000*min(km["x_loc"]), 1), round(1000*max(km["x_loc"]), 1)] if km["x_loc"] else None,
                         knee_tau_max_Nm=round(km["tau_max"], 1), knee_tau_util=round(km["tau_max"]/float(self.m.actuator_forcerange[self.knee_act[f], 1]), 3))
        out["knee"] = kn; out["tilt_dev"] = round(mon["tilt_dev"], 4); out["comz_dev_mm"] = round(1000*mon["comz_dev"], 1)
        out["phases"] = self.phase_log
        return out


# ------------------------------------------------------------------------------------------------ the reach program
def mirror_warp(sig):
    """Time warp of a reversed segment: the exact time reversal of the forward law (the dynamic CoP of a time-reversed reference is
    the same sequence of CoPs: velocities flip sign, accelerations and the velocity-squared terms do not)."""
    if sig is None: return None
    return lambda u: 1.0 - float(sig(1.0 - u))


def time_plan(m, kin, C, spec, d_start, segments, uniform=False):
    """Durations and warps of every segment of a reach by the timing rule (time_segment) on the support polygon of `spec` at the
    start posture. uniform=True: S1's own timing (wholebody.plan_times, its 8 s clip; for the identity test)."""
    out = []
    A, b, _ = C.polygon(d_start, spec) if spec != STAND else WB.support_polygon(kin, d_start)
    for sg in segments:
        if uniform:
            T = WB.plan_times(m, kin, dict(path=np.array(sg["path"]))) if len(sg["path"]) > 1 else 0.0
            out.append(dict(T=T, sigma=None, T_uniform=T, T_speed=T, static_min=None, dyn_margin=None, iters=0)); continue
        out.append(time_segment(m, kin, sg, (A, b)))
    return out


def reach_program(R, target, sol, spec, timing, start_q, stand_ref_comz):
    """Reach (S1b's timeline: T_PRE, the timed segments, T_SETTLE, the 2 s hold), then the return (the reach reversed, same timing
    law mirrored) and STAND_HOLD in the start posture. Returns a dict of S1's gates + the return's."""
    m, d, kin, C = R.m, R.d, R.kin, R.C
    tasks = WB._norm_tasks(target["hands"])
    for t_ in tasks: t_["feasible"] = bool(sol["feasible"])
    segs = sol["segments"]; Ts = [x["T"] for x in timing]; sig = [x["sigma"] for x in timing]
    ref = SegRef(m, C, spec, segs, Ts, sig, t0=WB.T_PRE)
    t1 = ref.t0 + ref.T_move; t2 = t1 + WB.T_SETTLE; t3 = t2 + WB.T_HOLD
    R.start_travel(spec); fin_q = ref.segs[-1]["path"][-1]
    ok, _ = R.run(ref, t2, spec, tasks, hold_from=WB.T_PRE, kind="reach")
    out = dict(T_move=round(ref.T_move, 3), reach_completed=bool(ok))
    if ok:
        R.hold_tasks = tasks
        ok, _ = R.run(lambda tl: ref(tl + t2), WB.T_HOLD, spec, tasks, hold_from=0.0, kind="hold"); R.hold_tasks = None
    dF = mujoco.MjData(m); dF.qpos[:] = fin_q; mujoco.mj_forward(m, dF)
    fin = []
    for t_ in tasks:
        p, Rh = WB.hand_pose(kin, d, t_["side"], t_["point"]); fin.append((float(np.linalg.norm(t_["pos"] - p)), WB.rot_angle(t_["R"], Rh), (t_["pos"] - p).tolist()))
    pel_drift = float(np.linalg.norm(d.xpos[kin.pelvis][:2] - dF.xpos[kin.pelvis][:2]))
    hsat = float(np.max(R.hold["sat"]/max(R.hold["n"], 1)))
    out.update(hold_pos_mm=round(1000*R.hold["pos"], 3) if R.hold["n"] else None, hold_rot_deg=round(float(np.degrees(R.hold["rot"])), 3) if R.hold["n"] else None,
               final_pos_mm=round(1000*max(f[0] for f in fin), 3), final_err_xyz_mm=[[round(1000*v, 2) for v in f[2]] for f in fin],
               pelvis_drift_mm=round(1000*pel_drift, 1), travel_mm=round(1000*R.travel, 2), hold_sat_frac=round(hsat, 3),
               self_at_hold_end=R.mon["self_contact"], fall_at_hold_end=R.mon["fall"], tilt_dev_reach=round(R.mon["tilt_dev"], 4))
    out["g_pose"] = bool(R.hold["n"] > 0 and R.hold["pos"] < WB.GATE_POS and R.hold["rot"] < WB.GATE_ROT)
    out["g_foot"] = bool(R.travel < WB.GATE_FOOT); out["g_pelvis"] = bool(pel_drift < WB.GATE_PELVIS); out["g_hold_env"] = bool(hsat < WB.SAT_FRAC)
    if not ok:
        out.update(returned=False); return out
    # ---- return: the reach reversed (mirrored law), the hands following their reference pose, the hold's sag ramped out
    rev = reverse_segments(segs); ref_r = SegRef(m, C, spec, rev, Ts[::-1], [mirror_warp(s_) for s_ in sig[::-1]], t0=0.0, stot_max=0.999)
    tasks_r = [dict(t_, sag_out=1.0) for t_ in tasks]
    ok, _ = R.run(ref_r, ref_r.t_end + 0.5, spec, tasks_r, hold_from=0.0, kind="return")
    out["returned"] = bool(ok)
    return out


def stand_check(R, spec_stand, q_stand, T=STAND_HOLD):
    """Hold the standing posture q_stand for T and decide whether the robot is standing again: no fall, both feet flat and each
    carrying >= STAND_LOAD of body weight, nothing but the feet on the floor, CoM height within STAND_COMZ of the standing posture."""
    m, kin, C = R.m, R.kin, R.C
    ref = SegRef(m, C, spec_stand, [dict(path=[q_stand], s=[0.0])], [0.0], t0=0.0, stot_max=0.0)
    ok, _ = R.run(ref, T, spec_stand, (), kind="stand")
    load, knee, _ = R.contacts_now(); dk = mujoco.MjData(m); dk.qpos[:] = q_stand; mujoco.mj_forward(m, dk)
    fl = {f: sum(load.get(g, 0.0) for g in C.feet.geoms[f]) for f in FEET}
    other = [kin.bname(int(m.geom_bodyid[g])) for g in load if g not in kin.foot_geoms]
    comz = float(abs(R.d.subtree_com[kin.pelvis][2] - dk.subtree_com[kin.pelvis][2]))
    st = dict(stand_foot_load_frac={f: round(v/R.Mg, 3) for f, v in fl.items()}, stand_other_floor=other, stand_comz_err_mm=round(1000*comz, 1))
    st["g_stand"] = bool(ok and R.mon["fall"] is None and all(v >= STAND_LOAD*R.Mg for v in fl.values()) and not other and comz < STAND_COMZ)
    return st


# ------------------------------------------------------------------------------------------------ kneel stances: planning
KNEEL_STEPS = (("front", 0.30), ("knee", -0.25))   # the stagger of a kneel, made by ONE S1c step: the front (standing) foot forward
                              # 0.30 m, or the kneeling foot back 0.25 m (the largest steps S1c's own transition model accepts: back
                              # 0.30 fails its IK check; two-step staggers fail it too). Kinematic probe 2026-10-27: the knee lands
                              # ~0.24 m ahead of its toes and, with the front foot flat, the hip must stay behind that foot's ankle
                              # (dorsiflexion stop), so the knee must land behind the front foot: a 0.20 m stagger does not converge
KNEE_HOVER = 0.015            # m: the descent ends with the knee this high; it is then lowered until it touches (TOUCH_LOAD)
KNEE_PRESS = 0.010            # m: the touchdown reference continues to this depth below the floor (it stops at the first load)
N_DOWN = 16                   # keyframes of a descent / rise (6 drifted 5.5-13 mm and 12 drifted 2.9-3.1 mm off the contacts between keyframes)
N_SHIFT = 4                   # keyframes of a CoM shift (joint-space chords between two contact-consistent postures drift off the
                              # contacts: 18 mm in one chord of a 10 cm shift, kinematic probe)
LIM_KNEEL = 0.05              # rad: every joint of a planned kneel keyframe stays this far inside its range (a joint at its stop is not
                              # an actuator; the kinematic probe put both ankles on their dorsiflexion stops without it)
KNEEL_IK_TOL = 5e-4           # m: contact residual of a kneel keyframe (stance.IK_TOL is 2e-4 for two flat feet)
W_PULL_RISE = 10.0            # posture pull of the rise IK toward its descent counterpart (the weak default let one frame switch branch:
                              # a 0.56 rad jump, 12 mm off the contacts between frames, kinematic probe)
T_KNEEL_MIN = dict(shift=ST.T_SHIFT, down=2.0, touch=ST.T_LOWER, settle=ST.T_SHIFT, unload=ST.T_SHIFT, up=2.0, heel=ST.T_LOWER, back=ST.T_BACK)
DYN_MARGIN_TR = ST.SS_COP_MIN - 0.002   # dynamic-CoP margin of a transition phase: S1c's transition CoP margin with evaluate's tolerance


def _yaw_of_stance(C, d):
    return ST.stance_frame(C.feet, d)[1]


def _cheb(C, d, spec):
    A, b, V = C.polygon(d, spec); return chebyshev_centre(A, b)


def kneel_frames(m, kin, C, q_s, A, B, both=False, q_k1=None, spec_k1=None):
    """Keyframes of a kneel of leg A from the standing posture q_s (both feet flat; B the front foot), all IK with the contacts
    hard (contact_ik, LIM_KNEEL inside every range):
      shift  : CoM to the max-margin point P of the transition support (B flat + A toes), both feet flat
      down   : A pivots on its toes, the knee lowers from its standing height to KNEE_HOVER (CoM at P, pelvis upright)
      touch  : the knee reference continues to KNEE_PRESS below the floor (executed until the knee carries TOUCH_LOAD)
      kneel  : the kneel posture: B flat, A toes, A knee on the floor, CoM at the max-margin point of that support
    both=True plans the second knee (B) from the one-knee kneel q_k1 the same way (support A knee + A toes + B toes).
    Returns dict(groups=[(kind, [q...], spec, dyn spec)], q_kneel, spec_kneel, report)."""
    d = mujoco.MjData(m); d.qpos[:] = q_s if not both else q_k1; mujoco.mj_forward(m, d); yaw = _yaw_of_stance(C, d)
    if not both: start_spec = (("flat", A), ("flat", B)); tr_spec = (("flat", B), ("toes", A)); L = A; q0 = q_s
    else: start_spec = spec_k1; kA = [it for it in spec_k1 if it[0] == "knee"][0]; tr_spec = (kA, ("toes", A), ("toes", B)); L = B; q0 = q_k1
    ref_tr = C.snapshot(d, tr_spec); rep = dict(ik_worst=0.0, notes=[])
    if not both: q0 = ST.arms_abducted(kin, q0)     # S1c's transition convention: arms abducted by ARM_ABD (they return in the reach)
    Pc, rP = _cheb(C, d, tr_spec)
    def ik(q_init, spec, ref, label="", **kw):
        q, res, parts = contact_ik(m, kin, C, q_init, spec, ref, pelvis_yaw=yaw, lim_margin=LIM_KNEEL, iters=150, **kw)
        w = max(v for k_, v in parts.items() if k_ in ("contacts",) or k_.startswith("lowest_z"))
        rep["ik_worst"] = max(rep["ik_worst"], w); rep.setdefault("frames", []).append((label, round(1000*w, 2), round(1000*parts.get("com", 0.0), 1)))
        return q, parts
    # the kneel posture (iterate the CoM target onto the centre of the kneel support as the knee point settles)
    q = q0.copy()
    for _ in range(3):
        dq_ = mujoco.MjData(m); dq_.qpos[:] = q; mujoco.mj_forward(m, dq_)
        kl = C.knee_lowest(dq_, L)[1]; Pk, _ = _cheb(C, dq_, tr_spec + (("knee", L, kl),))
        q, parts_k = ik(q, tr_spec, ref_tr, label="kneel", com_xy=Pk, extra=[("lowest_z", L, 0.0)], q_pull=q0)
    dk = mujoco.MjData(m); dk.qpos[:] = q; mujoco.mj_forward(m, dk); kl = tuple(float(x) for x in C.knee_lowest(dk, L)[1])
    spec_kneel = norm_spec(tr_spec + (("knee", L, kl),)); q_kneel = q
    # the CoM during the descent: where the kneel posture has it, if that point is inside the transition support (B flat + A toes) by
    # S1c's transition margin (it is behind the front foot, so the hip can drop behind that foot's ankle); else the support's centre
    dk_ = mujoco.MjData(m); dk_.qpos[:] = q_kneel; mujoco.mj_forward(m, dk_); ck = dk_.subtree_com[kin.pelvis][:2].copy()
    At, bt, _ = C.polygon(d, tr_spec); P = ck if float(np.min(bt - At @ ck)) >= ST.SS_COP_MIN + 0.002 else Pc
    rep["P_from"] = "kneel_com" if P is ck else "centre"; rep["P_margin_mm"] = round(1000*float(np.min(bt - At @ P)), 1)
    # shift (all start contacts held): the CoM along the straight line to P, N_SHIFT frames
    c0 = d.subtree_com[kin.pelvis][:2].copy(); shift = [q_s if not both else q_k1]; qc = q0.copy(); ref0 = C.snapshot(d, start_spec)
    for j in range(1, N_SHIFT + 1):
        qc, _ = ik(qc, start_spec, ref0, label=f"shift{j}", com_xy=c0 + j/N_SHIFT*(P - c0), q_pull=q0); shift.append(qc.copy())
    q_shift = qc
    # descent = ONE family of postures parameterised by the height of the kneeling leg's knee JOINT (smooth; the knee zone's lowest
    # vertex switches): the transition contacts held (the foot pitches freely about its toe line), the CoM at P, pelvis upright,
    # pulled along q_shift -> q_kneel. Hover / touched / press = the knee-joint heights at which the knee zone's lowest point is at
    # KNEE_HOVER / 0 / -KNEE_PRESS (bisection, warm-started on the family).
    kb = C.knee_body[L]; ds = mujoco.MjData(m); ds.qpos[:] = q_shift; mujoco.mj_forward(m, ds); h0 = float(ds.xpos[kb][2])
    dg = mujoco.MjData(m); dg.qpos[:] = q_kneel; mujoco.mj_forward(m, dg); h1 = float(dg.xpos[kb][2])
    def at(h, q_init):
        u = float(np.clip((h0 - h)/max(h0 - h1, 1e-6), 0, 1.2)); q_pull = q_shift + u*(q_kneel - q_shift); q_pull[3:7] /= np.linalg.norm(q_pull[3:7])
        q, parts = ik(q_init, tr_spec, ref_tr, label=f"h{h:.3f}", com_xy=P, extra=[("body_z", kb, h)], q_pull=q_pull)
        dq_ = mujoco.MjData(m); dq_.qpos[:] = q; mujoco.mj_forward(m, dq_); return q, float(C.knee_lowest(dq_, L)[0][2])
    def h_for(z_t, q_init):
        lo, hi = h1 - 0.03, h1 + 0.05          # knee-joint heights bracketing the zone's lowest point at z_t
        for _ in range(16):
            mid = 0.5*(lo + hi); _, z_m = at(mid, q_init)
            if z_m > z_t: hi = mid
            else: lo = mid
        return 0.5*(lo + hi)
    h_h = h_for(KNEE_HOVER, q_kneel); h_t = h_for(0.0, q_kneel); h_p = h_for(-KNEE_PRESS, q_kneel)
    down = [q_shift]; qc = q_shift.copy()
    for j in range(1, N_DOWN + 1):
        qc, _ = at(h0 + j/N_DOWN*(h_h - h0), qc); down.append(qc.copy())
    q_touch, zt = at(h_t, down[-1]); q_press, zp = at(h_p, q_touch); _, zh = at(h_h, down[-1])
    rep.update(knee_joint_h=[round(h0, 4), round(h_h, 4), round(h_t, 4), round(h_p, 4)], z_hover=round(zh, 5), z_touch=round(zt, 5), z_press=round(zp, 5))
    # settle: from the touched posture the CoM moves to the kneel support's centre, all three contacts held
    dt_ = mujoco.MjData(m); dt_.qpos[:] = q_touch; mujoco.mj_forward(m, dt_); kl_t = tuple(float(x) for x in C.knee_lowest(dt_, L)[1])
    spec_t = norm_spec(tr_spec + (("knee", L, kl_t),)); ref_t = C.snapshot(dt_, spec_t); Pk, _ = _cheb(C, dt_, spec_t)
    settle = [q_touch]; qc = q_touch.copy()
    for j in range(1, N_SHIFT + 1):
        qc, _ = ik(qc, spec_t, ref_t, label=f"settle{j}", com_xy=P + j/N_SHIFT*(Pk - P), q_pull=q_kneel); settle.append(qc.copy())
    q_kneel = qc; spec_kneel = spec_t
    groups = [("shift", shift, start_spec), ("down", down, tr_spec), ("touch", [down[-1], q_touch, q_press], tr_spec), ("settle", settle, spec_kneel)]
    return dict(groups=groups, q_kneel=q_kneel, spec_kneel=spec_kneel, tr_spec=tr_spec, start_spec=start_spec, P=P, report=rep)


def frames_check(m, kin, C, groups, n_dense=10):
    """Transition checks of every keyframe and of the interpolated reference between keyframes (n_dense samples per interval):
    contact residual of the group's support (planned contacts move < 3 mm), static CoP margin in the group's support polygon,
    contact forces admissible and static torques within the ratings, joint limits, leg-leg / arm-body / non-support floor
    clearances. Returns (margin (normalised, >= 0 passes), binding list, report)."""
    vals = []; rep = dict(contact_drift_mm=0.0, cop_min_mm=1e3, torque_max=0.0, leg_clear_min_mm=1e3, arm_clear_min_mm=1e3, floor_min_mm=1e3,
                          limit_min=1e3, forces_ok=True)
    feet = C.feet; d = mujoco.MjData(m)
    for kind, qs, spec in groups:
        d.qpos[:] = qs[0]; mujoco.mj_forward(m, d); ref = C.snapshot(d, spec); sk = _support_geoms(C, spec)
        f = RM.ref_fn(qs, list(np.linspace(0, 1, len(qs))))
        for s in np.linspace(0, 1, (len(qs) - 1)*n_dense + 1):
            d.qpos[:] = f(s); mujoco.mj_forward(m, d)
            if kind not in ("touch",): rep["contact_drift_mm"] = max(rep["contact_drift_mm"], 1000*float(np.max(np.abs(C.eq_err(d, spec, ref)))))
            A, b, V = C.polygon(d, spec); rep["cop_min_mm"] = min(rep["cop_min_mm"], 1000*float(np.min(b - A @ d.subtree_com[kin.pelvis][:2])))
            if abs(s*(len(qs) - 1) - round(s*(len(qs) - 1))) < 1e-9:     # keyframes: forces, torques, limits, clearances
                _, tau, util, ok = contact_forces(m, kin, C, d, spec); rep["forces_ok"] &= bool(ok); rep["torque_max"] = max(rep["torque_max"], float(np.max(util)))
                for j in range(1, m.njnt):
                    if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and "hand" not in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""):
                        v = d.qpos[m.jnt_qposadr[j]]; rep["limit_min"] = min(rep["limit_min"], float(min(v - m.jnt_range[j][0], m.jnt_range[j][1] - v)))
                rep["leg_clear_min_mm"] = min(rep["leg_clear_min_mm"], 1000*feet.leg_clearance(d)); rep["arm_clear_min_mm"] = min(rep["arm_clear_min_mm"], 1000*ST.arm_clearance(m, kin, d))
                ft = np.zeros(6)
                for g in kin.robot_geom_set:
                    if g in kin.foot_geoms or g in sk: continue
                    if any(it[0] == "knee" and g == C.knee_geom[it[1]] for it in spec): continue
                    if kind in ("touch", "up") and any(g == C.knee_geom[x] for x in FEET): continue   # the knee is on the floor at the start of a rise
                    if kind in ("up",) and any(g == C.knee_geom[x] for x in FEET): continue
                    rep["floor_min_mm"] = min(rep["floor_min_mm"], 1000*float(mujoco.mj_geomDistance(m, d, kin.floor, g, 0.1, ft)))
                for it in spec:
                    if it[0] == "knee": rep["floor_min_mm"] = min(rep["floor_min_mm"], 1000*float(C.shank_low(d, it[1])[0][2]))
    vals = [("contact_drift", (3.0 - rep["contact_drift_mm"])/3.0), ("cop", (rep["cop_min_mm"] - 1000*ST.SS_COP_MIN)/(1000*ST.SCALE["ss_cop"])),
            ("forces", 1.0 if rep["forces_ok"] else -1.0), ("torque", (1.0 - rep["torque_max"])/ST.SCALE["ss_torque"]),
            ("limits", (rep["limit_min"] - 0.5*LIM_KNEEL)/0.05), ("leg", (rep["leg_clear_min_mm"] - 1000*ST.LEG_CLEAR)/(1000*ST.SCALE["leg"])),
            ("arm", (rep["arm_clear_min_mm"] - 1000*ST.ARM_CLEAR)/(1000*ST.SCALE["leg"])), ("floor", (rep["floor_min_mm"] - 1000*SHANK_CLEAR)/5.0)]
    mn = min(v for _, v in vals); return float(mn), [k for k, v in vals if v < 0], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rep.items()}


def project_inside(A, b, c, margin):
    """The point of {x: A x <= b - margin} nearest to c (c itself if inside)."""
    if float(np.min(b - margin - A @ c)) >= 0: return np.asarray(c, float).copy()
    x, ok = WB.qp_solve(np.eye(2), -np.asarray(c, float), None, None, -A, -(b - margin), np.full(2, -10.0), np.full(2, 10.0))
    return x


def kneel_plan(m, kin, C, q_s, A, B, n_knees):
    """The kneel transition of one candidate from the standing posture q_s (after its stagger step): one knee (A) or both (A then B).
    Returns dict(ok, margin, binding, groups, q_kneel, spec_kneel, report)."""
    kf = kneel_frames(m, kin, C, q_s, A, B); groups = list(kf["groups"]); reps = [kf["report"]]
    out = dict(q_kneel=kf["q_kneel"], spec_kneel=kf["spec_kneel"], P=[kf["P"]])
    if n_knees == 2:
        kf2 = kneel_frames(m, kin, C, q_s, A, B, both=True, q_k1=kf["q_kneel"], spec_k1=kf["spec_kneel"])
        groups += kf2["groups"]; reps.append(kf2["report"]); out.update(q_kneel=kf2["q_kneel"], spec_kneel=kf2["spec_kneel"]); out["P"].append(kf2["P"])
    mg, bind, rep = frames_check(m, kin, C, groups)
    vals = [mg]
    for r in reps:            # the knee must actually reach the floor in the planned family
        reach = (1e-3 - abs(r["z_touch"]))/1e-3; vals.append(reach)
        if reach < 0: bind.append("knee_reach")
        if r["ik_worst"] > KNEEL_IK_TOL: vals.append((KNEEL_IK_TOL - r["ik_worst"])/KNEEL_IK_TOL); bind.append("ik")
    dk = mujoco.MjData(m); dk.qpos[:] = out["q_kneel"]; mujoco.mj_forward(m, dk); Ak, bk, _ = C.polygon(dk, out["spec_kneel"])
    km = float(np.min(bk - Ak @ dk.subtree_com[kin.pelvis][:2])); vals.append((km - WB.COM_MARGIN)/ST.SCALE["com"])
    if km < WB.COM_MARGIN: bind.append("kneel_cop")
    out.update(ok=bool(min(vals) >= 0), margin=float(min(vals)), binding=sorted(set(bind)), groups=groups, check=rep, report=reps, kneel_com_margin_mm=round(1000*km, 1),
               pelvis_z=round(float(dk.xpos[kin.pelvis][2]), 3))
    return out


def rise_groups(m, kin, C, q_meas, spec_kneel, desc_groups, q_stand_ref, A, B, n_knees):
    """The way up from the measured kneel (q_meas on its measured support spec_kneel): the descent retraced. Every descent keyframe
    is re-solved, in reverse order, for the MEASURED contacts and pulled toward its planned counterpart (so the rise stays on the
    descent's family): unload (reverse settle: the CoM back to where it was during the descent, all contacts held), up (reverse
    down: the knee joint back to its standing height, the foot pitching back about its toes; its last frame puts the foot flat where
    it stood), back (reverse shift: the CoM over the standing stance, arms as before the kneel). desc_groups: the executed
    descent's groups [(kind, frames, spec)] in order. Returns [(kind, frames, spec)]."""
    d = mujoco.MjData(m); d.qpos[:] = q_meas; mujoco.mj_forward(m, d); yaw = _yaw_of_stance(C, d); groups = []; q = q_meas.copy(); spec = norm_spec(spec_kneel)
    per_knee = [desc_groups[i:i + 4] for i in range(0, len(desc_groups), 4)]          # (shift, down, touch, settle) per knee
    legs = [A, B][:n_knees]
    def ik(q_init, sp, ref, **kw): return contact_ik(m, kin, C, q_init, sp, ref, pelvis_yaw=yaw, lim_margin=LIM_KNEEL, iters=150, w_pull=W_PULL_RISE, **kw)[0]
    for L, (g_shift, g_down, g_touch, g_settle) in reversed(list(zip(legs, per_knee))):
        kn = [it for it in spec if it[0] == "knee" and it[1] == L][0]; rem = tuple(it for it in spec if it != kn)
        d.qpos[:] = q; mujoco.mj_forward(m, d); ref_all = C.snapshot(d, spec); ref_rem = C.snapshot(d, rem)
        dd = mujoco.MjData(m); dd.qpos[:] = g_down[1][-1]; mujoco.mj_forward(m, dd); P_plan = dd.subtree_com[kin.pelvis][:2].copy()
        Ar, br, _ = C.polygon(d, rem); P = project_inside(Ar, br, P_plan, ST.SS_COP_MIN + 0.005)
        c0 = d.subtree_com[kin.pelvis][:2].copy(); unload = [q.copy()]; qc = q.copy(); st = g_settle[1][::-1]
        for j in range(1, N_SHIFT + 1):
            qc = ik(qc, spec, ref_all, com_xy=c0 + j/N_SHIFT*(P - c0), q_pull=st[min(j, len(st) - 1)]); unload.append(qc.copy())
        groups.append(("unload", unload, spec)); q = qc
        kb = C.knee_body[L]; dn = g_down[1][::-1]; up = [q.copy()]; dr = mujoco.MjData(m)
        dr.qpos[:] = q_stand_ref if L == A else g_shift[1][0]; mujoco.mj_forward(m, dr); sid = C.feet.site[L]
        # the flat foot where its toes ARE (the pre-kneel flat pose moved with the measured toe line: toes may have crept)
        tp = np.array([w for _, _, w in C.points(dr, (("toes", L),))]); tm_ = np.array([w for _, _, w in C.points(d, (("toes", L),))])
        dpsi = float(np.arctan2(*(tm_[0] - tm_[1])[[1, 0]]) - np.arctan2(*(tp[0] - tp[1])[[1, 0]])); Rz_ = ST.Rz(dpsi)
        p_f = tm_.mean(0) + Rz_ @ (dr.site_xpos[sid] - tp.mean(0)); p_f[2] = dr.site_xpos[sid][2] + (tm_.mean(0)[2] - tp.mean(0)[2])
        flat = (p_f, Rz_ @ dr.site_xmat[sid].reshape(3, 3))
        rem_noL = tuple(it for it in rem if not (it[0] == "toes" and it[1] == L)); ref_noL = C.snapshot(d, rem_noL)
        # the foot pitch of every descent frame about its toe line (0 = flat), replayed in reverse about the MEASURED toe line: the heel
        # comes down monotonically and lands exactly flat (a knee-height parameterisation let the reference press the heel 4 mm into the
        # floor and lift the toes; at 0.5 ms the robot followed it and tipped back)
        dz = mujoco.MjData(m); dz.qpos[:] = dn[-1]; mujoco.mj_forward(m, dz); Rflat_plan = dz.site_xmat[sid].reshape(3, 3).copy()
        tz = np.array([w for _, _, w in C.points(dz, (("toes", L),))]); ax_p = tz[0] - tz[1]; ax_p /= np.linalg.norm(ax_p)
        phis = []
        for qd in dn:
            dz.qpos[:] = qd; mujoco.mj_forward(m, dz); phis.append(float(np.dot(WB.rotvec(dz.site_xmat[sid].reshape(3, 3) @ Rflat_plan.T), ax_p)))
        tm2 = np.array([w for _, _, w in C.points(d, (("toes", L),))]); ax_m = tm2[0] - tm2[1]; ax_m /= np.linalg.norm(ax_m); cm_ = tm2.mean(0)
        for j in range(1, len(dn)):
            Rr = WB.axis_angle(ax_m, phis[j]); pf = cm_ + Rr @ (flat[0] - cm_); Rf = Rr @ flat[1]
            qc = ik(qc, rem_noL, ref_noL, com_xy=P, extra=[("pose6", sid, pf, Rf)], q_pull=dn[j]); up.append(qc.copy())
        groups.append(("up", up, rem)); q = qc; spec = norm_spec(rem_noL + (("flat", L),))
        if L == A or n_knees == 1:
            # back: the CoM to the standing stance's position relative to its feet, arms back to the standing posture's
            d.qpos[:] = q; mujoco.mj_forward(m, d); ref_s = C.snapshot(d, spec); ds = mujoco.MjData(m); ds.qpos[:] = q_stand_ref; mujoco.mj_forward(m, ds)
            c_t = ds.subtree_com[kin.pelvis][:2] - anchor_xy(C, ds, STAND) + anchor_xy(C, d, STAND); c0 = d.subtree_com[kin.pelvis][:2].copy()
            back = [q.copy()]; qc = q.copy(); arm_q = sum((kin.arm_q[s_] for s_ in SIDES), [])
            for j in range(1, N_SHIFT + 1):
                qc = qc.copy(); qc[arm_q] = q[arm_q] + j/N_SHIFT*(q_stand_ref[arm_q] - q[arm_q])
                qc = contact_ik(m, kin, C, qc, spec, ref_s, com_xy=c0 + j/N_SHIFT*(c_t - c0), pelvis_yaw=yaw, iters=150, q_pull=q_stand_ref)[0]; back.append(qc.copy())
            groups.append(("back", back, spec)); q = qc
        else:
            # between the knees: the CoM back into the one-knee support (reverse of the second knee's shift)
            d.qpos[:] = q; mujoco.mj_forward(m, d); ref_s = C.snapshot(d, spec); A1, b1, _ = C.polygon(d, spec)
            c_t = project_inside(A1, b1, d.subtree_com[kin.pelvis][:2], WB.COM_MARGIN); c0 = d.subtree_com[kin.pelvis][:2].copy(); back = [q.copy()]; qc = q.copy()
            for j in range(1, N_SHIFT + 1):
                qc = ik(qc, spec, ref_s, com_xy=c0 + j/N_SHIFT*(c_t - c0), q_pull=g_shift[1][0]); back.append(qc.copy())
            groups.append(("back", back, spec)); q = qc
    return groups


# ------------------------------------------------------------------------------------------------ the stance + kneel planner
def kneel_candidates(feet, d, targets):
    """Generic kneel candidates, after every standing candidate (transition cost: knees, then the stagger step's length): for one knee,
    then both knees; the leg nearer the hand-target centroid first (both when the centroid is within S1c's NEAR_Y of the midline);
    the stagger made by one S1c step (KNEEL_STEPS: the kneeling foot back or the front foot forward). Each = dict(knees, leg, front,
    steps (S1c candidate))."""
    o, yaw = ST.stance_frame(feet, d)
    c = np.mean([np.asarray(t["pos"], float)[:2] for t in targets], 0); cy = float((ST.Rz(-yaw)[:2, :2] @ (c - o))[1])
    legs = ["left", "right"] if abs(cy) < ST.NEAR_Y else (["left", "right"] if cy > 0 else ["right", "left"])
    out = []
    for nk in (1, 2):
        for L in legs:
            B = "left" if L == "right" else "right"
            for who, dist in sorted(KNEEL_STEPS, key=lambda x: abs(x[1])):
                step = (B, dist, 0.0, 0.0) if who == "front" else (L, dist, 0.0, 0.0)
                out.append(dict(knees=nk, leg=L, front=B, steps=[step], label=f"kneel{nk} {L} ({who} {dist:+.2f})"))
    return out


def _slim_steps(cand):
    return [list(x) for x in cand]


def plan_kneel_candidate(m, kin0, C, feet, q0, frame, kc, targets):
    """Plan one kneel candidate: the stagger step (S1c's transition model, frozen), the kneel transition (kneel_plan), the rise
    (rise_groups from the planned kneel; a kneel the robot cannot get up from is not admissible), then S1d's motion plan from the
    kneel on its support (support_ctx), unchecked first and with the dense path check when it is feasible or executable."""
    t0 = time.time(); row = dict(family="kneel", label=kc["label"], knees=kc["knees"], leg=kc["leg"], cand=_slim_steps(kc["steps"]))
    ev = ST.eval_candidate(m, kin0, feet, q0, [tuple(x) for x in kc["steps"]], targets, frame, reach=False)
    row.update(transition_margin=ev["transition_margin"], transition_binding=ev["transition_binding"])
    if ev["transition_margin"] < 0: row["eval_s"] = round(time.time() - t0, 1); return row, None
    q_s = np.array(ev["q_stance"]); kp = kneel_plan(m, kin0, C, q_s, kc["leg"], kc["front"], kc["knees"])
    row.update(kneel_ok=kp["ok"], kneel_margin=round(kp["margin"], 3), kneel_binding=kp["binding"], kneel_check=kp["check"], kneel_com_margin_mm=kp["kneel_com_margin_mm"], kneel_pelvis_z=kp["pelvis_z"])
    if not kp["ok"]: row["eval_s"] = round(time.time() - t0, 1); return row, None
    rg = rise_groups(m, kin0, C, kp["q_kneel"], kp["spec_kneel"], kp["groups"], ST.arms_abducted(kin0, q_s), kc["leg"], kc["front"], kc["knees"])
    rm, rb, rr = frames_check(m, kin0, C, rg); row.update(rise_margin=round(rm, 3), rise_binding=rb, rise_check=rr)
    if rm < 0: row["eval_s"] = round(time.time() - t0, 1); return row, None
    dk = mujoco.MjData(m); dk.qpos[:] = kp["q_kneel"]; mujoco.mj_forward(m, dk)
    with support_ctx(C, kp["spec_kneel"], dk):
        sol = RM.plan_motion(m, kp["q_kneel"], targets, check=False)
        row.update(RM.slim(sol))
        if sol["feasible"] or RM.executable(sol):
            sol = RM.plan_motion(m, kp["q_kneel"], targets, check=True); row.update(RM.slim(sol))
    row["spec_kneel"] = [list(x) for x in kp["spec_kneel"]]; row["eval_s"] = round(time.time() - t0, 1)
    return row, sol


def plan_reach(targets, s1d_plan, verbose=False):
    """S1e's stance choice: S1d's search over S1c's standing candidates (s1d_plan: its result, the same code), then the kneel candidates
    in their transition-cost order, by S1c/S1d's rule: the first candidate whose plan is feasible and passes the path check; else the
    smallest-residual executable plan; else refused (no motion)."""
    P = ST._planner_model(); m = P["m"]; kin0 = P["kin"]; feet = P["feet"]; q0 = P["q0"]; C = Contacts(m, kin0)
    d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d); frame = ST.stance_frame(feet, d)
    t0 = time.time(); tried = [dict(r, family="stand") for r in s1d_plan["tried"]]
    ch = s1d_plan["choice"]
    if ch is not None and ch.get("feasible") and ch.get("executable"):
        c = dict(ch, family="stand"); return dict(choice=c, rule=c["rule"], refused=False, tried=tried, kneel_tried=[], plan_s=s1d_plan["plan_s"], code_sha=code_sha(), s1d_sha=s1d_plan["code_sha"])
    execs = [dict(ch, family="stand")] if ch is not None else []; choice = None; ktried = []
    for kc in kneel_candidates(feet, d, targets):
        row, sol = plan_kneel_candidate(m, kin0, C, feet, q0, frame, kc, targets)
        if verbose: print(json.dumps({k: v for k, v in row.items() if k not in ("path_check", "phases", "kneel_check", "rise_check")}, default=float), flush=True)
        if sol is not None and sol["executable"]:
            row["planned"] = dict(seg_phase=sol["seg_phase"], segments=[dict(path=[np.asarray(q).tolist() for q in sg["path"]], s=list(sg["s"])) for sg in sol["segments"]])
        ktried.append(row)
        if sol is not None and sol["feasible"] and sol["executable"]:
            choice = dict(row, rule="first feasible in transition-cost order with a passing path check (a kneel)"); break
        if sol is not None and sol["executable"]: execs.append(row)
    if choice is None and execs:
        choice = dict(min(execs, key=lambda r: r["res_pos_mm"]), rule="no feasible candidate: the smallest-residual executable plan (residual within the pose gate, constraints met, path check passed)")
    for r in ktried:
        if choice is None or r is not choice and r.get("label") != choice.get("label"): r.pop("planned", None)
    return dict(choice=choice, rule=None if choice is None else choice["rule"], refused=choice is None, tried=tried, kneel_tried=ktried,
                plan_s=round(s1d_plan["plan_s"] + time.time() - t0, 1), kneel_plan_s=round(time.time() - t0, 1), code_sha=code_sha(), s1d_sha=s1d_plan["code_sha"])


def s1d_plan(target):
    """S1d's plan (frozen code): read from results/reach_motion/plans when cached there at S1d's sha, else computed and cached under
    OUT/plans (results/reach_motion is never written)."""
    sha = RM.code_sha(); src = f"{RM.OUT}/plans/s1d_{target.get('id', 'x')}_{ST._tkey(target)}_{sha}.json"
    if os.path.exists(src): return json.load(open(src))
    os.makedirs(f"{OUT}/plans", exist_ok=True); path = f"{OUT}/plans/s1d_{target.get('id', 'x')}_{ST._tkey(target)}_{sha}.json"
    if os.path.exists(path): return json.load(open(path))
    pl = RM.plan_reach(target["hands"]); json.dump(pl, open(path, "w"), indent=1, default=float)
    return pl


def plan_cached(target, verbose=False):
    os.makedirs(f"{OUT}/plans", exist_ok=True)
    path = f"{OUT}/plans/s1e_{target.get('id', 'x')}_{ST._tkey(target)}_{code_sha()}.json"
    if os.path.exists(path): return json.load(open(path))
    pl = plan_reach(target["hands"], s1d_plan(target), verbose=verbose); json.dump(pl, open(path, "w"), indent=1, default=float)
    return pl


# ------------------------------------------------------------------------------------------------ execution
def _group_seg(frames):
    return dict(path=[np.asarray(q, float) for q in frames], s=list(np.linspace(0.0, 1.0, len(frames))))


def time_group(m, kin, C, kind, frames, spec):
    """Duration and warp of a transition group by the timing rule (the reference's dynamic CoP inside the group's support polygon by
    S1c's transition margin) and S1c's minimum phase durations."""
    seg = _group_seg(frames); d = mujoco.MjData(m); d.qpos[:] = frames[0]; mujoco.mj_forward(m, d); A, b, _ = C.polygon(d, spec)
    tm = time_segment(m, kin, seg, (A, b), T_min=T_KNEEL_MIN.get(kind, T_SEG_MIN), margin=DYN_MARGIN_TR)
    if tm["T"] is None: return None, None, tm
    return max(tm["T"], T_KNEEL_MIN.get(kind, T_SEG_MIN)), tm["sigma"], tm


def run_group(R, kind, frames, spec, until=None, until_hold=0.0, timing_log=None):
    T, sig, tm = time_group(R.m, R.kin, R.C, kind, frames, spec)
    if timing_log is not None: timing_log.append(dict(kind=kind, T=None if T is None else round(T, 2), T_uniform=tm.get("T_uniform"), static_min_mm=None if tm.get("static_min") is None else round(1000*tm["static_min"], 1)))
    if T is None: return False, 0.0, "timing"
    ref = SegRef(R.m, R.C, spec, [_group_seg(frames)], [T], [sig], t0=0.0, stot_max=0.0)
    ok, el = R.run(ref, T, spec, (), kind=kind, until=until, until_hold=until_hold)
    return ok, el, None


def hold_posture(R, q, spec, T, kind):
    ref = SegRef(R.m, R.C, spec, [dict(path=[q], s=[0.0])], [0.0], t0=0.0, stot_max=0.0)
    return R.run(ref, T, spec, (), kind=kind)[0]


def execute_kneel(R, A, B, n_knees, q_stand, rep):
    """Kneel down on the plant from the measured standing posture: per knee, its descent re-solved from the measured state
    (kneel_frames), checked (frames_check; a failed check aborts before anything moves: refused_kneel), executed group by group
    with the timing rule: shift, down (the knee zone allowed on the floor from here: the planned kneel), touch (until the knee
    carries TOUCH_LOAD; the measured posture is then held 0.2 s), settle (re-solved for the MEASURED contacts: the knee point is the
    knee zone's lowest vertex as it touched). Returns (ok, spec_kneel (measured), groups executed) and fills rep."""
    m, kin, C, d = R.m, R.kin, R.C, R.d; groups_done = []; spec = None; q = d.qpos.copy(); rep.setdefault("kneel", [])
    for k in range(n_knees):
        L = A if k == 0 else B
        t_ = time.time(); kf = kneel_frames(m, kin, C, q, A, B) if k == 0 else kneel_frames(m, kin, C, None, A, B, both=True, q_k1=q, spec_k1=spec)
        mg, bind, chk = frames_check(m, kin, C, kf["groups"]); kr = dict(knee=L, plan_margin=round(mg, 3), plan_binding=bind, plan_s=round(time.time() - t_, 1),
                                                                    z_touch=kf["report"].get("z_touch"), timing=[]); rep["kneel"].append(kr)
        if mg < 0 or abs(kf["report"].get("z_touch", 1.0)) > 1e-3: kr["result"] = "refused_kneel"; return False, None, groups_done
        (k_sh, f_sh, s_sh), (k_dn, f_dn, s_dn), (k_tc, f_tc, s_tc), (k_st, f_st, s_st) = kf["groups"]
        ok, _, why = run_group(R, "shift", f_sh, s_sh, timing_log=kr["timing"]); groups_done.append(("shift", f_sh, s_sh))
        if not ok: kr["result"] = "fell_in_shift" if why is None else "timing"; return False, None, groups_done
        R.kneel_ok.add(L)
        ok, _, why = run_group(R, "down", f_dn, s_dn, timing_log=kr["timing"]); groups_done.append(("down", f_dn, s_dn))
        if not ok: kr["result"] = "fell_in_down" if why is None else "timing"; return False, None, groups_done
        Mg = R.Mg
        ok, el, why = run_group(R, "touch", f_tc, s_tc, until=lambda r, L=L: r.contacts_now()[1][L][0] > TOUCH_LOAD*Mg, timing_log=kr["timing"])
        if R.mon["fall"] is not None: kr["result"] = "fell_in_touch"; return False, None, groups_done
        kr["touch_event"] = bool(ok); kr["touch_t"] = round(R.t, 3)
        q_meas = d.qpos.copy(); w, kl = C.knee_lowest(d, L)
        _, knee_now, _ = R.contacts_now(); kf_now, kp_now = knee_now[L]
        loc = (d.xmat[C.knee_body[L]].reshape(3, 3).T @ (kp_now/kf_now - d.xpos[C.knee_body[L]])) if kf_now > 0 else kl
        kr["knee_point_plan_local_mm"] = np.round(1000*np.asarray(kf["spec_kneel"][-1][2]), 1).tolist(); kr["knee_point_touch_local_mm"] = np.round(1000*loc, 1).tolist()
        dpl = mujoco.MjData(m); dpl.qpos[:] = f_st[-1]; mujoco.mj_forward(m, dpl)
        kr["knee_place_err_mm"] = round(1000*float(np.linalg.norm(w[:2] - C.knee_lowest(dpl, L)[0][:2])), 1)
        groups_done.append(("touch", [f_tc[0], q_meas], s_tc))
        if not hold_posture(R, q_meas, s_tc, 0.2, "touch_hold"): kr["result"] = "fell_in_touch"; return False, None, groups_done
        # settle, re-solved for the measured contacts
        spec_m = norm_spec(tuple(s_tc) + (("knee", L, tuple(float(x) for x in kl)),)); dm = mujoco.MjData(m); dm.qpos[:] = d.qpos; mujoco.mj_forward(m, dm)
        ref_m = C.snapshot(dm, spec_m); Pk, _ = _cheb(C, dm, spec_m); c0 = dm.subtree_com[kin.pelvis][:2].copy(); yaw = _yaw_of_stance(C, dm)
        settle = [dm.qpos.copy()]; qc = dm.qpos.copy()
        for j in range(1, N_SHIFT + 1):
            qc = contact_ik(m, kin, C, qc, spec_m, ref_m, com_xy=c0 + j/N_SHIFT*(Pk - c0), pelvis_yaw=yaw, lim_margin=LIM_KNEEL, iters=150, q_pull=f_st[min(j, len(f_st) - 1)], w_pull=W_PULL_RISE)[0]
            settle.append(qc.copy())
        ok, _, why = run_group(R, "settle", settle, spec_m, timing_log=kr["timing"]); groups_done.append(("settle", settle, spec_m))
        if not ok: kr["result"] = "fell_in_settle" if why is None else "timing"; return False, None, groups_done
        if not hold_posture(R, settle[-1], spec_m, 0.5, "kneel_hold"): kr["result"] = "fell_in_settle"; return False, None, groups_done
        kr["result"] = "kneeling"; spec = spec_m; q = d.qpos.copy()
    return True, spec, groups_done


def execute_rise(R, A, B, n_knees, spec_kneel, desc_groups, q_stand, rep):
    """Get up: rise_groups from the measured kneel, checked, executed group by group with the timing rule; the knee's floor allowance
    ends when its 'up' group ends. Fills rep['rise']."""
    m, kin, C, d = R.m, R.kin, R.C, R.d; t_ = time.time()
    rg = rise_groups(m, kin, C, d.qpos.copy(), spec_kneel, desc_groups, q_stand, A, B, n_knees)
    mg, bind, chk = frames_check(m, kin, C, rg); rr = dict(plan_margin=round(mg, 3), plan_binding=bind, plan_s=round(time.time() - t_, 1), timing=[]); rep["rise"] = rr
    if mg < 0: rr["result"] = "refused_rise"; return False
    legs = [B, A] if n_knees == 2 else [A]; li = 0
    for kind, frames, spec in rg:
        ok, _, why = run_group(R, kind, frames, spec, timing_log=rr["timing"])
        if not ok: rr["result"] = f"fell_in_{kind}" if why is None else "timing"; return False
        if kind == "up": R.kneel_ok.discard(legs[li]); li += 1
    rr["result"] = "up"; return True


def _hold_still(R, T, spec=STAND, kind="refused"):
    return hold_posture(R, R.d.qpos.copy(), spec, T, kind)


def run_target(target, dt, seed=0, plan=None, record=False):
    """S1e on one target, fresh plant at dt: the planned stance (S1c's step, frozen) and, for a kneel, the kneel down; the reach
    re-planned from the measured state (S1d's replan, on the kneel support when kneeling) and executed with the timing rule; the
    2 s hold; the return; for a kneel the rise; then the stand check. Refuses (no motion) whenever a plan is not executable. Returns a
    flat row with S1's / S1c's gates, the kneel gates, g_stand, ok (every gate) and ok_s1 (S1d's gates only, for the paired table)."""
    tw = time.time(); plan = plan or plan_cached(target)
    S = WB._plant(dt); m = S["m"]; d = RM._start_state(S, seed)
    row = dict(id=target.get("id"), cls=target.get("cls"), dt=m.opt.timestep, seed=int(seed), arm="s1e", reasons=[])
    ch = plan["choice"]; rep = {}
    if plan["refused"]:
        R = Runner(S, d, record=record); _hold_still(R, WB.T_PRE + 1.0 + WB.T_SETTLE + WB.T_HOLD)
        st = stand_check(R, STAND, S["q_settled"]); sm = R.summary()
        row.update(stance="none_refused", family=None, refused=True, reasons=["refused_plan"] + ([] if sm["fall"] is None else ["fall"]), g_fall=sm["fall"] is None,
                   g_stand=st["g_stand"], ok=False, ok_s1=False, mon=sm, wall_s=round(time.time() - tw, 1))
        return row
    family = ch.get("family", "stand"); cand = [tuple(x) for x in ch["cand"]]
    row.update(family=family, stance=json.dumps(cand), stance_label=ch.get("label"), plan_res_pos_mm=ch.get("res_pos_mm"), plan_rule=plan["rule"])
    if cand:
        kin0 = WB.Kin(m, S["q_settled"]); feet = ST.Feet(m, kin0); ST._set_stance_com_off(m, feet, kin0, S["q_settled"])
        trep = ST.execute_transition(S, d, kin0, feet, cand)
        row["step"] = {k: v for k, v in trep.items() if k != "trace"}
        if trep["fall"] is not None or trep["aborted"] or not trep["g_step_done"]:
            row["reasons"] = ["step_" + k[7:] for k in ("g_step_done", "g_step_fall", "g_step_self", "g_step_place", "g_step_slip", "g_step_env") if not trep[k]]
            row.update(ok=False, ok_s1=False, g_fall=trep["fall"] is None, wall_s=round(time.time() - tw, 1)); return row
        S["q_settled"], S["v_settled"] = d.qpos.copy(), d.qvel.copy()
    R = Runner(S, d, record=record); q_stand = d.qpos.copy(); spec = STAND; desc = None
    if family == "kneel":
        ok, spec_k, desc = execute_kneel(R, ch["leg"], "left" if ch["leg"] == "right" else "right", ch["knees"], q_stand, rep)
        row["kneel"] = rep.get("kneel")
        if not ok:
            refused = rep["kneel"][-1].get("result") == "refused_kneel"
            if refused: _hold_still(R, 2.0)
            sm = R.summary(); row.update(mon=sm, reasons=["refused_kneel" if refused else "kneel_" + rep["kneel"][-1].get("result", "failed")] + ([] if sm["fall"] is None else ["fall"]),
                                         ok=False, ok_s1=False, g_fall=sm["fall"] is None, g_stand=False, wall_s=round(time.time() - tw, 1))
            return row
        spec = spec_k
    # ---- the reach, re-planned from the measured state (S1d's replan; on the kneel support when kneeling)
    t_ = time.time(); q_meas = d.qpos.copy()
    planned = ch.get("planned")
    if family == "kneel":
        with support_ctx(R.C, spec, d): sol = RM.replan(m, q_meas, target["hands"], planned)
    else: sol = RM.replan(m, q_meas, target["hands"], planned)
    row.update(replan=dict(RM.slim(sol), source=sol.get("source"), alternatives=sol.get("alternatives")), replan_s=round(time.time() - t_, 2), replan_executable=bool(sol["executable"]))
    timing = None
    if sol["executable"]:
        t_ = time.time(); timing = time_plan(m, R.kin, R.C, spec, d, sol["segments"]); row["timing_s"] = round(time.time() - t_, 2)
        row["timing"] = [dict(T=None if x["T"] is None else round(x["T"], 2), T_uniform=None if x["T_uniform"] is None else round(x["T_uniform"], 2),
                              T_speed=round(x["T_speed"], 2), T_s1=round(min(max(x["T_speed"], 1.0), 8.0), 2) if x["T_speed"] else 0.0, iters=x["iters"],
                              dyn_margin_mm=None if x["dyn_margin"] is None else round(1000*x["dyn_margin"], 1)) for x in timing]
    refuse = None
    if not sol["executable"]: refuse = "refused_replan"
    elif any(x["T"] is None or x["T"] > T_SEG_CAP for x in timing): refuse = "refused_timing"
    out = {}
    if refuse is None:
        out = reach_program(R, target, sol, spec, timing, q_meas, None); row.update(reach=out)
        if family == "kneel" and out.get("returned") and R.mon["fall"] is None:
            execute_rise(R, ch["leg"], "left" if ch["leg"] == "right" else "right", ch["knees"], spec, desc, q_stand, rep); row["rise"] = rep.get("rise")
    else:
        _hold_still(R, 2.0, spec)
        if family == "kneel" and R.mon["fall"] is None:
            execute_rise(R, ch["leg"], "left" if ch["leg"] == "right" else "right", ch["knees"], spec, desc, q_stand, rep); row["rise"] = rep.get("rise")
    rose = family != "kneel" or (rep.get("rise") or {}).get("result") == "up"
    st = stand_check(R, STAND, q_stand) if (R.mon["fall"] is None and rose) else dict(g_stand=False)
    sm = R.summary(); row.update(st); row["mon"] = sm
    # ---- gates
    g = {}
    g["g_pose"] = bool(refuse is None and out.get("g_pose", False))
    g["g_self"] = sm["self_contact"] is None and sm["leg_contact"] is None
    g["g_fall"] = sm["fall"] is None
    g["g_foot"] = bool(refuse is None and out.get("g_foot", False))
    g["g_pelvis"] = bool(refuse is None and out.get("g_pelvis", False))
    g["g_env"] = bool(sm["overspeed"] <= WB.OVERSPEED_TOL and (refuse is not None or out.get("g_hold_env", False)))
    g["g_slip"] = sm["slip_max"] < ST.SLIP_MAX
    if family == "kneel":
        g["g_kneel_place"] = all(k.get("knee_place_err_mm", 1e9) < 1000*ST.PLACE_POS for k in rep.get("kneel", []))
        g["g_rise"] = (rep.get("rise") or {}).get("result") == "up"
    g["g_stand"] = bool(st.get("g_stand", False))
    if cand:
        for k in ("g_step_fall", "g_step_self", "g_step_place", "g_step_slip", "g_step_env"): g[k] = bool(row["step"][k])
    reasons = ([refuse] if refuse else []) + [k[2:] for k, v in g.items() if not v]
    # S1d's gates over S1d's window (to the end of the hold; S1d has no return / stand-up), for the paired comparison
    g1 = dict(g_pose=g["g_pose"], g_self=out.get("self_at_hold_end") is None and (refuse is None or sm["self_contact"] is None),
              g_fall=out.get("fall_at_hold_end") is None and (refuse is None or sm["fall"] is None), g_foot=g["g_foot"], g_pelvis=g["g_pelvis"],
              g_env=g["g_env"])
    if cand:
        for k in ("g_step_fall", "g_step_self", "g_step_place", "g_step_slip", "g_step_env"): g1[k] = g[k]
    row.update({k: bool(v) for k, v in g.items()}, reasons=reasons, refused=refuse is not None, ok=bool(all(g.values()) and refuse is None),
               ok_s1=bool(all(g1.values()) and refuse is None), reasons_s1=[k[2:] for k, v in g1.items() if not v], hold_pos_mm=out.get("hold_pos_mm"), hold_rot_deg=out.get("hold_rot_deg"),
               self_contact=sm["self_contact"], fall=sm["fall"], slip_max_mm=sm["slip_max_mm"], knee=sm["knee"], sim_s=round(R.t, 2), wall_s=round(time.time() - tw, 1))
    if record: row["trace"] = R.trace
    return row


# ------------------------------------------------------------------------------------------------ the kneel capability probe
def kneel_probe(leg, who, knees, dt, hold=3.0, record=False):
    """Kneel down (stagger step + kneel), stay kneeling `hold` s, get up and stand: no reach. Measures the realised knee contact forces,
    their location on the shank, the knee joint torques and every transition gate on the plant. Returns a row."""
    tw = time.time(); S = WB._plant(dt); m = S["m"]; d = RM._start_state(S, 0)
    B = "left" if leg == "right" else "right"; dist = dict(KNEEL_STEPS)[who]; step = (B, dist, 0.0, 0.0) if who == "front" else (leg, dist, 0.0, 0.0)
    kin0 = WB.Kin(m, S["q_settled"]); feet = ST.Feet(m, kin0); ST._set_stance_com_off(m, feet, kin0, S["q_settled"])
    trep = ST.execute_transition(S, d, kin0, feet, [step]); row = dict(leg=leg, who=who, knees=knees, dt=m.opt.timestep, step_ok=trep["ok"], step={k: v for k, v in trep.items() if k != "trace"})
    if not trep["g_step_done"] or trep["fall"] is not None: row.update(result="step_failed", wall_s=round(time.time() - tw, 1)); return row
    S["q_settled"], S["v_settled"] = d.qpos.copy(), d.qvel.copy(); R = Runner(S, d, record=record); q_stand = d.qpos.copy(); rep = {}
    ok, spec, desc = execute_kneel(R, leg, B, knees, q_stand, rep); row["kneel"] = rep.get("kneel")
    if record: row["q_kneel_meas"] = d.qpos.copy().tolist(); row["spec_kneel"] = spec; row["desc"] = desc
    if ok:
        hold_posture(R, d.qpos.copy(), spec, hold, "kneel_hold")
        if record: row["q_kneel_hold"] = d.qpos.copy().tolist()
        # realised contact forces in the hold (the last 1 s): per support point group
        load, knee, _ = R.contacts_now(); row["hold_loads_N"] = dict(knee={f: round(knee[f][0], 1) for f in FEET},
                                                                      feet={f: round(sum(load.get(g, 0.0) for g in R.C.feet.geoms[f]), 1) for f in FEET})
        _, tau, util, fok = contact_forces(m, R.kin, R.C, d, spec); row["planned_split_N"] = None
        ok = execute_rise(R, leg, B, knees, spec, desc, q_stand, rep); row["rise"] = rep.get("rise")
    st = stand_check(R, STAND, q_stand) if (R.mon["fall"] is None and ok) else dict(g_stand=False)
    sm = R.summary(); row.update(st); row.update(mon=sm, result="stood_up" if st.get("g_stand") else "failed", knee=sm["knee"], fall=sm["fall"], self_contact=sm["self_contact"],
                                                leg_contact=sm["leg_contact"], slip_max_mm=sm["slip_max_mm"], overspeed=round(sm["overspeed"], 3), sat_frac=round(sm["sat_frac"], 3),
                                                sat_actuator=sm["sat_actuator"], sim_s=round(R.t, 2), wall_s=round(time.time() - tw, 1))
    if record: row["trace"] = R.trace
    return row


# ------------------------------------------------------------------------------------------------ targets and batteries
SEALED_SEED = 606        # NEW seed: S1 dev 101 / sealed 202, S1b sealed 303, S1c sealed 404, S1d sealed 505
N_DRAW = 20              # per class of wholebody.draw_targets -> 20 floor, 10 floor pair (odd bimanual draws), 20 table, 20 low
SEEN_SEALED = ("s505_floor_18", "s505_bimanual_3", "s505_bimanual_13", "s505_floor_11")   # S1d's sealed self-contact targets (floor_18,
                         # bimanual_3, bimanual_13: 4 runs on 3 targets) + its other flagged bump path (floor_11); SEEN, development only


def subclass(t):
    return WBB.subclass(t)


def dev_targets():
    """S1d's dev set (S1c's seed-101 dev targets + S1c's 4 seed-404 fall targets) + SEEN_SEALED from S1d's sealed draw (seen)."""
    s505 = {t["id"]: t for t in RM.sealed_targets()}
    return RM.dev_targets() + [s505[i] for i in SEEN_SEALED]


def sealed_targets():
    tg = WB.draw_targets(SEALED_SEED, N_DRAW)
    pick = lambda c, k: [t for t in tg if subclass(t) == c][:k]
    return pick("floor", 20) + pick("floor_pair", 10) + pick("table", 6) + pick("low", 6)


def _plan_job(t):
    try:
        p = plan_cached(t); ch = p["choice"]
        return dict(id=t["id"], refused=p["refused"], family=None if ch is None else ch.get("family"), label=None if ch is None else ch.get("label"),
                    cand=None if ch is None else ch.get("cand"), res_pos_mm=None if ch is None else ch.get("res_pos_mm"), feasible=None if ch is None else ch.get("feasible"),
                    rule=p["rule"], plan_s=p["plan_s"], kneel_plan_s=p.get("kneel_plan_s"), n_kneel=len(p.get("kneel_tried", [])),
                    kneel_best_res_mm=min([r["res_pos_mm"] for r in p.get("kneel_tried", []) if r.get("res_pos_mm") is not None], default=None),
                    kneel_rows=[{k: r.get(k) for k in ("label", "transition_margin", "kneel_ok", "kneel_binding", "rise_margin", "res_pos_mm", "feasible", "executable", "eval_s")} for r in p.get("kneel_tried", [])])
    except Exception as ex:
        import traceback; return dict(id=t["id"], error=repr(ex)[:300], tb=traceback.format_exc()[-2000:])


def plan_all(tag, targets, workers=4):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); rows = []
    with Pool(workers, maxtasksperchild=2) as P, open(f"{OUT}/{tag}_plans.jsonl", "a") as fh:
        for r in P.imap_unordered(_plan_job, targets, chunksize=1):
            rows.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print("[plan]", json.dumps({k: v for k, v in r.items() if k != "kneel_rows"}, default=float), f"t={time.time() - t0:.0f}s", flush=True)
    return rows


def _job(args):
    target, dt, arm = args
    try:
        if arm == "s1e": r = run_target(target, dt, 0)
        else: r = RM.run_target(target, dt, 0, plan=s1d_plan(target)); r["ok_s1"] = r["ok"]
        r.pop("trace", None); r.pop("diag", None); r.pop("step_trace", None)
    except Exception as ex:
        import traceback
        r = dict(id=target.get("id"), cls=target.get("cls"), dt=dt, ok=False, ok_s1=False, reasons=["error"], error=repr(ex)[:300], tb=traceback.format_exc()[-2000:])
    r.update(arm=arm, subcls=subclass(target))
    return r


def run_battery(tag, targets, arms, workers=4, dts=(0.001, 0.0005)):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    if WB._free_gb() < 8.0: raise SystemExit(f"only {WB._free_gb():.1f} GB available; need > 8")
    jobs = [(t, dt, a) for t in targets for a in arms for dt in dts]; rows = []; t0 = time.time()
    with Pool(workers, maxtasksperchild=4) as P, open(f"{OUT}/{tag}_runs.jsonl", "w") as fh:
        for r in P.imap_unordered(_job, jobs, chunksize=1):
            rows.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print(f"[{len(rows)}/{len(jobs)}] {r.get('arm')} {r.get('id')} dt={r.get('dt')} ok={r.get('ok')} ok_s1={r.get('ok_s1')} {r.get('reasons')} "
                  f"fam={r.get('family')} pos={r.get('hold_pos_mm')} self={r.get('self_contact')} wall={r.get('wall_s')} t={time.time() - t0:.0f}s free={WB._free_gb():.1f}GB", flush=True)
    return rows


def is_fall(r):
    return (r.get("g_fall") is False) or ("step_fall" in r.get("reasons", [])) or ("fall" in r.get("reasons", [])) or (r.get("fall") not in (None, False) and r.get("arm") == "s1e")


def is_self(r):
    return ("self" in r.get("reasons", [])) or ("step_self" in r.get("reasons", [])) or (r.get("self_contact") is not None)


def summarize(rows, targets, key_s1e="ok"):
    """Per arm: pass at both dt per target by subclass (Wilson 95%), falls, self-contacts, refusals, failures by mechanism; paired
    s1e vs s1d per subclass. S1e is scored twice: 'ok' (every gate incl. the stand-up) and 'ok_s1' (S1d's gates only)."""
    by = {}
    for r in rows: by.setdefault((r["arm"], r["id"]), []).append(r)
    out = dict(arms={}, paired={}, n_targets=len(targets)); okm = {}
    for a, key in (("s1e", "ok"), ("s1e", "ok_s1"), ("s1d", "ok")):
        if not any(r["arm"] == a for r in rows): continue
        name = a if key == "ok" else f"{a}[{key}]"
        cls = {}; mech = {}; okm[name] = {}; fall_runs = 0; fall_t = set(); self_runs = 0; self_t = set(); refused = 0; kneel = 0
        for t in targets:
            rr = by.get((a, t["id"]), []); ok = len(rr) == 2 and all(x.get(key) for x in rr); okm[name][t["id"]] = ok
            c = cls.setdefault(subclass(t), [0, 0, 0, 0, 0, 0]); c[0] += ok; c[1] += 1
            c[2] += any(x.get(key) for x in rr if abs(x["dt"] - 0.001) < 1e-9); c[3] += any(x.get(key) for x in rr if abs(x["dt"] - 0.0005) < 1e-9)
            for x in rr:
                for y in x.get("reasons", []): mech[y] = mech.get(y, 0) + 1
                if is_fall(x): fall_runs += 1; fall_t.add(t["id"]); c[4] += 1
                if is_self(x): self_runs += 1; self_t.add(t["id"]); c[5] += 1
                refused += bool(x.get("refused") or any(str(y).startswith("refused") for y in x.get("reasons", [])))
                kneel += x.get("family") == "kneel"
        k = sum(okm[name].values()); n = len(targets)
        out["arms"][name] = dict(pass_both=k, n=n, wilson95=WB.wilson(k, n), fall_runs=fall_runs, fall_targets=sorted(fall_t), self_contact_runs=self_runs,
                                 self_contact_targets=sorted(self_t), refused_runs=refused, kneel_runs=kneel, failures_by_mechanism=mech,
                                 by_class={c: dict(pass_both=v[0], n=v[1], pass_1ms=v[2], pass_05ms=v[3], fall_runs=v[4], self_runs=v[5], wilson95=WB.wilson(v[0], v[1])) for c, v in cls.items()})
    for a in [x for x in okm if x.startswith("s1e")]:
        if "s1d" not in okm: continue
        pc = {}
        for t in targets:
            c = pc.setdefault(subclass(t), dict(both=0, s1e_only=0, s1d_only=0, neither=0)); x, y = okm[a][t["id"]], okm["s1d"][t["id"]]
            c["both" if x and y else "s1e_only" if x else "s1d_only" if y else "neither"] += 1
        pc["ALL"] = {k: sum(v[k] for v in pc.values()) for k in ("both", "s1e_only", "s1d_only", "neither")}
        out["paired"][f"{a} vs s1d"] = pc
    out["per_target"] = okm
    return out


def recorded_s1d_rows(targets):
    """S1d's recorded rows (frozen code, sha verified) for the dev targets it already ran: dev_runs.jsonl (final dev) and sealed_runs.jsonl."""
    assert RM.code_sha() == json.load(open(f"{RM.OUT}/sealed_manifest.json"))["code_sha"], "S1d code changed since its sealed run"
    ids = {t["id"] for t in targets}; rows = {}
    for f in ("dev_runs.jsonl", "sealed_runs.jsonl"):
        for l in open(f"{RM.OUT}/{f}"):
            r = json.loads(l)
            if r.get("arm") == "s1d" and r["id"] in ids: rows[(r["id"], r["dt"])] = dict(r, arm="s1d", ok_s1=r["ok"], subcls=subclass({"id": r["id"], "cls": r["cls"]}), source=f"results/reach_motion/{f}")
    return list(rows.values())


def manifest():
    files = [os.path.abspath(__file__), os.path.abspath(WB.__file__), os.path.abspath(WBB.__file__), os.path.abspath(ST.__file__), os.path.abspath(RM.__file__)]
    return dict(created=_stamp(), code_sha=code_sha(), s1d_code_sha=RM.code_sha(), s1c_code_sha=ST.code_sha(),
                files={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
                constants={k: (list(v) if isinstance(v, tuple) else v) for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple, str, dict))})


def _probe_job(args):
    leg, who, knees, dt = args
    try:
        r = kneel_probe(leg, who, knees, dt); r.pop("trace", None); r.pop("desc", None)
    except Exception as ex:
        import traceback; r = dict(leg=leg, who=who, knees=knees, dt=dt, result="error", error=repr(ex)[:300], tb=traceback.format_exc()[-2000:])
    return r


def probe_battery(tag="probe", workers=4):
    from multiprocessing import Pool
    jobs = [(leg, who, nk, dt) for nk in (1, 2) for leg in ("right", "left") for who, _ in KNEEL_STEPS for dt in (0.001, 0.0005)]
    rows = []; t0 = time.time()
    with Pool(workers, maxtasksperchild=2) as P, open(f"{OUT}/{tag}_runs.jsonl", "w") as fh:
        for r in P.imap_unordered(_probe_job, jobs, chunksize=1):
            rows.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print(f"[{len(rows)}/{len(jobs)}] {r.get('leg')} {r.get('who')} k{r.get('knees')} dt={r.get('dt')} {r.get('result')} fall={r.get('fall')} "
                  f"knee={ {f: (v.get('f_max_N'), v.get('knee_tau_max_Nm')) for f, v in (r.get('knee') or {}).items()} } wall={r.get('wall_s')} t={time.time() - t0:.0f}s", flush=True)
    return rows


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "help"
    os.makedirs(OUT, exist_ok=True)
    if cmd == "plan":
        tg = {t["id"]: t for t in dev_targets() + sealed_targets()}[argv[2]]
        pl = plan_cached(tg, verbose=True); print(json.dumps({k: v for k, v in pl.items() if k not in ("tried", "kneel_tried")}, default=float)[:3000])
    elif cmd == "dev_plans": plan_all(argv[2] if len(argv) > 2 else "dev", dev_targets())
    elif cmd == "dev":
        tag = argv[2] if len(argv) > 2 else "dev"; tg = dev_targets()
        plan_all(tag, tg); rows = run_battery(tag, tg, ["s1e"]) + recorded_s1d_rows(tg)
        s = summarize(rows, tg); s.update(created=_stamp(), code_sha=code_sha(), targets=tg, tag=tag,
                                          note="s1d rows are S1d's recorded rows (frozen code, sha verified); s404 targets are S1c's sealed fall targets and s505 targets S1d's sealed targets (all seen; dev)")
        json.dump(s, open(f"{OUT}/{tag}_summary.json", "w"), indent=1, default=float)
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets")}, indent=1, default=float))
    elif cmd == "probe": probe_battery(argv[2] if len(argv) > 2 else "probe")
    elif cmd == "sealed":
        lock = f"{OUT}/sealed.lock"
        if os.path.exists(lock): raise SystemExit(f"sealed set already run ({open(lock).read().strip()}); refusing to run twice")
        if not os.path.exists(f"{OUT}/prediction.json"): raise SystemExit("prediction.json missing: predict before the sealed run")
        mf = manifest(); json.dump(mf, open(f"{OUT}/sealed_manifest.json", "w"), indent=1, default=float)
        open(lock, "w").write(f"{_stamp()} code {code_sha()} seed {SEALED_SEED} arms s1e,s1d\n")
        tg = sealed_targets(); plan_all("sealed", tg)
        rows = run_battery("sealed", tg, ["s1e", "s1d"])
        s = summarize(rows, tg); s.update(created=_stamp(), code_sha=code_sha(), targets=tg, manifest=mf)
        json.dump(s, open(f"{OUT}/sealed_summary.json", "w"), indent=1, default=float)
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets", "manifest")}, indent=1, default=float))
    else: raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
