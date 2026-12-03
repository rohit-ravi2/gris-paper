"""S1c STANCE PLANNING (laundry program, 2026-10-27). Stock G1H (G1 + Dex3), simulator only. Adds to S1 (engine.wholebody, frozen)
and S1b (engine.wholebody_balance, frozen); both are imported, never edited. No task names, no object names, no per-target
constants: targets are hand frames in the world.

WHY. S1/S1b reach from the FIXED settled stance. S1b's sealed result: floor 10/20, floor-pair 0/10 (every plan refused), and the
binding constraints were kinematic/structural (pelvis-hip-roll clearance, ankle-pitch, knee and waist limits, trunk roll) — the
stance, not balance. This module chooses a new stance (foot placements), executes the transition (weight shift, foot lift, swing,
placement, weight shift back) and hands the new stance to S1b's reach controller.

PLAN (plan_stance, kinematics + statics only).
  Candidates (one generic grid, in the frame of the current stance; "near" = the foot on the side of the hand-target centroid,
  both feet are "near" when the centroid is within NEAR_Y of the midline):
    none; one step of a near foot by (dx, dy_out, toe-out) on GRID_DX x GRID_DY x GRID_TOE (outward = away from the midline,
    toe-out = yaw away from the midline about the sole site); one step of the far foot by dx (stagger); when both feet are near,
    two steps (left then right) with the same mirrored displacement (widen / toe out / step back or forward together).
    Why toe-out: with the CoM over the stance sole, a quasi-static step cannot move the swing foot outward by more than ~2 cm
    with the sole parallel (the swing leg's lateral tilt exceeds the +-0.26 rad ankle-roll range); toed-out diagonal steps
    (hip yaw + the pitch chain) reach 8-12 cm outward (kinematic probe, SMOKE_NOTES.md).
  Each candidate: (1) the new standing posture (stance_posture: IK of base + legs, feet at their placements, CoM over the middle of
  the new support polygon, pelvis upright at the mean foot heading, legs pulled weakly toward the start posture); (2) the transition
  keyframes for each step (arms abducted ARM_ABD; CoM over the stance sole biased SS_BIAS toward the swing side; swing foot lifted
  SWING_H, carried to the placement, lowered; pelvis yaw free), each an IK with the stance foot fixed; checks: IK residual
  (airborne swing foot: SWING_TOL), joint limits, leg-leg clearance >= LEG_CLEAR, arm-body clearance >= ARM_CLEAR, static
  single-support CoP margin >= SS_COP_MIN, static torque utilisation <= 1 with the stance foot carrying everything, step length <=
  STEP_MAX; transition margin = the smallest normalised slack; (3) the S1b reach solve (wholebody_balance.solve, v1 envelope =
  S1b's PRIMARY arm) from the new posture; reach margin = the smallest normalised slack of the balance-type constraints.
  Score = min(reach margin, transition margin).
  RULE: candidates in increasing transition cost (number of steps, then displacement + 0.1 x toe-out); the first whose reach solve is
  feasible (S1's frozen v1 envelope, which carries the margins: CoP 4 cm inside the polygon, lateral +-4 cm, trunk roll 0.30, 1.5 cm
  arm clearance) with a safe transition (score >= M_REQ = 0) is chosen. If none is feasible: the candidate with the smallest reach
  residual among those S1's refusal rule would execute (safe transition, every constraint met, residual < REFUSE_POS 2 cm and
  REFUSE_ROT 10 deg; added after the dev PLANS, before any dev rollout: S1 itself passes floor targets planned 3.9-4.6 mm off).
  If none: refused, and the target runs as S1b from the fixed stance (S1's own refusal rule then applies). The closest infeasible
  candidate is reported with its binding constraints.

EXECUTE (run_target). Fresh laundry plant (S1's plant) at dt; S1's servo setup. Transition controller (this module), every 2 ms:
  reference = joint-space interpolation of the keyframes (one min-jerk profile per phase: shift, lift, swing, lower, back);
  body: S1b's WholeBodyBalance correction QP (both feet fixed 6D in the correction, CoM shift dc = -(K_CP e + K_I int e) with e =
  measured capture point - (measured STANCE foot + planned CoM offset from it + planned CoM velocity / omega)); feed-forward:
  static torques of the reference posture with the foot load shared by the reference CoM (single support: stance foot only); swing
  foot: a world-frame body-IK loop every 20 ms (the swing leg's 6 joints put the swing sole on its world reference given the
  measured base; S1's hand-loop pattern). Events: the swing foot lifts only after its measured load < UNLOAD_FRAC of body weight
  and the measured capture point is inside the stance sole by UNLOAD_CP, held 0.1 s (else the step is aborted after T_UNLOAD_MAX:
  weight back on both feet, target failed); the lowering reference stops at the first contact (TOUCH_LOAD), the posture is held
  as measured, the new standing posture is re-solved for the MEASURED foot poses and the weight shifts onto it. After the last
  step: settle with the feed-forward ramped out; then the state (qpos, qvel) is handed to S1b's run_target ON THE SAME PLANT
  (wholebody._plant is swapped for the call; the core.handoff convention), which re-solves the reach from the measured state and
  executes it with its own gates.

GATES. S1's (pose < 5 mm / < 3 deg over the 2 s hold, no arm self-contact, no fall, foot travel < 3 cm during the reach, pelvis,
actuator envelope) from the handoff, plus over the whole transition: no fall (no non-foot floor contact, torso tilt, CoM height),
no arm self-contact, step placement within PLACE_POS / PLACE_YAW of the plan, no foot slip > SLIP_MAX while loaded (per loaded
interval), actuator envelope (overspeed, saturation fraction). Both dt, fresh plants.

usage: python -m engine.stance plan <id> | smoke_step | predict | dev [tag] | sealed | report
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, hashlib, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import wholebody as WB
from engine import wholebody_balance as WBB

OUT = f"{_REPO}/results/stance"
G = WB.G; SIDES = WB.SIDES
FEET = ("left", "right")                 # order of kin.foot_sites

# ---- planner constants (declared once; nothing per target)
NEAR_Y = 0.05          # m: hand-target centroid within this of the midline -> both feet count as "near"
GRID_DX = (-0.10, 0.0, 0.10, 0.20, 0.30)    # m, fore-aft displacement of a stepping foot
GRID_DY = (0.0, 0.04, 0.08, 0.12)           # m, outward displacement of a stepping foot
GRID_TOE = (0.0, 0.3, 0.6, 0.9)             # rad, toe-out (yaw away from the midline) of a stepping foot. A quasi-static step cannot
                                            # widen with the sole kept parallel: with the CoM over the stance sole the swing leg's
                                            # lateral tilt exceeds the +-0.26 rad ankle-roll range beyond ~2 cm (kinematic probe,
                                            # SMOKE_NOTES); a toed-out diagonal step uses hip yaw + the pitch chain instead
GRID_FAR_DX = (-0.10, 0.10, 0.20)           # m, the far foot's stagger step
ARM_ABD = 0.20         # rad: during a step both arms abduct (shoulder roll outward) by this and return in the weight shift back. With
                       # the settled arms the swing-side thumb meets the swing-side hip-roll link mid-swing (smoke step 1, keyframe
                       # clearance -7 to -12 mm on toe-out steps); 0.2 rad moves the hand ~6.5 cm outward
ARM_CLEAR = 0.015      # m, arm/hand geoms vs trunk, legs, other arm in every transition keyframe (S1's CLEAR_SELF)
TOUCH_LOAD = 0.03      # fraction of body weight on the lowering foot that latches touchdown (the reference stops descending)
SS_BIAS = 0.010        # m: in single support the CoM sits over the stance sole centre shifted this much toward the swing side
                       # (1.75 cm static margin to the inner edge of the 5.5 cm sole; centred costs ~1.5 cm of outward reach)
STEP_MAX = 0.35        # m, largest horizontal foot displacement of one step
SWING_H = 0.04         # m, sole lift during the swing (the walk's CLEAR is 3 cm)
LEG_CLEAR = 0.02       # m, left-leg vs right-leg collision geoms in every transition keyframe and stance
SS_COP_MIN = 0.012     # m, static CoP inside the single-support foot polygon by at least this (the foot is 5.5 cm wide)
M_REQ = 0.0            # required score to stop the search early. 0.5 at first; on dev every feasible reach plan sits ON an envelope
                       # boundary (the solver drives to it: trunk roll, CoP, lateral window), so its normalised slack is ~0 and the
                       # search never stopped. The margin is therefore the frozen S1 (v1) envelope's own (CoP 4 cm inside the
                       # polygon, lateral +-4 cm, trunk roll 0.30, 1.5 cm arm clearance) plus the transition's (single-support CoP
                       # 1.75 cm static, keyframe clearances); S1b measured 0 falls in 160 executed runs planned under that envelope
SCALE = dict(com=0.010, lat=0.010, roll=0.05, back=0.05, torque=0.10, sigma=0.004, ss_cop=0.008, leg=0.01, ss_torque=0.10, ik=1.0)
IK_TOL = 2e-4          # m / rad residual of the stance / keyframe IK
SWING_TOL = 0.01       # m / rad residual allowed on the AIRBORNE swing foot in lift/swing keyframes (the swing loop tracks the
                       # analytic path; mid-rotation frames of a toe-out swing sit 3-6 mm off, kinematic probe)

# ---- transition execution constants
T_SHIFT = 1.6          # s, weight shift onto the stance foot (min-jerk)
T_LIFT = 0.6; T_LOWER = 0.8; V_SWING = 0.20; T_SWING_MIN = 0.8
T_BACK = 1.6           # s, weight shift to the new stance centre
T_SETTLE_STEP = 0.6    # s, pause after each step
T_SETTLE_END = 1.0     # s, settle before the handoff (feed-forward ramped out over FF_OUT inside it)
FF_OUT = 0.4
T_UNLOAD_MAX = 1.0     # s, wait for the swing foot to unload before aborting
UNLOAD_FRAC = 0.10     # swing foot load (fraction of body weight) below which it may lift (0.05 at first: at 0.5 ms the stiffer held
                       # roll servos leave 4-6 % BW of closed-chain load on the swing foot and the gate never held; smoke step 2)
UNLOAD_CP = 0.006      # m, and the measured capture point inside the stance sole polygon by at least this
TOUCH_DEPTH = 0.010    # m, the lowering reference continues to this depth below the planned height; it stops at the first
                       # contact (TOUCH_LOAD), so the sole is never pressed in by the stiff servos (smoke step 1: a 2 mm press at
                       # touchdown rolled the robot over the stance foot's outer edge)
LOOP_EVERY = 10        # control ticks per swing-foot loop (20 ms)
PLACE_POS = 0.02; PLACE_YAW = np.radians(5.0); SLIP_MAX = 0.03
LOAD_FRAC = 0.10       # a foot counts as loaded above this fraction of body weight (slip gate)


# ------------------------------------------------------------------------------------------------ geometry helpers
def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class Feet:
    """Per-foot contact geoms (the 4 sole spheres) and sites, for one model."""
    def __init__(self, m, kin):
        self.m = m; self.kin = kin
        lb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"); rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.body = dict(left=lb, right=rb)
        self.geoms = {f: [g for g in kin.foot_geoms if int(m.geom_bodyid[g]) == self.body[f]] for f in FEET}
        self.site = dict(left=kin.foot_sites[0], right=kin.foot_sites[1])
        legs = {f: {b for b in kin.robot_bodies if (kin.bname(b) or "").startswith(f + "_") and any(k in kin.bname(b) for k in ("hip", "knee", "ankle"))} for f in FEET}
        coll = kin.robot_geom_set
        self.leg_geoms = {f: [g for g in coll if int(m.geom_bodyid[g]) in legs[f]] for f in FEET}
        self.leg_pairs = [(a, b) for a in self.leg_geoms["left"] for b in self.leg_geoms["right"]]
        self.leg_dof = {f: [kin.jdof(f"{f}_{j}_joint") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] for f in FEET}
        self.leg_q = {f: [kin.jq(f"{f}_{j}_joint") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] for f in FEET}

    def pts(self, d, f):
        return np.array([d.geom_xpos[g][:2] for g in self.geoms[f]])

    def centre(self, d, f):
        return self.pts(d, f).mean(0)

    def polygon(self, d, feet):
        """Half-planes (A x <= b) of the convex hull of the sole points of `feet`."""
        from scipy.spatial import ConvexHull
        P = np.vstack([self.pts(d, f) for f in feet]); h = ConvexHull(P); A = h.equations[:, :2]; b = -h.equations[:, 2]
        n = np.linalg.norm(A, axis=1); return A/n[:, None], b/n

    def site_pose(self, d, f):
        return d.site_xpos[self.site[f]].copy(), d.site_xmat[self.site[f]].reshape(3, 3).copy()

    def leg_clearance(self, d):
        ft = np.zeros(6); best = 1.0
        for a, b in self.leg_pairs:
            best = min(best, float(mujoco.mj_geomDistance(self.m, d, a, b, 0.1, ft)))
        return best

    def load(self, m, d, f):
        """Normal force on foot f from the floor (N)."""
        fv = np.zeros(6); s = 0.0; gs = set(self.geoms[f]); fl = self.kin.floor
        for ci in range(d.ncon):
            c = d.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
            if fl in (g1, g2) and ((g2 if g1 == fl else g1) in gs):
                mujoco.mj_contactForce(m, d, ci, fv); s += float(fv[0])
        return s


def stance_frame(feet, d):
    """Origin (midpoint of the foot sites, xy), heading (mean foot yaw) of the current stance."""
    pl, Rl = feet.site_pose(d, "left"); pr, Rr = feet.site_pose(d, "right")
    yaw = float(np.angle(np.exp(1j*yaw_of(Rl)) + np.exp(1j*yaw_of(Rr))))
    return 0.5*(pl[:2] + pr[:2]), yaw


# ------------------------------------------------------------------------------------------------ posture IK (base + legs)
def posture_ik(m, kin, feet, q0, foot_tgt, com_xy, pelvis_R, q_pull=None, iters=60, yaw_free=False):
    """Base + leg IK from q0 (waist and arms fixed): each foot site in foot_tgt {f: (pos, R)} at its pose, the whole-robot CoM
    over com_xy, the pelvis at orientation pelvis_R, legs pulled weakly toward q_pull (default q0). Weighted least squares with
    joint-limit bounds (WB.qp_solve). Returns (q, residual dict)."""
    d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d)
    q_pull = q0 if q_pull is None else q_pull
    dofs = np.array(list(range(6)) + feet.leg_dof["left"] + feet.leg_dof["right"]); n = len(dofs)
    W_FOOT, W_COM, W_PEL, W_POST, LAMB = 1e4, 1e3, 1e2, 1e-3, 1e-6
    res = {}
    for it in range(iters):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        H = np.eye(n)*LAMB; g = np.zeros(n); errs = []
        for f, (p_t, R_t) in foot_tgt.items():
            sid = feet.site[f]; a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, a, r, sid)
            ep = p_t - d.site_xpos[sid]; er = WB.rotvec(R_t @ d.site_xmat[sid].reshape(3, 3).T)
            J = np.vstack([a[:, dofs], r[:, dofs]]); e = np.concatenate([ep, er])
            H += W_FOOT*J.T @ J; g -= W_FOOT*J.T @ e; errs.append(("foot_" + f, float(np.linalg.norm(ep)), float(np.linalg.norm(er))))
        Jc = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d, Jc, kin.pelvis); ec = com_xy - d.subtree_com[kin.pelvis][:2]
        H += W_COM*Jc[:2, dofs].T @ Jc[:2, dofs]; g -= W_COM*Jc[:2, dofs].T @ ec; errs.append(("com", float(np.linalg.norm(ec)), 0.0))
        r = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, None, r, kin.pelvis)
        if yaw_free:   # only the pelvis z axis (upright): error = z_ref x z, Jacobian rows of the world x/y rotation
            z = d.xmat[kin.pelvis].reshape(3, 3)[:, 2]; ep_ = np.cross(z, pelvis_R[:, 2])[:2]; rr = r[:2]
        else:
            ep_ = WB.rotvec(pelvis_R @ d.xmat[kin.pelvis].reshape(3, 3).T); rr = r
        H += W_PEL*rr[:, dofs].T @ rr[:, dofs]; g -= W_PEL*rr[:, dofs].T @ ep_; errs.append(("pelvis", 0.0, float(np.linalg.norm(ep_))))
        dqp = np.zeros(m.nv); mujoco.mj_differentiatePos(m, dqp, 1.0, d.qpos, q_pull); dqp[:6] = 0
        H[6:, 6:] += W_POST*np.eye(n - 6); g -= W_POST*dqp[dofs]
        lo = np.full(n, -0.1); hi = np.full(n, 0.1)
        for i, dof in enumerate(dofs):
            if dof >= 6 and np.isfinite(kin.lo[dof]):
                qa = int(m.jnt_qposadr[int(m.dof_jntid[dof])]); lo[i] = max(-0.1, min(0.0, kin.lo[dof] - d.qpos[qa])); hi[i] = min(0.1, max(0.0, kin.hi[dof] - d.qpos[qa]))
        x, _ = WB.qp_solve(H, g, None, None, None, None, lo, hi, iters=40)
        full = np.zeros(m.nv); full[dofs] = x; mujoco.mj_integratePos(m, d.qpos, full, 1.0)
        res = {k: (a_, b_) for k, a_, b_ in errs}
        if np.max(np.abs(x)) < 1e-8: break
    mujoco.mj_forward(m, d)
    worst = max(max(a_, b_) for a_, b_ in res.values())
    return d.qpos.copy(), dict(worst=float(worst), parts={k: [round(a_, 6), round(b_, 6)] for k, (a_, b_) in res.items()}, iters=it + 1)


def static_torques_shared(m, kin, feet, q, share_left, wrenches=()):
    """Static joint torques holding posture q with the foot load split share_left : (1 - share_left) (weighted minimum-norm foot
    wrenches; share 0 or 1 = single support, exact). Returns tau (nv), utilisation |tau|/rating."""
    dd = mujoco.MjData(m); dd.qpos[:] = q; dd.qvel[:] = 0; mujoco.mj_forward(m, dd)
    gq = dd.qfrc_bias.copy(); ext = np.zeros(m.nv)
    for side, p, fa in wrenches:
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, dd, jp, None, p, kin.hand_body[side]); ext += jp.T @ (-np.asarray(fa, float))
    Jc = []; wts = []
    for f, sh in (("left", share_left), ("right", 1.0 - share_left)):
        a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, a, r, feet.site[f]); Jc += [a, r]; wts += [max(sh, 0.0)]*6
    Jc = np.vstack(Jc); D = np.diag(np.asarray(wts) + 1e-9)
    A = Jc[:, :6].T; b = (gq - ext)[:6]
    lam = D @ A.T @ np.linalg.solve(A @ D @ A.T + 1e-12*np.eye(6), b)
    tau = gq - ext - Jc.T @ lam; tau[:6] = 0.0
    util = np.where(np.isfinite(kin.rating) & (kin.rating > 0), np.abs(tau)/np.where(kin.rating > 0, kin.rating, 1.0), 0.0)
    return tau, util


def share_from_com(feet, d, com_xy):
    """Left-foot load share implied by a CoM projection between the two sole centres (clipped to [0, 1])."""
    cl = feet.centre(d, "left"); cr = feet.centre(d, "right"); v = cl - cr; L2 = float(v @ v)
    return float(np.clip((com_xy - cr) @ v/max(L2, 1e-9), 0.0, 1.0))


# ------------------------------------------------------------------------------------------------ stance + transition keyframes
def placement(feet, d, f, dx, dy_out, toe, frame):
    """World pose (site pos, R) of foot f displaced by dx (forward) and dy_out (outward, away from the midline) in the stance frame
    and turned out by toe (rad) about the vertical through its site."""
    o, yaw = frame; p, R = feet.site_pose(d, f)
    sgn = 1.0 if f == "left" else -1.0
    off = Rz(yaw)[:2, :2] @ np.array([dx, sgn*dy_out])
    p2 = p.copy(); p2[:2] += off
    return p2, Rz(sgn*toe) @ R


def new_stance_posture(m, kin, feet, q_from, foot_tgt):
    """Standing posture for the foot poses foot_tgt (both feet): CoM over the middle of the two sole centres (+ the settled
    stance's own CoM offset from that middle), pelvis upright at the mean foot heading."""
    d = mujoco.MjData(m); d.qpos[:] = q_from; mujoco.mj_forward(m, d)
    # sole-centre offset from the site, per foot, in the foot frame (constant): place the CoM over the middle of the new sole centres
    cen = {}
    for f in FEET:
        p, R = feet.site_pose(d, f); c = feet.centre(d, f); off = R[:2, :2].T @ (c - p[:2])
        pt, Rt = foot_tgt[f]; cen[f] = pt[:2] + Rt[:2, :2] @ off
    yaw = float(np.angle(np.exp(1j*yaw_of(foot_tgt["left"][1])) + np.exp(1j*yaw_of(foot_tgt["right"][1]))))
    pel_R = Rz(yaw - yaw_of(d.xmat[kin.pelvis].reshape(3, 3))) @ d.xmat[kin.pelvis].reshape(3, 3)
    com_xy = 0.5*(cen["left"] + cen["right"]) + Rz(yaw)[:2, :2] @ STANCE_COM_OFF
    return posture_ik(m, kin, feet, q_from, foot_tgt, com_xy, pel_R, q_pull=q_from)


STANCE_COM_OFF = np.array([0.0, 0.0])   # set from the settled stance at first use (CoM - middle of the sole centres, stance frame)


def _set_stance_com_off(m, feet, kin, q_settled):
    global STANCE_COM_OFF
    d = mujoco.MjData(m); d.qpos[:] = q_settled; mujoco.mj_forward(m, d)
    o, yaw = stance_frame(feet, d); mid = 0.5*(feet.centre(d, "left") + feet.centre(d, "right"))
    STANCE_COM_OFF = Rz(-yaw)[:2, :2] @ (d.subtree_com[kin.pelvis][:2] - mid)


def arms_abducted(kin, q):
    q = np.array(q, float)
    q[kin.jq("left_shoulder_roll_joint")] += ARM_ABD; q[kin.jq("right_shoulder_roll_joint")] -= ARM_ABD
    return q


def arm_clearance(m, kin, d):
    ft = np.zeros(6); best = 1.0
    for (ga, gb, req) in kin.pairs[:kin.n_arm_pairs]:
        best = min(best, float(mujoco.mj_geomDistance(m, d, ga, gb, 0.1, ft)))
    return best


def step_keyframes(m, kin, feet, q_from, swing, tgt):
    """Keyframes of one quasi-static step of foot `swing` from posture q_from (both feet down) to pose tgt=(pos, R).
    Returns (frames, report). frames: list of dict(q, phase, share_left, swing_ref=(pos, R) or None). The arms are abducted
    by ARM_ABD in every frame after the start (the caller's new-stance frame restores them)."""
    stance = "right" if swing == "left" else "left"
    d = mujoco.MjData(m); d.qpos[:] = q_from; mujoco.mj_forward(m, d)
    ps, Rs = feet.site_pose(d, stance); pw, Rw = feet.site_pose(d, swing)
    c_st = feet.centre(d, stance)
    # CoM over the stance sole centre (a small inward bias would cost lateral margin on the other side; centred is the max-margin point)
    tow = feet.centre(d, swing) - c_st; com_ss = c_st + SS_BIAS*tow/max(np.linalg.norm(tow), 1e-9); pel_R = d.xmat[kin.pelvis].reshape(3, 3).copy()
    sh_ss = 1.0 if stance == "left" else 0.0
    frames = [dict(q=q_from.copy(), phase="start", share_left=share_from_com(feet, d, d.subtree_com[kin.pelvis][:2]), swing_ref=None)]
    rep = dict(ik_worst=0.0, leg_clear_min=1.0, arm_clear_min=1.0, ss_cop_min=1.0, ss_torque_max=0.0, step_len=float(np.linalg.norm(tgt[0][:2] - pw[:2])))
    yaw0 = yaw_of(Rw); yaw1 = yaw_of(tgt[1])
    def swing_pose(s_xy, h):
        p = pw + s_xy*(tgt[0] - pw); p[2] = pw[2] + s_xy*(tgt[0][2] - pw[2]) + h
        return p, Rz(yaw0 + s_xy*(yaw1 - yaw0) - yaw0) @ Rw
    seq = [("shift", 0.0, 0.0, None)] + [("lift", 0.0, SWING_H*k/2, None) for k in (1, 2)] + \
          [("swing", s, SWING_H, None) for s in np.linspace(0.25, 1.0, 4)] + [("lower", 1.0, SWING_H*0.5, None), ("lower", 1.0, 0.0, None)]
    q = arms_abducted(kin, q_from); pel_yaw0 = yaw_of(pel_R)
    for ph, sxy, h, _ in seq:
        ft = {stance: (ps, Rs)}
        if ph == "shift": ft[swing] = (pw, Rw)
        else: ft[swing] = swing_pose(sxy, h)
        # pelvis heading follows half the swing foot's yaw change (keeps the hip yaws centred)
        pr = Rz(0.5*(yaw_of(ft[swing][1]) - yaw0)) @ pel_R
        q, r = posture_ik(m, kin, feet, q, ft, com_ss, pr, q_pull=q_from, yaw_free=True)
        dq_ = mujoco.MjData(m); dq_.qpos[:] = q; mujoco.mj_forward(m, dq_)
        pw_ = r["parts"]; air = ph in ("lift", "swing") or (ph == "lower" and h > 0)
        eff = max(max(v) for k_, v in pw_.items() if not (air and k_ == "foot_" + swing))
        if air: eff = max(eff, max(pw_["foot_" + swing])*IK_TOL/SWING_TOL)
        rep["ik_worst"] = max(rep["ik_worst"], eff)
        rep["leg_clear_min"] = min(rep["leg_clear_min"], feet.leg_clearance(dq_)); rep["arm_clear_min"] = min(rep["arm_clear_min"], arm_clearance(m, kin, dq_))
        A, b = feet.polygon(dq_, [stance]); com = dq_.subtree_com[kin.pelvis][:2]
        rep["ss_cop_min"] = min(rep["ss_cop_min"], float(np.min(b - A @ com)))
        _, util = static_torques_shared(m, kin, feet, q, sh_ss)
        rep["ss_torque_max"] = max(rep["ss_torque_max"], float(np.max(util)))
        sref = None if ph == "shift" else ft[swing]
        if ph == "lower" and h == 0.0: sref = (ft[swing][0] - np.array([0, 0, TOUCH_DEPTH]), ft[swing][1])
        frames.append(dict(q=q.copy(), phase=ph, share_left=sh_ss, swing_ref=None if sref is None else (sref[0].tolist(), sref[1].tolist())))
    return frames, rep


def transition_margin(reps, n_steps):
    if n_steps == 0: return 99.0, []
    worst = []; vals = []
    for r in reps:
        vals += [("ik", (IK_TOL - r["ik_worst"])/IK_TOL*SCALE["ik"] if r["ik_worst"] > IK_TOL else 1e3),
                 ("leg", (r["leg_clear_min"] - LEG_CLEAR)/SCALE["leg"]), ("arm", (r["arm_clear_min"] - ARM_CLEAR)/SCALE["leg"]), ("ss_cop", (r["ss_cop_min"] - SS_COP_MIN)/SCALE["ss_cop"]),
                 ("ss_torque", (1.0 - r["ss_torque_max"])/SCALE["ss_torque"]), ("step_len", (STEP_MAX - r["step_len"])/0.05)]
    mn = min(v for _, v in vals); worst = [k for k, v in vals if v < 0]
    return float(mn), worst


def reach_margin(sol):
    """Smallest normalised slack of the balance-type constraints of a solve (S1 constants as frozen = the v1 envelope)."""
    s = dict(com=(sol["com_margin"] - WB.COM_MARGIN)/SCALE["com"], lat=(WB.COM_Y_MAX - abs(sol["com_y_off"]))/SCALE["lat"],
             roll=(WB.TRUNK_ROLL_MAX - abs(sol["trunk_roll"]))/SCALE["roll"], back=(sol["trunk_pitch"] + WB.TRUNK_BACK_MAX)/SCALE["back"],
             torque=(WB.TORQUE_UTIL_MAX - sol["torque_util_max"])/SCALE["torque"], sigma=(sol["sigma_min"] - WB.SIGMA_MIN)/SCALE["sigma"])
    k = min(s, key=s.get); return float(s[k]), k, {a: round(b, 3) for a, b in s.items()}


def candidates(feet, d, targets):
    """The generic candidate grid, ordered by transition cost: (n_steps, total displacement). Each = list of (foot, dx, dy_out)."""
    o, yaw = stance_frame(feet, d)
    c = np.mean([np.asarray(t["pos"], float)[:2] for t in targets], 0); cy = float((Rz(-yaw)[:2, :2] @ (c - o))[1])
    near = ["left", "right"] if abs(cy) < NEAR_Y else (["left"] if cy > 0 else ["right"])
    out = [[]]; one = [(dx, dy, tz) for dx in GRID_DX for dy in GRID_DY for tz in GRID_TOE if (dx, dy, tz) != (0.0, 0.0, 0.0)]
    for f in near:
        for dx, dy, tz in one: out.append([(f, dx, dy, tz)])
        if len(near) == 1:
            far = "right" if f == "left" else "left"
            for dx in GRID_FAR_DX: out.append([(far, dx, 0.0, 0.0)])
    if len(near) == 2:   # both feet, the same displacement mirrored (left first)
        for dx, dy, tz in one: out.append([("left", dx, dy, tz), ("right", dx, dy, tz)])
    cost = lambda c_: (len(c_), sum(np.hypot(a, b) + 0.1*t for _, a, b, t in c_))
    return sorted(out, key=cost)


def eval_candidate(m, kin0, feet, q0, cand, targets, frame, reach=True):
    """Kinematic evaluation of one candidate stance: new posture, transition keyframes, transition margin, reach solve, score."""
    t0 = time.time(); d0 = mujoco.MjData(m); d0.qpos[:] = q0; mujoco.mj_forward(m, d0)
    q = q0.copy(); steps = []; reps = []; ok_ik = True
    for (f, dx, dy, tz) in cand:
        dq = mujoco.MjData(m); dq.qpos[:] = q; mujoco.mj_forward(m, dq)
        tgt = placement(feet, dq, f, dx, dy, tz, frame)
        frames, rep = step_keyframes(m, kin0, feet, q, f, tgt)
        other = "right" if f == "left" else "left"
        ft = {f: tgt, other: feet.site_pose(dq, other)}
        q_last = np.array(frames[-1]["q"]); arm_q = sum((kin0.arm_q[s_] for s_ in SIDES), []); q_last[arm_q] = q[arm_q]
        qn, rn = new_stance_posture(m, kin0, feet, q_last, ft)
        dn = mujoco.MjData(m); dn.qpos[:] = qn; mujoco.mj_forward(m, dn)
        rep["stance_ik"] = rn["worst"]; rep["stance_leg_clear"] = feet.leg_clearance(dn)
        rep["ik_worst"] = max(rep["ik_worst"], rn["worst"]); rep["leg_clear_min"] = min(rep["leg_clear_min"], rep["stance_leg_clear"])
        frames.append(dict(q=qn.copy(), phase="back", share_left=share_from_com(feet, dn, dn.subtree_com[kin0.pelvis][:2]), swing_ref=None))
        steps.append(dict(foot=f, dx=dx, dy_out=dy, toe=tz, place=(tgt[0].tolist(), tgt[1].tolist()), frames=[dict(fr, q=fr["q"].tolist()) for fr in frames]))
        reps.append(rep); q = qn
    tm, t_bind = transition_margin(reps, len(cand))
    ds = mujoco.MjData(m); ds.qpos[:] = q; mujoco.mj_forward(m, ds)
    out = dict(cand=[list(x) for x in cand], n_steps=len(cand), transition_margin=round(tm, 3), transition_binding=t_bind,
               transition_reports=reps, q_stance=q.tolist())
    if tm < 0 or not reach:
        out.update(feasible=False, reach_feasible=None, score=tm, eval_s=round(time.time() - t0, 2), steps=steps); return out
    kin = WB.Kin(m, q)
    sol = WBB.solve(m, ds, targets, kin=kin, env=WBB.V1_ENVELOPE)
    rm, rk, rs = reach_margin(sol)
    score = min(rm, tm)
    out.update(feasible=bool(sol["feasible"]), reach_feasible=bool(sol["feasible"]), reach_margin=round(rm, 3), reach_margin_key=rk, reach_slacks=rs,
               res_pos_mm=round(1000*max(sol["residual_pos"]), 3), res_rot_deg=round(float(np.degrees(max(sol["residual_rot"]))), 3),
               binding=sol["binding"], cons_ok=sol["cons_ok"], torque_ok=sol["torque_ok"], attempt=sol.get("attempt"), score=round(score, 3),
               solve_s=sol["solve_s"], eval_s=round(time.time() - t0, 2), steps=steps)
    return out


_PLANNER = {}


def _planner_model():
    """Planning model = S1's plant model at 1 ms with its settled stance (kinematics only; dt does not enter)."""
    if "S" not in _PLANNER:
        S = WB._plant(0.001); m = S["m"]; kin = WB.Kin(m, S["q_settled"]); feet = Feet(m, kin)
        _set_stance_com_off(m, feet, kin, S["q_settled"])
        _PLANNER.update(S=S, m=m, kin=kin, feet=feet, q0=np.array(S["q_settled"]))
    return _PLANNER


def plan_stance(model, targets, q0=None, exhaustive=False, verbose=False):
    """Choose a stance for hand targets (list of wholebody target dicts) from the posture q0 (default: the settled stance of the
    planning plant). Returns dict(choice=<candidate eval or None>, tried=[summaries], rule=...). model may be None (the planning
    model is used)."""
    P = _planner_model(); m = P["m"] if model is None else model
    kin = P["kin"] if model is None else WB.Kin(m, q0); feet = P["feet"] if model is None else Feet(m, kin)
    if model is not None and q0 is not None: _set_stance_com_off(m, feet, kin, q0)
    q0 = P["q0"] if q0 is None else np.asarray(q0, float)
    d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d); frame = stance_frame(feet, d)
    t0 = time.time(); tried = []; choice = None; best = None; near = None
    for cand in candidates(feet, d, targets):
        ev = eval_candidate(m, kin, feet, q0, cand, targets, frame)
        summ = {k: ev.get(k) for k in ("cand", "n_steps", "transition_margin", "transition_binding", "feasible", "reach_margin", "reach_margin_key",
                                       "res_pos_mm", "res_rot_deg", "binding", "score", "eval_s", "attempt", "cons_ok", "torque_ok")}
        if not ev["feasible"] and ev.get("reach_feasible") is not None and ev["transition_margin"] >= 0 and ev["cons_ok"] and ev["torque_ok"] \
                and ev["res_pos_mm"] <= 1000*WB.REFUSE_POS and ev["res_rot_deg"] <= np.degrees(WB.REFUSE_ROT):
            if near is None or ev["res_pos_mm"] < near["res_pos_mm"]: near = ev     # executable under S1's refusal rule
        tried.append(summ)
        if verbose: print(json.dumps(summ, default=float), flush=True)
        if ev["feasible"] and (best is None or ev["score"] > best["score"]): best = ev
        if ev["feasible"] and ev["score"] >= M_REQ - 0.01 and choice is None:   # (0.01: evaluate()'s own tolerance on the bounds)
            choice = ev
            if not exhaustive: break
    rule = "first in transition-cost order with score >= M_REQ"
    if choice is None and best is not None: choice = best; rule = "no candidate reached M_REQ: the feasible candidate with the largest score"
    if choice is None and near is not None:
        choice = near; rule = "no feasible candidate: the smallest-residual candidate S1's refusal rule executes (constraints met, residual < REFUSE_POS)"
    if choice is None: rule = "no feasible or executable candidate: refused"
    fallback = None
    if choice is None:   # report the closest candidate (smallest residual among those with a safe transition)
        rr = [t for t in tried if t.get("res_pos_mm") is not None]
        fallback = min(rr, key=lambda t: t["res_pos_mm"]) if rr else None
    return dict(choice=choice, rule=rule, tried=tried, closest_infeasible=fallback, plan_s=round(time.time() - t0, 1), code_sha=code_sha())


def code_sha():
    h = hashlib.sha256()
    for f in (os.path.abspath(__file__), os.path.abspath(WB.__file__), os.path.abspath(WBB.__file__)): h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ transition execution
def _qinterp(qa, qb, s):
    q = qa + s*(qb - qa); q[3:7] /= np.linalg.norm(q[3:7]); return q


def _minjerk(x):
    x = float(np.clip(x, 0.0, 1.0)); return x**3*(10 - 15*x + 6*x*x)


def _pose_interp(pa, pb, s):
    (p0, R0), (p1, R1) = pa, pb
    return np.asarray(p0) + s*(np.asarray(p1) - np.asarray(p0)), WB.slerp_R(np.asarray(R0), np.asarray(R1), s)


class _Group:
    """A phase of the transition: keyframes traversed with one minimum-jerk profile (uniform in the keyframe index)."""
    def __init__(self, kind, qs, T, share, swing_refs=None, swing=None, stance=None):
        self.kind, self.qs, self.T, self.share, self.swing_refs, self.swing, self.stance = kind, [np.asarray(q, float) for q in qs], float(T), share, swing_refs, swing, stance

    def at(self, tau):
        s = _minjerk(tau/self.T) if self.T > 0 else 1.0; n = len(self.qs) - 1
        if n == 0: return self.qs[0], s, (None if not self.swing_refs else self.swing_refs[0])
        x = s*n; k = min(int(np.floor(x)), n - 1); u = x - k
        q = _qinterp(self.qs[k], self.qs[k + 1], u)
        sr = None
        if self.swing_refs:
            sr = _pose_interp(self.swing_refs[k], self.swing_refs[k + 1], u)
        return q, s, sr


def execute_transition(S, d, kin, feet, cand, record=False, verbose=False):
    """Execute the steps of candidate `cand` on plant S from state d (modified in place). Returns a report dict with the gates
    of the transition. The keyframes are recomputed from the measured state (each step from the state after the previous one)."""
    import branch_i as BI, plant as P_
    from engine import core
    m = S["m"]; dt = m.opt.timestep; mass = float(sum(m.body_mass[b] for b in kin.robot_bodies)); Mg = mass*G
    ctl = core.landing_controller(S, "G1H")[0]
    arm_a = WB._servo_setup(S, ctl, kin)
    fing = [a for a in range(m.nu) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) or "")]
    arm_all = set(arm_a["right"]) | set(arm_a["left"])
    body_act = [a for a in range(m.nu) if a not in fing and a not in arm_all]
    wbb = WBB.WholeBodyBalance(m, kin, body_act, mass)
    act_q = {a: int(m.jnt_qposadr[int(m.actuator_trnid[a][0])]) for a in range(m.nu)}
    leg_act = {f: [next(a for a in range(m.nu) if act_q[a] == qa) for qa in feet.leg_q[f]] for f in FEET}
    bi = {a: i for i, a in enumerate(body_act)}
    q_st = d.qpos.copy(); frame = stance_frame(feet, d)
    J = S["jarr"]; om = J["om"] if len(J["om"]) == len(J["dof"]) else np.asarray(J["om"])[J["ti"]]
    alpha = dt/(WB.LAG + dt); tgt_f = None; fl = kin.floor
    dk = mujoco.MjData(m); dc = mujoco.MjData(m)
    rep = dict(steps=[], aborted=False, fall=None, self_contact=None, leg_contact=None, slip_max=0.0, tilt_dev=0.0, comz_dev=0.0,
               overspeed=0.0, sat_n=np.zeros(m.nu), n=0, cp_err_max=np.zeros(2), qp_fail=0, t_total=0.0)
    slip_anchor = {f: None for f in FEET}; trace = []
    st = dict(t=0.0, step=0, integ=np.zeros(2), e_f=None, dq_bal=np.zeros(len(body_act)), dq_cmd=np.zeros(len(body_act)), ff_off=np.zeros(len(body_act)),
              qsw=None, k_last=None, tg=np.zeros(m.nu))

    def run_group(g, anchor, ff_scale=lambda tau: 1.0, until=None, tmax=None, hold_s=0.1, until_done=False):
        """Run one group to completion (or until `until(d)` holds for 0.1 s, or tmax). Returns (completed, elapsed)."""
        nonlocal tgt_f
        t0 = st["t"]; ok_since = None; T = g.T if tmax is None else tmax
        nsteps = int(round(T/dt)); tg = st["tg"]; sref = None; st["k_last"] = None   # a group starts with a control update
        for k in range(nsteps):
            t = st["t"]; tau = t - t0
            k_c = int(round(t/WB.CTRL_DT, 6))
            if k_c != st["k_last"]:
                st["k_last"] = k_c; tc = k_c*WB.CTRL_DT
                q_ref, s, sref = g.at(min(tc - t0, g.T))
                if k_c % WBB.BAL_EVERY == 0:
                    dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
                    com_r = dk.subtree_com[kin.pelvis].copy(); anc_r = (dk.site_xpos[feet.site[anchor]][:2].copy() if anchor != "mid" else
                                                                       0.5*(dk.site_xpos[feet.site['left']][:2] + dk.site_xpos[feet.site['right']][:2]))
                    q2, _, _ = g.at(min(tc - t0 + 0.01, g.T)); dk.qpos[:] = q2; mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
                    vref = (dk.subtree_com[kin.pelvis][:2] - com_r[:2])/0.01
                    sh = g.share(s) if callable(g.share) else g.share
                    tau_ff, _ = static_torques_shared(m, kin, feet, q_ref, sh)
                    st["ff_off"] = np.array([tau_ff[int(m.jnt_dofadr[int(m.actuator_trnid[a][0])])]/m.actuator_gainprm[a][0] for a in body_act])*ff_scale(tc - t0)
                    w0 = np.sqrt(G/max(com_r[2], 0.2)); com = d.subtree_com[kin.pelvis]; vcom = P_.com_velocity(m, d); cp = com[:2] + vcom[:2]/w0
                    anc_m = (d.site_xpos[feet.site[anchor]][:2] if anchor != "mid" else 0.5*(d.site_xpos[feet.site['left']][:2] + d.site_xpos[feet.site['right']][:2]))
                    e = cp - (anc_m + (com_r[:2] - anc_r) + vref/w0)
                    st["e_f"] = e.copy() if st["e_f"] is None else st["e_f"] + min(1.0, WBB.BAL_EVERY*WB.CTRL_DT/WBB.TAU_E)*(e - st["e_f"])
                    rep["cp_err_max"] = np.maximum(rep["cp_err_max"], np.abs(st["e_f"]))
                    ki = np.asarray(WBB.K_I, float); kcp = np.asarray(WBB.K_CP, float)
                    st["integ"] = np.clip(st["integ"] + st["e_f"]*WBB.BAL_EVERY*WB.CTRL_DT, -WBB.I_MAX/ki, WBB.I_MAX/ki)
                    dcom = -(kcp*st["e_f"] + ki*st["integ"])
                    st["dq_bal"] = wbb.correction(q_ref, dcom, np.zeros(2), st["ff_off"], hands=[]); rep["qp_fail"] += (not wbb.last["ok"])
                st["dq_cmd"] += min(1.0, WB.CTRL_DT/WBB.TAU_DQ)*(st["dq_bal"] - st["dq_cmd"])
                for a in fing: tg[a] = q_st[act_q[a]]
                for i, a in enumerate(body_act): tg[a] = q_ref[act_q[a]] + st["ff_off"][i] + st["dq_cmd"][i]
                for sd in SIDES:
                    for a in arm_a[sd]: tg[a] = q_ref[act_q[a]]
                # swing foot: world-frame body IK of the swing leg on the measured base (S1's hand-loop pattern)
                if sref is not None and g.swing is not None:
                    f = g.swing; qa = feet.leg_q[f]; ad = feet.leg_dof[f]
                    if st["qsw"] is None: st["qsw"] = q_ref[qa].copy()
                    if k_c % LOOP_EVERY == 0:
                        st["qsw"] = st["qsw"] + (q_ref[qa] - st.get("qsw_ref_prev", q_ref[qa])); st["qsw_ref_prev"] = q_ref[qa].copy()
                        dc.qpos[:] = d.qpos
                        for _ in range(2):
                            dc.qpos[qa] = st["qsw"]; mujoco.mj_kinematics(m, dc); mujoco.mj_comPos(m, dc)
                            p = dc.site_xpos[feet.site[f]]; R = dc.site_xmat[feet.site[f]].reshape(3, 3)
                            ep = sref[0] - p; er = WB.rotvec(sref[1] @ R.T)
                            a_ = np.zeros((3, m.nv)); r_ = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dc, a_, r_, feet.site[f])
                            Ja = np.vstack([a_[:, ad], r_[:, ad]]); e6 = np.concatenate([ep, er])
                            dq6 = np.linalg.solve(Ja.T @ Ja + 1e-4*np.eye(6), Ja.T @ e6 + 1e-4*(q_ref[qa] - st["qsw"]))
                            st["qsw"] = np.clip(st["qsw"] + dq6, [kin.lo[i] for i in ad], [kin.hi[i] for i in ad])
                    for j, a in enumerate(leg_act[f]): tg[a] = st["qsw"][j] + st["ff_off"][bi[a]]
                for a in range(m.nu): tg[a] = np.clip(tg[a], *m.actuator_ctrlrange[a])
                if tgt_f is None: tgt_f = tg.copy()
            tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
            ff = d.qfrc_bias
            for sd in SIDES:
                for a in arm_a[sd]:
                    dof = int(m.jnt_dofadr[int(m.actuator_trnid[a][0])]); d.ctrl[a] = np.clip(tgt_f[a] + ff[dof]/m.actuator_gainprm[a][0], *m.actuator_ctrlrange[a])
            BI.backemf_brake(m, d, S); mujoco.mj_step(m, d); st["t"] += dt
            # ---- monitors
            for ci in range(d.ncon):
                c = d.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
                if fl in (g1, g2):
                    o = g2 if g1 == fl else g1
                    if o in kin.robot_geom_set and o not in kin.foot_geoms and rep["fall"] is None: rep["fall"] = (round(st["t"], 3), "floor:" + kin.bname(int(m.geom_bodyid[o])))
                elif g1 in kin.robot_geom_set and g2 in kin.robot_geom_set:
                    b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                    if g1 in kin.arm_geom_set or g2 in kin.arm_geom_set:
                        same = any(b1 in kin.arm_bodies[s_] and b2 in kin.arm_bodies[s_] for s_ in SIDES)
                        if not same and rep["self_contact"] is None: rep["self_contact"] = (round(st["t"], 3), kin.bname(b1), kin.bname(b2))
                    elif ((g1 in feet.leg_geoms["left"] and g2 in feet.leg_geoms["right"]) or (g2 in feet.leg_geoms["left"] and g1 in feet.leg_geoms["right"])) and rep["leg_contact"] is None:
                        rep["leg_contact"] = (round(st["t"], 3), kin.bname(b1), kin.bname(b2))
            rep["overspeed"] = max(rep["overspeed"], float(np.max(np.abs(d.qvel[J["dof"]])/om)))
            rep["n"] += 1; rep["sat_n"] += (np.abs(d.actuator_force) >= 0.99*m.actuator_forcerange[:, 1]) & (m.actuator_forcelimited > 0)
            if k % max(1, int(round(0.002/dt))) == 0:
                for f in FEET:
                    ld = feet.load(m, d, f); p = d.site_xpos[feet.site[f]][:2].copy()
                    if ld > LOAD_FRAC*Mg:
                        if slip_anchor[f] is None: slip_anchor[f] = p
                        rep["slip_max"] = max(rep["slip_max"], float(np.linalg.norm(p - slip_anchor[f])))
                    else: slip_anchor[f] = None
                q_ref, _, _ = g.at(min(st["t"] - t0, g.T)); dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
                rep["tilt_dev"] = max(rep["tilt_dev"], float(np.arccos(np.clip(d.xmat[kin.torso].reshape(3, 3)[:, 2] @ dk.xmat[kin.torso].reshape(3, 3)[:, 2], -1, 1))))
                rep["comz_dev"] = max(rep["comz_dev"], float(abs(d.subtree_com[kin.pelvis][2] - dk.subtree_com[kin.pelvis][2])))
                if record and k % max(1, int(round(0.02/dt))) == 0:
                    trace.append(dict(t=round(st["t"], 3), kind=g.kind, load=[round(feet.load(m, d, f_)/Mg, 3) for f_ in FEET], e=np.round(1000*(st["e_f"] if st["e_f"] is not None else np.zeros(2)), 1).tolist(),
                                      tilt=round(rep["tilt_dev"], 3), sw=None if st["qsw"] is None or g.swing is None else np.round(1000*(d.site_xpos[feet.site[g.swing]] - (sref[0] if sref is not None else d.site_xpos[feet.site[g.swing]])), 1).tolist()))
                if until is not None:
                    if until(d): ok_since = st["t"] if ok_since is None else ok_since
                    else: ok_since = None
                    if ok_since is not None and st["t"] - ok_since >= hold_s - 1e-9: st["event"] = True; return True, st["t"] - t0
            if rep["fall"] is not None or rep["tilt_dev"] > WB.FALL_TILT or rep["comz_dev"] > WB.FALL_COMZ:
                if rep["fall"] is None: rep["fall"] = (round(st["t"], 3), "tilt" if rep["tilt_dev"] > WB.FALL_TILT else "comz")
                return False, st["t"] - t0
        return (until is None) or until_done, st["t"] - t0

    q_cur = d.qpos.copy(); t_wall = time.time()
    for si, (f, dx, dy, tz) in enumerate(cand):
        stance = "right" if f == "left" else "left"
        mujoco.mj_forward(m, d)
        tgt = placement(feet, d, f, dx, dy, tz, frame)
        frames, krep = step_keyframes(m, kin, feet, q_cur, f, tgt)
        srep = dict(foot=f, plan=[float(tgt[0][0]), float(tgt[0][1]), yaw_of(tgt[1])], keyframes=krep)
        sh0 = frames[0]["share_left"]; sh1 = frames[1]["share_left"]
        g_shift = _Group("shift", [frames[0]["q"], frames[1]["q"]], T_SHIFT, lambda s, a=sh0, b=sh1: a + s*(b - a))
        if not run_group(g_shift, stance)[0]: srep["result"] = "fell_in_shift"; rep["steps"].append(srep); break
        hold = _Group("wait", [frames[1]["q"]], 0.0, sh1)
        def _unloaded(d_, f_=f, s_=stance):
            if feet.load(m, d_, f_) >= UNLOAD_FRAC*Mg: return False
            w0 = np.sqrt(G/max(d_.subtree_com[kin.pelvis][2], 0.2)); cp = d_.subtree_com[kin.pelvis][:2] + P_.com_velocity(m, d_)[:2]/w0
            A, b = feet.polygon(d_, [s_]); return float(np.min(b - A @ cp)) >= UNLOAD_CP
        unloaded, tw = run_group(hold, stance, until=_unloaded, tmax=T_UNLOAD_MAX)
        srep["unload_wait_s"] = round(tw, 3)
        if not unloaded:
            if rep["fall"] is None:
                rep["aborted"] = True; srep["result"] = "aborted_no_unload"
                run_group(_Group("abort", [frames[1]["q"], frames[0]["q"]], T_SHIFT, lambda s, a=sh1, b=sh0: a + s*(b - a)), stance)
            else: srep["result"] = "fell_waiting"
            rep["steps"].append(srep); break
        ph = lambda name: [fr for fr in frames if fr["phase"] == name]
        lift = ph("lift"); swing = ph("swing"); lower = ph("lower")
        p_lift0 = (feet.site_pose(d, f)[0], feet.site_pose(d, f)[1])
        sw_refs = lambda frs: [(np.asarray(fr["swing_ref"][0]), np.asarray(fr["swing_ref"][1])) for fr in frs]
        T_sw = max(T_SWING_MIN, krep["step_len"]/V_SWING + abs(tz)/1.0)
        st["qsw"] = None; st.pop("qsw_ref_prev", None)
        groups = [_Group("lift", [frames[1]["q"]] + [fr["q"] for fr in lift], T_LIFT, sh1, [p_lift0] + sw_refs(lift), f, stance),
                  _Group("swing", [lift[-1]["q"]] + [fr["q"] for fr in swing], T_sw, sh1, sw_refs(lift[-1:]) + sw_refs(swing), f, stance),
                  _Group("lower", [swing[-1]["q"]] + [fr["q"] for fr in lower], T_LOWER, sh1, sw_refs(swing[-1:]) + sw_refs(lower), f, stance)]
        okg = True
        for g in groups:
            st["event"] = False
            if g.kind == "lower":   # touchdown latched at the first load: the reference stops descending
                ok_, _ = run_group(g, stance, until=lambda d_, f_=f: feet.load(m, d_, f_) > TOUCH_LOAD*Mg, hold_s=0.0, until_done=True)
                srep["touch_event"] = bool(st["event"]); srep["touch_t"] = round(st["t"], 3)
                if rep["fall"] is not None: okg = False; break
            elif not run_group(g, stance)[0]: okg = False; break
        if not okg: srep["result"] = "fell_in_" + g.kind; rep["steps"].append(srep); break
        q_meas = d.qpos.copy()
        if not run_group(_Group("touch", [q_meas], 0.2, sh1), stance)[0]: srep["result"] = "fell_in_touch"; rep["steps"].append(srep); break
        # placement (measured at touchdown) and the new stance posture for the MEASURED foot poses
        pf, Rf = feet.site_pose(d, f)
        srep["place_err_mm"] = round(1000*float(np.linalg.norm(pf[:2] - tgt[0][:2])), 2)
        srep["place_yaw_err_deg"] = round(float(np.degrees(abs(np.angle(np.exp(1j*(yaw_of(Rf) - yaw_of(tgt[1]))))))), 2)
        q_touch = q_meas
        ft_meas = {x: feet.site_pose(d, x) for x in FEET}
        arm_q = sum((kin.arm_q[s_] for s_ in SIDES), []); q_init = d.qpos.copy(); q_init[arm_q] = q_cur[arm_q]   # arms back to the pre-step posture
        q_new, rn = new_stance_posture(m, kin, feet, q_init, ft_meas)
        dn = mujoco.MjData(m); dn.qpos[:] = q_new; mujoco.mj_forward(m, dn); sh_new = share_from_com(feet, dn, dn.subtree_com[kin.pelvis][:2])
        g_back = _Group("back", [q_touch, q_new], T_BACK, lambda s, a=sh1, b=sh_new: a + s*(b - a))
        if not run_group(g_back, stance)[0]: srep["result"] = "fell_in_back"; rep["steps"].append(srep); break
        if not run_group(_Group("pause", [q_new], T_SETTLE_STEP, sh_new), "mid")[0]: srep["result"] = "fell_in_pause"; rep["steps"].append(srep); break
        pf, Rf = feet.site_pose(d, f)
        srep["place_err_end_mm"] = round(1000*float(np.linalg.norm(pf[:2] - tgt[0][:2])), 2)
        srep["place_yaw_err_end_deg"] = round(float(np.degrees(abs(np.angle(np.exp(1j*(yaw_of(Rf) - yaw_of(tgt[1]))))))), 2)
        srep["new_stance_ik"] = rn["worst"]; srep["result"] = "placed"; rep["steps"].append(srep); q_cur = q_new
    if rep["fall"] is None and not rep["aborted"] and all(s_.get("result") == "placed" for s_ in rep["steps"]):
        ff_out = lambda tau: float(np.clip(1.0 - (tau - (T_SETTLE_END - FF_OUT - 0.2))/FF_OUT, 0.0, 1.0))
        run_group(_Group("settle", [q_cur], T_SETTLE_END, rep["steps"][-1] and share_from_com(feet, d, d.subtree_com[kin.pelvis][:2])), "mid", ff_scale=ff_out)
    rep["t_total"] = round(st["t"], 3); rep["wall_s"] = round(time.time() - t_wall, 1)
    rep["sat_frac"] = float(np.max(rep["sat_n"]/max(rep["n"], 1))); rep["sat_actuator"] = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(np.argmax(rep["sat_n"]))) if rep["sat_frac"] > 0 else None
    rep.pop("sat_n"); rep["cp_err_max_mm"] = np.round(1000*rep.pop("cp_err_max"), 1).tolist()
    placed = [s_ for s_ in rep["steps"] if s_.get("result") == "placed"]
    g = dict(g_step_done=len(placed) == len(cand) and not rep["aborted"],
             g_step_fall=rep["fall"] is None,
             g_step_self=rep["self_contact"] is None and rep["leg_contact"] is None,
             g_step_place=all(s_["place_err_end_mm"] < 1000*PLACE_POS and s_["place_yaw_err_end_deg"] < np.degrees(PLACE_YAW) for s_ in placed) and len(placed) == len(cand),
             g_step_slip=rep["slip_max"] < SLIP_MAX,
             g_step_env=rep["overspeed"] <= WB.OVERSPEED_TOL and rep["sat_frac"] < WB.SAT_FRAC)
    rep.update({k: bool(v) for k, v in g.items()}); rep["ok"] = all(g.values())
    rep["slip_max_mm"] = round(1000*rep.pop("slip_max"), 2); rep["tilt_dev"] = round(rep["tilt_dev"], 4); rep["comz_dev_mm"] = round(1000*rep.pop("comz_dev"), 1)
    if record: rep["trace"] = trace
    if verbose: print(json.dumps({k: v for k, v in rep.items() if k != "trace"}, default=float), flush=True)
    return rep


# ------------------------------------------------------------------------------------------------ plan cache + run_target
def _tkey(target):
    return hashlib.sha256(json.dumps(target["hands"], sort_keys=True, default=float).encode()).hexdigest()[:12]


def plan_cached(target, verbose=False):
    """plan_stance for one target, cached on disk per (target hands, code sha)."""
    os.makedirs(f"{OUT}/plans", exist_ok=True)
    path = f"{OUT}/plans/{target.get('id', 'x')}_{_tkey(target)}_{code_sha()}.json"
    if os.path.exists(path): return json.load(open(path))
    pl = plan_stance(None, target["hands"], verbose=verbose)
    ch = pl["choice"]
    slim = dict(rule=pl["rule"], tried=pl["tried"], plan_s=pl["plan_s"], code_sha=pl["code_sha"], closest_infeasible=pl["closest_infeasible"],
                choice=None if ch is None else {k: ch[k] for k in ch if k not in ("steps", "q_stance", "transition_reports")},
                choice_steps=None if ch is None else [{k: v for k, v in s_.items() if k != "frames"} for s_ in ch["steps"]],
                choice_transition=None if ch is None else ch["transition_reports"])
    json.dump(slim, open(path, "w"), indent=1, default=float)
    return slim


class _handoff_plant:
    """Make wholebody._plant return this plant with the handed-off state as its settled state (engine.core.handoff's convention:
    the frozen rollout reads S['q_settled'] / S['v_settled'])."""
    def __init__(self, S, q, v): self.S, self.q, self.v = S, np.asarray(q, float).copy(), np.asarray(v, float).copy()
    def __enter__(self):
        self.orig = WB._plant; self.q0, self.v0 = self.S["q_settled"], self.S["v_settled"]
        self.S["q_settled"], self.S["v_settled"] = self.q, self.v; S = self.S
        WB._plant = lambda dt, scene=None: S
        return S
    def __exit__(self, *a):
        WB._plant = self.orig; self.S["q_settled"], self.S["v_settled"] = self.q0, self.v0


def run_target(target, dt, seed=0, plan=None, record=False, verbose=False):
    """One target on a fresh plant at dt: the planned stance transition (if any), then S1b's reach controller (v2 loop, v1
    envelope = its PRIMARY arm) from the handed-off state. Returns a flat dict: S1b's fields + the transition's (step_*) + ok."""
    tw = time.time()
    plan = plan or plan_cached(target)
    ch = plan["choice"]; cand = [] if ch is None else [tuple(x) for x in ch["cand"]]
    if not cand:   # no step (fixed stance chosen, or nothing feasible: S1b from the settled stance, its own refusal rule)
        r = WBB.run_target(target, dt, seed, env=WBB.V1_ENVELOPE, record=record)
        r.update(stance="none" if ch is not None else "none_refused", stance_cand=[], step_ok=True, plan_rule=plan["rule"], plan_score=None if ch is None else ch["score"])
        r["wall_s"] = round(time.time() - tw, 1); return r
    S = WB._plant(dt); m = S["m"]
    d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.qpos[0] += 1e-9*(1 + int(seed)); mujoco.mj_forward(m, d)
    kin = WB.Kin(m, S["q_settled"]); feet = Feet(m, kin); _set_stance_com_off(m, feet, kin, S["q_settled"])
    trep = execute_transition(S, d, kin, feet, cand, record=record, verbose=verbose)
    base = dict(id=target.get("id"), cls=target.get("cls"), dt=m.opt.timestep, seed=int(seed), stance=json.dumps(cand), stance_cand=cand,
                plan_rule=plan["rule"], plan_score=ch["score"], plan_res_pos_mm=ch.get("res_pos_mm"),
                step={k: v for k, v in trep.items() if k != "trace"}, step_ok=trep["ok"])
    if record: base["step_trace"] = trep.get("trace")
    if trep["fall"] is not None or trep["aborted"] or not trep["g_step_done"]:
        reasons = ["step_" + k[7:] for k in ("g_step_done", "g_step_fall", "g_step_self", "g_step_place", "g_step_slip", "g_step_env") if not trep[k]]
        base.update(ok=False, reasons=reasons + (["step_aborted"] if trep["aborted"] else []), refused=False, reach_run=False, wall_s=round(time.time() - tw, 1))
        return base
    with _handoff_plant(S, d.qpos, d.qvel):
        r = WBB.run_target(target, m.opt.timestep, seed, env=WBB.V1_ENVELOPE, record=record)
    step_reasons = ["step_" + k[7:] for k in ("g_step_fall", "g_step_self", "g_step_place", "g_step_slip", "g_step_env") if not trep[k]]
    r.update(base); r["reach_run"] = True
    r["reasons"] = list(r.get("reasons", [])) + step_reasons; r["ok"] = bool(r["ok"] and trep["ok"])
    r["wall_s"] = round(time.time() - tw, 1)
    return r


# ------------------------------------------------------------------------------------------------ batteries
DEV_SEED = 101
SEALED_SEED = 404       # NEW seed (S1 dev/S1b dev 101, S1b sealed 303, S1 sealed 202)
N_SEALED = 20           # per class of wholebody.draw_targets: 20 floor, 10 floor pair (odd bimanual draws), 20 table, 20 low


def subclass(t):
    return WBB.subclass(t)


def dev_targets():
    """S1b's dev floor (6) and floor-pair (3) draws (seed 101, 6 per class; S1's dev floor targets are its first 4) + 3 table and
    3 low controls from the same draw."""
    tg = WB.draw_targets(DEV_SEED, 6)
    pick = lambda c, k: [t for t in tg if subclass(t) == c][:k]
    return pick("floor", 6) + pick("floor_pair", 3) + pick("table", 3) + pick("low", 3)


def sealed_targets():
    tg = WB.draw_targets(SEALED_SEED, N_SEALED)
    pick = lambda c, k: [t for t in tg if subclass(t) == c][:k]
    return pick("floor", 20) + pick("floor_pair", 10) + pick("table", 6) + pick("low", 6)


def _plan_job(t):
    try:
        p = plan_cached(t); return dict(id=t["id"], rule=p["rule"], cand=None if p["choice"] is None else p["choice"]["cand"],
                                         score=None if p["choice"] is None else p["choice"]["score"], plan_s=p["plan_s"])
    except Exception as ex:
        import traceback; return dict(id=t["id"], error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])


def _job(args):
    target, dt, arm = args
    try:
        if arm == "s1c": r = run_target(target, dt, 0)
        elif arm == "s1": r = WB.run_target(target, dt, 0, mode="wholebody")
        elif arm == "s1b": r = WBB.run_target(target, dt, 0, env=WBB.V1_ENVELOPE)
        else: raise ValueError(arm)
        r.pop("trace", None); r.pop("diag", None)
    except Exception as ex:
        import traceback
        r = dict(id=target.get("id"), cls=target.get("cls"), dt=dt, ok=False, reasons=["error"], error=repr(ex)[:300], tb=traceback.format_exc()[-1500:])
    r.update(arm=arm, subcls=subclass(target))
    return r


def run_battery(tag, targets, arms, workers=4, dts=(0.001, 0.0005)):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    if WB._free_gb() < 8.0: raise SystemExit(f"only {WB._free_gb():.1f} GB available; need > 8")
    t0 = time.time()
    if "s1c" in arms:      # plans first (kinematic, cached; shared by both dt)
        with Pool(workers, maxtasksperchild=4) as P, open(f"{OUT}/{tag}_plans.jsonl", "w") as fh:
            for r in P.imap_unordered(_plan_job, targets, chunksize=1):
                fh.write(json.dumps(r, default=float) + "\n"); fh.flush(); print("[plan]", json.dumps(r, default=float), f"t={time.time() - t0:.0f}s", flush=True)
    jobs = [(t, dt, a) for t in targets for a in arms for dt in dts]; rows = []
    with Pool(workers, maxtasksperchild=6) as P, open(f"{OUT}/{tag}_runs.jsonl", "w") as fh:
        for r in P.imap_unordered(_job, jobs, chunksize=1):
            rows.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print(f"[{len(rows)}/{len(jobs)}] {r.get('arm')} {r.get('id')} dt={r.get('dt')} ok={r.get('ok')} {r.get('reasons')} stance={r.get('stance')} "
                  f"pos={r.get('hold_pos_mm')} wall={r.get('wall_s')} t={time.time() - t0:.0f}s", flush=True)
    return rows


def summarize(rows, targets):
    """Per arm: pass at both dt per target, by subclass, Wilson 95%, failures by mechanism; paired s1c vs each other arm."""
    arms = sorted(set(r["arm"] for r in rows)); by = {}
    for r in rows: by.setdefault((r["arm"], r["id"]), []).append(r)
    out = dict(arms={}, paired={}, n_targets=len(targets)); okm = {}
    for a in arms:
        cls = {}; mech = {}; okm[a] = {}
        for t in targets:
            rr = by.get((a, t["id"]), []); ok = len(rr) == 2 and all(x["ok"] for x in rr); okm[a][t["id"]] = ok
            c = cls.setdefault(subclass(t), [0, 0, 0, 0]); c[0] += ok; c[1] += 1
            c[2] += any(x["ok"] for x in rr if abs(x["dt"] - 0.001) < 1e-9); c[3] += any(x["ok"] for x in rr if abs(x["dt"] - 0.0005) < 1e-9)
            for x in rr:
                for y in x.get("reasons", []): mech[y] = mech.get(y, 0) + 1
        k = sum(okm[a].values()); n = len(targets)
        out["arms"][a] = dict(pass_both=k, n=n, wilson95=WB.wilson(k, n), failures_by_mechanism=mech,
                              by_class={c: dict(pass_both=v[0], n=v[1], pass_1ms=v[2], pass_05ms=v[3], wilson95=WB.wilson(v[0], v[1])) for c, v in cls.items()})
    if "s1c" in okm:
        for a in arms:
            if a == "s1c": continue
            pc = {}
            for t in targets:
                c = pc.setdefault(subclass(t), dict(both=0, s1c_only=0, other_only=0, neither=0)); x, y = okm["s1c"][t["id"]], okm[a][t["id"]]
                c["both" if x and y else "s1c_only" if x else "other_only" if y else "neither"] += 1
            out["paired"][f"s1c vs {a}"] = pc
    out["per_target"] = okm
    return out


def _stamp(): return datetime.datetime.now().isoformat(timespec="seconds")


def manifest():
    files = [os.path.abspath(__file__), os.path.abspath(WB.__file__), os.path.abspath(WBB.__file__)]
    return dict(created=_stamp(), code_sha=code_sha(), files={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
                constants={k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple, str, np.ndarray))})


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "help"
    os.makedirs(OUT, exist_ok=True)
    if cmd == "plan":
        tg = {t["id"]: t for t in dev_targets()}[argv[2]]; p = plan_stance(None, tg["hands"], verbose=True)
        print(json.dumps({k: v for k, v in p.items() if k != "tried"}, default=lambda x: None)[:3000])
    elif cmd == "dev":
        tag = argv[2] if len(argv) > 2 else "dev"
        arms = argv[3].split(",") if len(argv) > 3 else ["s1c", "s1"]
        tg = dev_targets(); rows = run_battery(tag, tg, arms)
        prev = f"{OUT}/dev_s1_runs.jsonl"
        s = summarize(rows, tg); s.update(created=_stamp(), code_sha=code_sha(), targets=tg, tag=tag)
        json.dump(s, open(f"{OUT}/{tag}_summary.json", "w"), indent=1, default=float)
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets")}, indent=1, default=float))
    elif cmd == "sealed":
        lock = f"{OUT}/sealed.lock"
        if os.path.exists(lock): raise SystemExit(f"sealed set already run ({open(lock).read().strip()}); refusing to run twice")
        if not os.path.exists(f"{OUT}/prediction.json"): raise SystemExit("prediction.json missing: predict before the sealed run")
        mf = manifest(); json.dump(mf, open(f"{OUT}/sealed_manifest.json", "w"), indent=1, default=float)
        open(lock, "w").write(f"{_stamp()} code {code_sha()} seed {SEALED_SEED} arms s1c,s1,s1b\n")
        tg = sealed_targets(); rows = run_battery("sealed", tg, ["s1c", "s1", "s1b"])
        s = summarize(rows, tg); s.update(created=_stamp(), code_sha=code_sha(), targets=tg, manifest=mf)
        json.dump(s, open(f"{OUT}/sealed_summary.json", "w"), indent=1, default=float)
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets", "manifest")}, indent=1, default=float))
    else: raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
