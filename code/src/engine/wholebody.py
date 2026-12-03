"""S1 WHOLE-BODY TASK-SPACE ARM CONTROL (laundry program stage S1, 2026-10-27). Stock G1H (G1 + Dex3), simulator only.

Why: three families failed on arm control that ignores the body (results/lab/REPORT.md, Stage 2): the pinch's torso moves
during the reach, the hook's handle sits past the arm's reach, the wall push's arm plans pass through the torso and the
joint-space servo cannot hold the hand orientation. This module is one general controller for all of them. It has no task
names and no object names; targets are hand frames in the world.

SOLVE (kinematics + statics, no simulation). Variables: floating base (6), legs (12), waist (3), both arms (14). Each
iteration is a QP on the linearised problem (dense primal-dual interior point, qp_solve):
  min  sum_hands |J_h dq - e_h|^2 + LAM dq'W dq + MU_POST |dq - (q_nom - q)|^2_W + MU_COM |CoP + J dq - CoP_nom|^2
  s.t. both feet: 6D pose unchanged (J_f dq = e_f); joint limits (inset 0.01 rad); trust region STEP;
       self-collision clearance over robot geom pairs: arm/hand geoms vs torso, pelvis, legs, feet, the other arm
       >= CLEAR_SELF (capped at half the nominal-stance distance for structurally close pairs); torso/pelvis vs legs and
       knee vs knee >= CLEAR_TRUNK; non-foot robot geoms above the floor >= CLEAR_FLOOR (hand geoms CLEAR_FLOOR_HAND);
       balance: the static centre of pressure (the CoM projection, shifted by any desired hand wrench) inside the foot
       contact polygon shrunk by COM_MARGIN, and laterally within COM_Y_MAX of the feet centre (both feet loaded);
       trunk envelope: |torso roll| <= TRUNK_ROLL_MAX, torso pitch >= -TRUNK_BACK_MAX;
       manipulability: sigma_min([J_p; W_ROT J_r]) of each targeted arm >= SIGMA_MIN (finite-difference gradient).
  e_h = [p* - p ; W_ROT * rotvec(R* R')] at a point fixed in the hand body (default the palm-face centre).
  Damping weights W make arm motion cheapest, then waist, then legs, so stance changes (crouch, lean) are used only when
  the arm and waist cannot reach. A homotopy moves the target from the current hand pose to the goal in HOMO_STEP steps
  (orientation slerped over the same path); the waypoints are the motion path. Up to three redundancy resolutions are
  tried while infeasible (default, cheap legs, hip hinge).
  Report: residuals, feasibility (pos <= POS_TOL, rot <= ROT_TOL, every constraint met, static joint torques within the
  ratings), and the binding constraints (active limits / clearances / balance edges / trunk envelope / manipulability /
  torque) when it is infeasible.

EXECUTION (run_target). The plant is the laundry robot plant (engine.laundry_world.robot_plant: the G1H as the pinch uses it,
noslip 10, native+multi CCD), fresh per run, at dt 1 ms or 0.5 ms, with the 10 ms first-order lag on every commanded target.
Body: the existing stand controller (balance.BalanceController in stand mode) tracks the solved path: q_stand = the reference
posture, cp_offset = the reference posture's own CoM offset from the feet centre plus the reference CoM velocity / omega,
tilt_ref = its torso tilt, its constrained-Jacobian gains recomputed on the reference posture every 0.1 s of motion, and its
own tuned gains (k_cp 0.534, k_trunk 0.758; the pinch's reach values 0.25 / 0.5 tipped whole-body motions). The held joints
(hip roll, ankle roll, waist roll) track the reference without the controller's roll corrections, as precision_pinch does.
Why this and not a torque-level task-space controller: every joint in these plants is a stiff implicit position servo with
lag, and this stand controller is the one that has held the G1H through every pinch/hook/push rollout at both timesteps; a
new torque-level balance loop would need its own validation. Reference: PCHIP through the waypoints in the path parameter,
minimum-jerk timing set by mean speeds V_JOINT / V_COM (quasi-static).
Hands, in the WORLD frame, every 20 ms: (1) body IK: the arm angles that put the hand on its reference on the body as it
stands (measured base, legs, waist), evaluated with the commanded arm angles (two damped Gauss-Newton steps with a pull toward
the planned arm posture); it removes the body's motion with no servo lag inside the loop (precision_pinch body_ik, made
continuous); (2) sag: a slow integral of the measured hand error once the reference is stationary. Gravity feed-forward on the
arm servos; with a desired wrench, J'F feed-forward and no position correction along the force while in contact (hybrid).
All 14 arm joints are servos at OMEGA_ARM (the J27/pinch arm value) with their stock ratings.
Refusal: an infeasible plan is executed only when its sole defect is a reach residual below REFUSE_POS / REFUSE_ROT;
otherwise the robot does not move and the binding constraints are reported.

GATES (per target, both dt, fresh plants): hand pose error < 5 mm and < 3 deg over the whole 2 s hold window; no contact
between an arm/hand geom and any other robot geom; no fall (no non-foot non-hand floor contact, torso tilt within 0.35 rad of
the plan, CoM height within 0.10 m of the plan); foot travel < 3 cm; pelvis drift < 10 cm from the planned pelvis position
(the raw displacement is reported too: a crouch moves the pelvis on purpose); actuator envelope (overspeed <= 1.10 x rated,
no actuator at its torque limit for >= 5 % of the hold).

HISTORY. prediction.json (09:51) was made with the first solver (no trunk envelope, lateral window, manipulability floor;
COM_MARGIN 0.03). The smoke rollouts (dev seed, 2 per class, results/wholebody/SMOKE_NOTES.md) then added, in order: trunk
roll envelope; reference CoM velocity feed-forward; lateral CoP window; held joints without roll corrections; halved speeds;
body-IK hand loop; PCHIP reference; manipulability floor + null-space pull; tuned stand gains; trunk back-lean envelope +
full-path slerp; CoP centring + COM_MARGIN 0.04; hip-hinge attempt; refusal rule. prediction_v2.json re-predicts with the
frozen solver before the dev battery.

usage: python -m engine.wholebody predict [name] | smoke | dev | sealed | compare_pinch | compare_wall | workspace
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, hashlib, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from scipy.optimize import minimize

OUT = f"{_REPO}/results/wholebody"
G = 9.80665
SIDES = ("right", "left")
# palm-face centre and palm normal in the wrist_yaw_link frame (engine.wall_push PALM_C / PALM_N, from the headcarry geometry)
PALM_C = {"right": np.array([0.085, 0.017, 0.0]), "left": np.array([0.085, -0.017, 0.0])}
PALM_N = {"right": np.array([0.0, 1.0, 0.0]), "left": np.array([0.0, -1.0, 0.0])}
ARM = {s: [f"{s}_shoulder_pitch_joint", f"{s}_shoulder_roll_joint", f"{s}_shoulder_yaw_joint", f"{s}_elbow_joint",
           f"{s}_wrist_roll_joint", f"{s}_wrist_pitch_joint", f"{s}_wrist_yaw_joint"] for s in SIDES}
LEGS = [f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
HAND_BODY = {s: f"{s}_wrist_yaw_link" for s in SIDES}

# ---- solver constants (declared once; nothing per target)
W_ROT = 0.2            # m per rad in the pose error (5 mm ~ 1.4 deg)
LAM = 1e-4             # damping per unit weight
MU_POST = 1e-6         # posture pull toward the nominal stance (tiny: it must not bias the reach)
W_DOF = dict(base=10.0, leg=10.0, waist=3.0, arm=1.0)
STEP = 0.10            # trust region per iteration (rad, m)
CLEAR_SELF = 0.015     # self-collision clearance of arm/hand geoms (m): margin for body sway during execution
CLEAR_TRUNK = 0.003    # torso/pelvis vs legs and knee vs knee: non-penetration margin only
CLEAR_FLOOR = 0.03     # non-foot robot geoms above the floor (m)
CLEAR_FLOOR_HAND = 0.008
INFLUENCE = 0.05       # a pair enters the QP when its distance is within this of its requirement
COM_MARGIN = 0.04      # static CoP inside the foot polygon by this much (reach_posture CM_REQ was 0.03; raised to 0.04 after the smoke:
                       # the stand controller's quasi-static capture-point error in deep postures is ~3 cm, low_1 tipped at 0.03)
MU_COM = 1e-3          # weak pull of the static CoP toward the stance's own offset from the feet centre (acts in the hand task's
                       # null space; hand bias ~ MU_COM x offset ~ 0.05 mm): keeps the CoM centred unless the reach needs it
POS_TOL = 1e-3; ROT_TOL = np.radians(0.5)
HOMO_STEP = 0.03       # homotopy step of the hand target (m); orientation at the same pace, done by half way
TORQUE_UTIL_MAX = 1.0
COM_Y_MAX = 0.04      # both feet loaded: lateral static CoP within +-4 cm of the feet centre (feet 23.7 cm apart; the stand
                       # controller's lateral loop is the held ankle roll). Added 2026-10-27 after the second floor smoke (CoM planned
                       # 11 cm lateral, over one foot; arm met the knee and the trunk roll collapsed).
SIGMA_MIN = 0.008      # manipulability floor: smallest singular value of the targeted arm's [J_p; W_ROT J_r] (7 joints) at the
                       # solution and along the path. Added 2026-10-27 after the smoke: paths at sigma ~0 (arm stretched, wrist
                       # aligned) let 1-2 cm of torso deviation demand ~0.4 rad of arm motion; passing smoke plans had >= 0.0034.
TRUNK_BACK_MAX = 0.10  # torso pitch >= -0.10 rad (no backward lean beyond 6 deg): behind the ankles the support is 5 cm (12 cm in
                       # front) and the stand controller has the least authority there; smoke far_1 planned -0.33 mid-path and tipped back
TRUNK_ROLL_MAX = 0.30  # |torso roll| (rad): the stand controller's lateral authority is small (ankle roll range +-0.26 rad);
                       # added 2026-10-27 after the first floor smoke (an 80 deg sideways lean planned, fell; prediction.json predates it)

# ---- execution constants
LAG = 0.010; OMEGA_ARM = 120.0; CTRL_DT = 0.002
K_CP = 0.534; K_TRUNK = 0.758   # the stand controller's own tuned gains (results/phase14/balance_tuning.json "best"); the pinch's
                                # reach values 0.25 / 0.5 let a slow backward capture-point drift tip the robot during whole-body
                                # motion (smoke 2026-10-27: table_1 and bimanual_0 fell with them, hold < 0.5 mm with these)
K_I = 0.15             # world-frame hand loop: fraction of the damped-LS correction integrated per 20 ms tick
LOOP_EVERY = 10        # control ticks per loop update (20 ms)
CORR_MAX = 0.35        # anti-windup on the arm correction (rad)
LOOP_DAMP = 0.02       # damping of the loop's arm pseudo-inverse
V_JOINT = 0.4; V_COM = 0.05; V_HAND = 0.25   # mean speeds that set the motion duration (rad/s, m/s, m/s); halved 2026-10-27 after
                                              # the far-reach smoke (0.8 / 0.10 tipped backward, capture point behind the heel)
T_PRE = 0.5; T_SETTLE = 1.0; T_HOLD = 2.0
GATE_POS = 0.005; GATE_ROT = np.radians(3.0); GATE_FOOT = 0.03; GATE_PELVIS = 0.10; OVERSPEED_TOL = 1.10; SAT_FRAC = 0.05
FALL_TILT = 0.35; FALL_COMZ = 0.10
REFUSE_POS = 0.02; REFUSE_ROT = np.radians(10.0)   # an infeasible plan is executed only if its sole defect is a reach residual below
                                                   # these; otherwise the robot does not move and the binding constraints are reported
DEBUG_LOOP = False


# ------------------------------------------------------------------------------------------------ small math
def rotvec(Rerr):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rerr).ravel())
    if q[0] < 0: q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12: return np.zeros(3)
    return q[1:]/s*2.0*np.arctan2(s, q[0])


def rot_angle(Ra, Rb):
    return float(np.linalg.norm(rotvec(Ra @ Rb.T)))


def axis_angle(axis, ang):
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), float(ang)); R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def slerp_R(R0, R1, s):
    return expm_rv(s*rotvec(R1 @ R0.T)) @ R0


def expm_rv(v):
    a = float(np.linalg.norm(v))
    return np.eye(3) if a < 1e-12 else axis_angle(v/a, a)


def hand_R(side, normal, finger):
    """World orientation of the hand body with the palm normal along `normal` and the fingers (local +x) along `finger`
    (made orthogonal to the normal)."""
    n = np.asarray(normal, float); n /= np.linalg.norm(n); f = np.asarray(finger, float); f = f - n*(f @ n); f /= np.linalg.norm(f)
    y = n if PALM_N[side][1] > 0 else -n
    return np.stack([f, y, np.cross(f, y)], 1)


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k/n; den = 1 + z*z/n; c = (p + z*z/(2*n))/den; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


# ------------------------------------------------------------------------------------------------ kinematic model
class Kin:
    """Index sets, collision pairs and their required clearances for one compiled model (robot + optional static world)."""
    def __init__(self, m, q_nom):
        self.m = m; self.q_nom = np.array(q_nom, float)
        J = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n); B = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.jdof = lambda n: int(m.jnt_dofadr[J(n)]); self.jq = lambda n: int(m.jnt_qposadr[J(n)])
        self.arm_dof = {s: [self.jdof(n) for n in ARM[s]] for s in SIDES}; self.arm_q = {s: [self.jq(n) for n in ARM[s]] for s in SIDES}
        self.leg_dof = [self.jdof(n) for n in LEGS]; self.waist_dof = [self.jdof(n) for n in WAIST]
        self.hand_body = {s: B(HAND_BODY[s]) for s in SIDES}
        self.pelvis = B("pelvis"); self.torso = B("torso_link")
        self.foot_sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("left_foot", "right_foot")]
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        root = int(m.body_rootid[self.pelvis])
        self.robot_bodies = {b for b in range(m.nbody) if int(m.body_rootid[b]) == root}
        coll = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g]) and int(m.geom_bodyid[g]) in self.robot_bodies]
        bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        def chain(b):
            out = []
            while b > 0: out.append(b); b = int(m.body_parentid[b])
            return out
        self.bname = bname
        arm_root = {s: B(f"{s}_shoulder_roll_link") for s in SIDES}
        self.arm_bodies = {s: {b for b in self.robot_bodies if arm_root[s] in chain(b)} for s in SIDES}
        hand_root = {s: B(f"{s}_wrist_yaw_link") for s in SIDES}
        self.hand_bodies = {s: {b for b in self.robot_bodies if hand_root[s] in chain(b)} for s in SIDES}
        foot_b = {B("left_ankle_roll_link"), B("right_ankle_roll_link")}
        self.foot_geoms = [g for g in coll if int(m.geom_bodyid[g]) in foot_b]
        self.arm_geoms = {s: [g for g in coll if int(m.geom_bodyid[g]) in self.arm_bodies[s]] for s in SIDES}
        self.hand_geoms = {s: [g for g in coll if int(m.geom_bodyid[g]) in self.hand_bodies[s]] for s in SIDES}
        arm_all = set(self.arm_geoms["right"]) | set(self.arm_geoms["left"])
        trunk = [g for g in coll if int(m.geom_bodyid[g]) in (self.pelvis, self.torso)]
        legs_b = {b for b in self.robot_bodies if any(bname(b).startswith(f"{s}_{p}") for s in ("left", "right") for p in ("hip", "knee", "ankle"))}
        legs = [g for g in coll if int(m.geom_bodyid[g]) in legs_b]
        sh_pitch = {s: [g for g in coll if int(m.geom_bodyid[g]) == B(f"{s}_shoulder_pitch_link")] for s in SIDES}
        pairs = []; self.n_arm_pairs = 0
        for s in SIDES:
            o = "left" if s == "right" else "right"
            for ga in self.arm_geoms[s]:
                for gb in trunk + legs + sh_pitch[o]: pairs.append((ga, gb))
        for ga in self.arm_geoms["right"]:
            for gb in self.arm_geoms["left"]: pairs.append((ga, gb))
        self.n_arm_pairs = len(pairs)
        knee_hip = [g for g in legs if any(k in bname(int(m.geom_bodyid[g])) for k in ("knee", "hip_yaw", "hip_roll"))]
        for ga in trunk:
            for gb in knee_hip:
                if int(m.geom_bodyid[gb]) != int(m.body_parentid[int(m.geom_bodyid[ga])]) and int(m.geom_bodyid[ga]) != int(m.body_parentid[int(m.geom_bodyid[gb])]):
                    pairs.append((ga, gb))
        kl = [g for g in legs if bname(int(m.geom_bodyid[g])) == "left_knee_link"]; kr = [g for g in legs if bname(int(m.geom_bodyid[g])) == "right_knee_link"]
        pairs += [(a, b) for a in kl for b in kr]
        # required clearance per pair: CLEAR_SELF, capped at half the nominal-stance distance for structurally close pairs
        d0 = mujoco.MjData(m); d0.qpos[:] = self.q_nom; mujoco.mj_forward(m, d0); ft = np.zeros(6)
        self.pairs = []
        for i, (ga, gb) in enumerate(pairs):
            dn = float(mujoco.mj_geomDistance(m, d0, ga, gb, 1.0, ft))
            self.pairs.append((ga, gb, min(CLEAR_SELF if i < self.n_arm_pairs else CLEAR_TRUNK, 0.5*max(dn, 0.0))))
        self.floor_geoms = []
        for g in coll:
            if g in self.foot_geoms: continue
            dn = float(mujoco.mj_geomDistance(m, d0, self.floor, g, 1.0, ft))
            req = CLEAR_FLOOR_HAND if (g in self.hand_geoms["right"] or g in self.hand_geoms["left"]) else CLEAR_FLOOR
            self.floor_geoms.append((g, min(req, 0.5*max(dn, 0.0))))
        self.arm_geom_set = arm_all
        self.robot_geom_set = set(coll)
        lo = np.full(m.nv, -np.inf); hi = np.full(m.nv, np.inf); names = [""]*m.nv
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]:
                lo[m.jnt_dofadr[j]] = m.jnt_range[j][0] + 0.01; hi[m.jnt_dofadr[j]] = m.jnt_range[j][1] - 0.01
            names_j = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            for k in range({0: 6, 1: 3, 2: 1, 3: 1}[int(m.jnt_type[j])]): names[m.jnt_dofadr[j] + k] = names_j
        self.lo, self.hi, self.dof_name = lo, hi, names
        self.rating = np.zeros(m.nv)
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE: self.rating[m.jnt_dofadr[j]] = float(m.jnt_actfrcrange[j][1]) if m.jnt_actfrclimited[j] else np.inf
        Jc0 = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d0, Jc0, self.pelvis)
        self.cop_nom = d0.subtree_com[self.pelvis][:2] - 0.5*(d0.site_xpos[self.foot_sites[0]][:2] + d0.site_xpos[self.foot_sites[1]][:2])
        self.dof_w = np.zeros(m.nv)
        for i in range(6): self.dof_w[i] = W_DOF["base"]
        for i in self.leg_dof: self.dof_w[i] = W_DOF["leg"]
        for i in self.waist_dof: self.dof_w[i] = W_DOF["waist"]
        for s in SIDES:
            for i in self.arm_dof[s]: self.dof_w[i] = W_DOF["arm"]

    def dofs(self, mode, sides):
        if mode == "wholebody": return np.array(list(range(6)) + self.leg_dof + self.waist_dof + self.arm_dof["right"] + self.arm_dof["left"])
        if mode == "upper": return np.array(self.waist_dof + self.arm_dof["right"] + self.arm_dof["left"])
        if mode == "armonly": return np.array(sum((self.arm_dof[s] for s in sides), []))
        raise ValueError(mode)


def hand_pose(kin, d, side, point):
    b = kin.hand_body[side]; R = d.xmat[b].reshape(3, 3).copy(); return d.xpos[b] + R @ point, R


def support_polygon(kin, d):
    """Half-planes (A x <= b, |A rows| = 1) of the convex hull of the foot contact geoms' ground points."""
    from scipy.spatial import ConvexHull
    P = np.array([d.geom_xpos[g][:2] for g in kin.foot_geoms if kin.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and kin.m.geom_size[g][0] < 0.02])
    if len(P) < 3: P = np.array([d.geom_xpos[g][:2] for g in kin.foot_geoms])
    h = ConvexHull(P); A = h.equations[:, :2]; b = -h.equations[:, 2]
    nrm = np.linalg.norm(A, axis=1); return A/nrm[:, None], b/nrm, P[h.vertices]


def cop_and_jac(kin, d, wrenches, mass):
    """Static centre of pressure (xy) and its Jacobian (2 x nv) with hand forces f (force the hand applies to the world, so the
    world pushes back with -f) at the hand points. wrenches: list of (side, point_world, f_applied)."""
    m = kin.m; Jc = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, d, Jc, kin.pelvis); c = d.subtree_com[kin.pelvis].copy()
    if not wrenches: return c[:2].copy(), Jc[:2].copy(), c
    Mg = mass*G; num_x = Mg*c[0]; num_y = Mg*c[1]; Jx = Mg*Jc[0].copy(); Jy = Mg*Jc[1].copy(); Rz = Mg
    for side, p, fa in wrenches:
        f = -np.asarray(fa, float)          # force on the robot
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, p, kin.hand_body[side])
        num_x += p[2]*f[0] - p[0]*f[2]; num_y += -p[1]*f[2] + p[2]*f[1]; Rz -= f[2]
        Jx += f[0]*jp[2] - f[2]*jp[0]; Jy += -f[2]*jp[1] + f[1]*jp[2]
    return np.array([num_x/Rz, num_y/Rz]), np.vstack([Jx/Rz, Jy/Rz]), c


def static_torques(kin, d, wrenches):
    """Joint torques holding the posture still with both feet loaded (minimum-norm split of the foot wrenches) and the hand
    forces applied. Returns tau (nv) and utilisation |tau|/rating per hinge dof."""
    m = kin.m; dd = mujoco.MjData(m); dd.qpos[:] = d.qpos; dd.qvel[:] = 0; mujoco.mj_forward(m, dd)
    g = dd.qfrc_bias.copy(); ext = np.zeros(m.nv)
    for side, p, fa in wrenches:
        jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, dd, jp, None, p, kin.hand_body[side]); ext += jp.T @ (-np.asarray(fa, float))
    Jc = []
    for sid in kin.foot_sites:
        a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dd, a, r, sid); Jc += [a, r]
    Jc = np.vstack(Jc)
    lam = np.linalg.lstsq(Jc[:, :6].T, (g - ext)[:6], rcond=None)[0]
    tau = g - ext - Jc.T @ lam; tau[:6] = 0.0
    util = np.where(np.isfinite(kin.rating) & (kin.rating > 0), np.abs(tau)/np.where(kin.rating > 0, kin.rating, 1.0), 0.0)
    return tau, util


# ------------------------------------------------------------------------------------------------ the QP iteration
def qp_solve(H, g, Ae, be, Ai, bi, lo, hi, iters=60, tol=1e-10):
    """min 0.5 x'Hx + g'x  s.t. Ae x = be, Ai x >= bi, lo <= x <= hi. Dense primal-dual interior point (Mehrotra
    predictor-corrector). Returns (x, converged). If the constraints are incompatible it does not converge; the caller
    then repairs."""
    n = len(g); A = [np.eye(n), -np.eye(n)]; b = [lo, -hi]
    if Ai is not None and len(Ai): A.append(Ai); b.append(bi)
    A = np.vstack(A); b = np.concatenate(b); mi = len(b)
    E = Ae if (Ae is not None and len(Ae)) else np.zeros((0, n)); e = be if (Ae is not None and len(Ae)) else np.zeros(0); me = len(e)
    x = np.zeros(n); y = np.zeros(me); s = np.maximum(A @ x - b, 1.0); z = np.ones(mi)
    ok = False
    for _ in range(iters):
        rd = H @ x + g - E.T @ y - A.T @ z; re = E @ x - e; ri = A @ x - s - b; mu = float(s @ z)/mi
        if max(np.max(np.abs(rd)), np.max(np.abs(re)) if me else 0.0, np.max(np.abs(ri))) < tol and mu < tol: ok = True; break
        D = z/s; K = H + A.T @ (D[:, None]*A)
        KKT = np.block([[K, -E.T], [E, np.zeros((me, me))]]) if me else K
        def step(rc):
            rhs1 = -rd + A.T @ ((rc - z*ri)/s)
            sol = np.linalg.solve(KKT, np.concatenate([rhs1, -re]) if me else rhs1)
            dx = sol[:n]; dy = sol[n:]; ds = A @ dx + ri; dz = (rc - z*ds)/s
            return dx, dy, ds, dz
        def alpha(v, dv):
            neg = dv < 0
            return min(1.0, float(np.min(-v[neg]/dv[neg]))) if np.any(neg) else 1.0
        try:
            dxa, dya, dsa, dza = step(-s*z)
            aa = min(alpha(s, dsa), alpha(z, dza)); mu_aff = float((s + aa*dsa) @ (z + aa*dza))/mi; sig = (mu_aff/max(mu, 1e-300))**3
            dx, dy, ds, dz = step(-s*z + sig*mu - dsa*dza)
        except np.linalg.LinAlgError:
            break
        a = 0.99*min(alpha(s, ds), alpha(z, dz))
        x += a*dx; y += a*dy; s += a*ds; z += a*dz
        s = np.maximum(s, 1e-14); z = np.maximum(z, 1e-14)
    if not ok:
        rd = H @ x + g - E.T @ y - A.T @ z; re = E @ x - e if me else np.zeros(1)
        ok = bool(np.max(np.abs(A @ x - b).clip(max=0)) < 1e-7 and (np.max(np.abs(re)) < 1e-7) and np.max(np.abs(rd)) < 1e-6)
    return np.clip(x, lo, hi), ok


def _pair_rows(kin, d, dofs, pairs, ft):
    m = kin.m; rows = []; jp1 = np.zeros((3, m.nv)); jp2 = np.zeros((3, m.nv)); stat = []
    for (ga, gb, req) in pairs:
        dist = float(mujoco.mj_geomDistance(m, d, ga, gb, req + INFLUENCE, ft))
        stat.append(dist - req)
        if dist >= req + INFLUENCE: continue
        p1 = ft[:3].copy(); p2 = ft[3:].copy(); v = p2 - p1; nv_ = np.linalg.norm(v)
        if nv_ < 1e-9: continue
        n = v/nv_ if dist >= 0 else -v/nv_
        if ga == kin.floor: jp1[:] = 0
        else: mujoco.mj_jac(m, d, jp1, None, p1, int(m.geom_bodyid[ga]))
        mujoco.mj_jac(m, d, jp2, None, p2, int(m.geom_bodyid[gb]))
        rows.append((n @ (jp2 - jp1)[:, dofs], req - dist, (ga, gb)))
    return rows, stat


def _qp_iter(kin, d, tasks, dofs, mode, foot_ref, mass, opts, ft):
    m = kin.m; n = len(dofs); mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    w = kin.dof_w[dofs]; H = np.diag(LAM*w + MU_POST*w); g = np.zeros(n)
    # posture pull (hinge dofs only)
    dqn = np.zeros(m.nv); mujoco.mj_differentiatePos(m, dqn, 1.0, d.qpos, kin.q_nom); dqn[:6] = 0
    g -= MU_POST*w*dqn[dofs]
    errs = []
    for t in tasks:
        p, R = hand_pose(kin, d, t["side"], t["point"]); ep = t["pos"] - p; er = rotvec(t["R"] @ R.T)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, p, kin.hand_body[t["side"]])
        Jt = np.vstack([jp[:, dofs], W_ROT*jr[:, dofs]]); et = np.concatenate([ep, W_ROT*er])
        H += Jt.T @ Jt; g -= Jt.T @ et; errs.append((float(np.linalg.norm(ep)), float(np.linalg.norm(er))))
    Aeq = []; beq = []; Ain = []; bin_ = []; active = {}
    if mode == "wholebody":
        for sid, (p0, R0) in zip(kin.foot_sites, foot_ref):
            a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, a, r, sid)
            Aeq += [a[:, dofs], r[:, dofs]]; beq += [p0 - d.site_xpos[sid], rotvec(R0 @ d.site_xmat[sid].reshape(3, 3).T)]
    if opts.get("collision", True) and mode != "armonly":
        rows, _ = _pair_rows(kin, d, dofs, kin.pairs, ft)
        rows_f, _ = _pair_rows(kin, d, dofs, [(kin.floor, g_, r_) for g_, r_ in kin.floor_geoms], ft)
        for a, b, key in rows + rows_f: Ain.append(a); bin_.append(b)
    if opts.get("manip", True):
        for t in tasks:
            sg, gr = _sigma_grad(kin, d, t["side"], t["point"])
            if sg < SIGMA_MIN + 0.01:
                row = np.zeros(n); idx = {dof: i for i, dof in enumerate(dofs)}
                for k_, dof in enumerate(kin.arm_dof[t["side"]]):
                    if dof in idx: row[idx[dof]] = gr[k_]
                Ain.append(row); bin_.append(SIGMA_MIN - sg)
    if mode != "armonly" and opts.get("balance", True) and kin.cop_nom is not None:
        wr0 = [(t["side"], hand_pose(kin, d, t["side"], t["point"])[0], t["wrench"]) for t in tasks if t.get("wrench") is not None]
        cop0, Jcop0, _ = cop_and_jac(kin, d, wr0, mass)
        fc = 0.5*(d.site_xpos[kin.foot_sites[0]][:2] + d.site_xpos[kin.foot_sites[1]][:2])
        ec = (fc + kin.cop_nom) - cop0; Jc_ = Jcop0[:, dofs]
        H += MU_COM*(Jc_.T @ Jc_); g -= MU_COM*(Jc_.T @ ec)
    if mode != "armonly" and opts.get("balance", True):
        z = d.xmat[kin.torso].reshape(3, 3)[:, 2]; jr_t = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, None, jr_t, kin.torso)
        W_ = jr_t[:, dofs]; dz1 = W_[2]*z[0] - W_[0]*z[2]; dz2 = W_[0]*z[1] - W_[1]*z[0]
        roll = -np.arctan2(z[1], z[2]); droll = -(z[2]*dz1 - z[1]*dz2)/(z[1]**2 + z[2]**2)
        Ain.append(droll); bin_.append(-TRUNK_ROLL_MAX - roll); Ain.append(-droll); bin_.append(roll - TRUNK_ROLL_MAX)
        dz0 = W_[1]*z[2] - W_[2]*z[1]; pitch = np.arctan2(z[0], z[2]); dpitch = (z[2]*dz0 - z[0]*dz2)/(z[0]**2 + z[2]**2)
        Ain.append(dpitch); bin_.append(-TRUNK_BACK_MAX - pitch)
        A, b, _ = support_polygon(kin, d)
        wr = [(t["side"], hand_pose(kin, d, t["side"], t["point"])[0], t["wrench"]) for t in tasks if t.get("wrench") is not None]
        cop, Jcop, _ = cop_and_jac(kin, d, wr, mass)
        for k in range(len(b)):   # A cop + A Jcop dq <= b - margin  ->  -A Jcop dq >= A cop - b + margin
            Ain.append(-(A[k] @ Jcop[:, dofs])); bin_.append(float(A[k] @ cop - b[k] + COM_MARGIN))
        yc = 0.5*(d.site_xpos[kin.foot_sites[0]][1] + d.site_xpos[kin.foot_sites[1]][1])
        Ain.append(-Jcop[1, dofs]); bin_.append(float(cop[1] - yc - COM_Y_MAX))      # cop_y + dy <= yc + max
        Ain.append(Jcop[1, dofs]); bin_.append(float(yc - COM_Y_MAX - cop[1]))       # cop_y + dy >= yc - max
    q = d.qpos; lo = np.full(n, -STEP); hi = np.full(n, STEP)
    for i, dof in enumerate(dofs):
        if np.isfinite(kin.lo[dof]):
            jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.dof_jntid[dof])); qa = int(m.jnt_qposadr[int(m.dof_jntid[dof])])
            lo[i] = max(-STEP, min(0.0, kin.lo[dof] - q[qa])); hi[i] = min(STEP, max(0.0, kin.hi[dof] - q[qa]))
    dq, ok = qp_solve(H, g, np.vstack(Aeq) if Aeq else None, np.concatenate(beq) if Aeq else None,
                      np.vstack(Ain) if Ain else None, np.array(bin_) if Ain else None, lo, hi)
    x0 = np.zeros(n)
    if not ok and Ain:   # linearised constraints incompatible (deep violation): take the step that best repairs them
        Ai = np.vstack(Ain); bi = np.array(bin_); viol = bi > 0
        if Aeq: Ae = np.vstack(Aeq); be = np.concatenate(beq); M_ = np.vstack([Ae, Ai[viol]]); r_ = np.concatenate([be, bi[viol]])
        else: M_ = Ai[viol]; r_ = bi[viol]
        dq = np.clip(np.linalg.lstsq(M_, r_, rcond=None)[0], lo, hi) if len(r_) else dq
    full = np.zeros(m.nv); full[dofs] = dq
    mujoco.mj_integratePos(m, d.qpos, full, 1.0)
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]:
            qa = m.jnt_qposadr[j]; d.qpos[qa] = np.clip(d.qpos[qa], m.jnt_range[j][0], m.jnt_range[j][1])
    return dq, errs, ok


def arm_sigma(kin, d, side, point):
    m = kin.m; p, R = hand_pose(kin, d, side, point); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jp, jr, p, kin.hand_body[side]); ad = kin.arm_dof[side]
    return float(np.linalg.svd(np.vstack([jp[:, ad], W_ROT*jr[:, ad]]), compute_uv=False)[-1])


_SCR = {}
def _sigma_grad(kin, d, side, point, h=1e-4):
    """sigma_min of the arm Jacobian and its gradient over the 7 arm joints (central differences; it depends on the arm
    joints only: a rigid rotation of the body leaves the singular values unchanged)."""
    m = kin.m; dd = _SCR.get(id(m))
    if dd is None: dd = _SCR[id(m)] = mujoco.MjData(m)
    dd.qpos[:] = d.qpos; mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd); s0 = arm_sigma(kin, dd, side, point); g = np.zeros(7)
    for k, qa in enumerate(kin.arm_q[side]):
        vals = []
        for sgn in (1, -1):
            dd.qpos[:] = d.qpos; dd.qpos[qa] += sgn*h; mujoco.mj_kinematics(m, dd); mujoco.mj_comPos(m, dd); vals.append(arm_sigma(kin, dd, side, point))
        g[k] = (vals[0] - vals[1])/(2*h)
    return s0, g


def _norm_tasks(targets):
    out = []
    for t in targets:
        side = t["side"]; R = np.asarray(t["R"], float) if "R" in t else hand_R(side, t["normal"], t["finger"])
        out.append(dict(side=side, pos=np.asarray(t["pos"], float), R=R, point=np.asarray(t.get("point", PALM_C[side]), float),
                        wrench=None if t.get("wrench") is None else np.asarray(t["wrench"], float)))
    return out


def evaluate(kin, d, tasks, mode="wholebody", mass=None, opts=None):
    """Residuals, constraint status, torque utilisation and binding constraints at the posture in d."""
    m = kin.m; opts = opts or {}; mujoco.mj_forward(m, d); ft = np.zeros(6)
    res = []
    for t in tasks:
        p, R = hand_pose(kin, d, t["side"], t["point"]); res.append((float(np.linalg.norm(t["pos"] - p)), rot_angle(t["R"], R)))
    _, st = _pair_rows(kin, d, np.arange(m.nv), kin.pairs, ft)
    _, sf = _pair_rows(kin, d, np.arange(m.nv), [(kin.floor, g_, r_) for g_, r_ in kin.floor_geoms], ft)
    A, b, poly = support_polygon(kin, d)
    wr = [(t["side"], hand_pose(kin, d, t["side"], t["point"])[0], t["wrench"]) for t in tasks if t.get("wrench") is not None]
    cop, _, com = cop_and_jac(kin, d, wr, mass or 1.0)
    com_margin = float(np.min(b - A @ cop))
    com_y_off = float(cop[1] - 0.5*(d.site_xpos[kin.foot_sites[0]][1] + d.site_xpos[kin.foot_sites[1]][1]))
    tau, util = static_torques(kin, d, wr)
    binding = []
    dofs = kin.dofs(mode, [t["side"] for t in tasks])
    for dof in dofs:
        if dof < 6 or not np.isfinite(kin.lo[dof]): continue
        qa = int(m.jnt_qposadr[int(m.dof_jntid[dof])])
        if d.qpos[qa] <= kin.lo[dof] + 0.02 or d.qpos[qa] >= kin.hi[dof] - 0.02: binding.append("limit:" + kin.dof_name[dof])
    chk = mode != "armonly"
    viol_self = [(kin.pairs[i], s) for i, s in enumerate(st) if s < 0.002]
    for (ga, gb, req), s in viol_self:
        binding.append(f"clear:{kin.bname(int(m.geom_bodyid[ga]))}|{kin.bname(int(m.geom_bodyid[gb]))}")
    for (g_, req), s in zip(kin.floor_geoms, sf):
        if s < 0.002: binding.append(f"floor:{kin.bname(int(m.geom_bodyid[g_]))}")
    sig = [arm_sigma(kin, d, t["side"], t["point"]) for t in tasks]
    for t, sg in zip(tasks, sig):
        if sg < SIGMA_MIN + 0.0005: binding.append(f"manip:{t['side']}")
    if com_margin < COM_MARGIN + 0.002: binding.append("balance")
    if mode != "armonly" and abs(com_y_off) > COM_Y_MAX - 0.002: binding.append("balance_lateral")
    zt = d.xmat[kin.torso].reshape(3, 3)[:, 2]; trunk_roll = float(-np.arctan2(zt[1], zt[2])); trunk_pitch = float(np.arctan2(zt[0], zt[2]))
    if mode != "armonly" and trunk_pitch < -TRUNK_BACK_MAX + 0.005: binding.append("trunk_back")
    if mode != "armonly" and abs(trunk_roll) > TRUNK_ROLL_MAX - 0.005: binding.append("trunk_roll")
    for dof in np.where(util > 0.95*TORQUE_UTIL_MAX)[0]: binding.append("torque:" + kin.dof_name[dof])
    min_self = float(min(st)) if st else 1.0; min_floor = float(min(sf)) if sf else 1.0
    reach_ok = all(e[0] <= POS_TOL and e[1] <= ROT_TOL for e in res)
    manip_ok = (not opts.get("manip", True)) or min(sig) >= SIGMA_MIN - 0.0005
    cons_ok = manip_ok and ((not chk) or (min_self >= -0.001 and min_floor >= -0.001 and com_margin >= COM_MARGIN - 0.002 and abs(trunk_roll) <= TRUNK_ROLL_MAX + 0.005 and trunk_pitch >= -TRUNK_BACK_MAX - 0.005 and abs(com_y_off) <= COM_Y_MAX + 0.002))
    torque_ok = float(np.max(util)) <= TORQUE_UTIL_MAX
    feasible = bool(reach_ok and cons_ok and torque_ok)
    return dict(residual_pos=[e[0] for e in res], residual_rot=[e[1] for e in res], feasible=feasible, reach_ok=reach_ok,
                cons_ok=bool(cons_ok), torque_ok=bool(torque_ok), min_self_clear_excess=min_self, min_floor_clear_excess=min_floor,
                com_margin=com_margin, cop=cop.tolist(), com=com.tolist(), torque_util_max=float(np.max(util)),
                torque_util_joint=kin.dof_name[int(np.argmax(util))], trunk_roll=trunk_roll, trunk_pitch=trunk_pitch, com_y_off=com_y_off, sigma_min=min(sig), binding=sorted(set(binding)))


def solve(model, data, targets, kin=None, mode="wholebody", homotopy=True, q_nom=None, opts=None, max_iter=150, record_path=True):
    """Whole-body posture for one or two hand targets from the posture in `data` (not modified).
    targets: list of dict(side, pos, R | (normal, finger), point=palm centre, wrench=None [force the hand applies, world]).
    Returns dict(q=final qpos, path=[qpos...] (homotopy waypoints, first = start), residuals, feasible, binding, ...).
    Up to three attempts while infeasible, each a different redundancy resolution (damping profile): the default (arms
    cheapest, legs dearest), legs as cheap as arms (stance changes early), hip hinge (knees dear, hip pitch and waist cheap);
    the first feasible one, else the lowest residual, is returned (attempt recorded)."""
    kin = kin or Kin(model, data.qpos if q_nom is None else q_nom)
    a = _solve1(model, data, targets, kin, mode, homotopy, opts, max_iter, record_path, None); a["attempt"] = 1
    if a["feasible"] or mode != "wholebody": return a
    w0 = kin.dof_w.copy(); tries = [a]; total = a["solve_s"]
    knees = [kin.jdof(n) for n in ("left_knee_joint", "right_knee_joint")]; hips = [kin.jdof(n) for n in ("left_hip_pitch_joint", "right_hip_pitch_joint")]
    for k, prof in enumerate(("cheap_legs", "hip_hinge"), start=2):
        try:
            if prof == "cheap_legs":     # legs and waist as cheap as the arms: a homotopy that changes stance early
                kin.dof_w[:6] = W_DOF["arm"]; kin.dof_w[kin.leg_dof] = W_DOF["arm"]; kin.dof_w[kin.waist_dof] = W_DOF["arm"]
            else:                        # hip hinge: knees dear, hip pitch and waist cheap (stoop instead of squat)
                kin.dof_w[knees] = 10*W_DOF["leg"]; kin.dof_w[hips] = W_DOF["arm"]; kin.dof_w[kin.waist_dof] = W_DOF["arm"]
            b = _solve1(model, data, targets, kin, mode, homotopy, opts, max_iter, record_path, None); b["attempt"] = k
        finally:
            kin.dof_w[:] = w0
        tries.append(b); total += b["solve_s"]
        if b["feasible"]: break
    key = lambda r: (not r["feasible"], max(r["residual_pos"]) + W_ROT*max(r["residual_rot"]))
    best = min(tries, key=key); best["solve_s"] = round(total, 3); return best


def _solve1(model, data, targets, kin, mode, homotopy, opts, max_iter, record_path, _unused):
    m = model; opts = dict(opts or {}); t0 = time.time()
    if mode == "armonly": opts.setdefault("collision", False); opts["balance"] = False; opts.setdefault("manip", False)
    tasks = _norm_tasks(targets); sides = [t["side"] for t in tasks]
    d = mujoco.MjData(m); d.qpos[:] = data.qpos; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    mass = float(sum(m.body_mass[b] for b in kin.robot_bodies))
    foot_ref = [(d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()) for s in kin.foot_sites]
    dofs = kin.dofs(mode, sides); ft = np.zeros(6)
    start = [hand_pose(kin, d, t["side"], t["point"]) for t in tasks]
    dist = max(float(np.linalg.norm(t["pos"] - s[0])) for t, s in zip(tasks, start))
    ang = max(rot_angle(t["R"], s[1]) for t, s in zip(tasks, start))
    N = int(np.clip(np.ceil(max(dist/HOMO_STEP, ang/np.radians(10.0)*0.5)), 1, 40)) if homotopy else 1
    path = [d.qpos.copy()]; s_list = [0.0]; n_fail = 0; it_total = 0
    for k in range(1, N + 1):
        s = k/N; so = s
        sub = [dict(t, pos=s0[0] + s*(t["pos"] - s0[0]), R=slerp_R(s0[1], t["R"], so)) for t, s0 in zip(tasks, start)]
        iters = max_iter if k == N else 8
        for it in range(iters):
            dq, errs, ok = _qp_iter(kin, d, sub, dofs, mode, foot_ref, mass, opts, ft); it_total += 1; n_fail += (not ok)
            if np.max(np.abs(dq)) < 1e-6: break
        if record_path: path.append(d.qpos.copy()); s_list.append(s)
    ev = evaluate(kin, d, tasks, mode, mass, opts)
    out = dict(q=d.qpos.copy(), path=path, s=s_list, iters=it_total, qp_fail=n_fail, solve_s=round(time.time() - t0, 3), mode=mode, **ev)
    return out


# ------------------------------------------------------------------------------------------------ plant
def _plant(dt, scene=None):
    """Fresh settled laundry robot plant (no table) at dt; scene may add a static wall {'wall_x': x_face} (massless box)."""
    from engine import laundry_world as LW
    import branch_i as BI
    S = LW.robot_plant(dt, with_table=False)
    if scene and scene.get("wall_x") is not None:
        x = float(scene["wall_x"]); hx = 0.05
        wall = (f'<body name="wall" pos="{x + hx} 0 0.75"><geom name="wall_face" type="box" size="{hx} 1.0 0.75" mass="0" '
                f'rgba="0.7 0.7 0.75 1" solref="0.004 1" solimp="0.99 0.999 0.001 0.5 2"/></body>')
        mc, S_c, rep = LW.transplant(S, wall)
        S_c["xml"] = S["xml"]; S = S_c
    return S


def _servo_setup(S, ctl, kin):
    """Driven actuators: implicit servos (legs/waist at the stand stiffness, arms at OMEGA_ARM); the 14 arm joints all at
    OMEGA_ARM with their stock ratings (the left distal joints are held joints in the G1H plant; same arm rule here)."""
    import branch_i as BI
    m = S["m"]; J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = {s: [aid_of[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ARM[s]] for s in SIDES}
    arm_set = set(arm_a["right"]) | set(arm_a["left"])
    ieff_of = lambda dof: 1.0/float(S["Minv_key"][dof, dof])
    for i, a in enumerate(J["aid"]):
        a = int(a); om = OMEGA_ARM if a in arm_set else ctl.p["stiff"]; ie = ieff_of(int(J["dof"][i])); kp = om*om*ie
        BI._as_servo(m, a, kp, 2.0*np.sqrt(kp*ie), float(J["tau"][i]))
    held_tau = {h[0]: h[3] for h in S["held"]}
    for a in arm_set:
        if a in set(int(x) for x in J["aid"]): continue
        dof = int(m.jnt_dofadr[int(m.actuator_trnid[a][0])]); ie = ieff_of(dof); kp = OMEGA_ARM**2*ie
        BI._as_servo(m, a, kp, 2.0*np.sqrt(kp*ie), float(held_tau[a]))
    return arm_a


def _regain(ctl, q_ref):
    import balance as B_
    maps = B_.constrained_maps(ctl.m, q_ref, ctl.feet)
    ctl.g_ap = 1.0/sum(maps[j]["com"][0] for j in ctl.j["ap"]); ctl.g_ar = 1.0/sum(maps[j]["com"][1] for j in ctl.j["ar"])
    ctl.g_hp = 1.0/sum(maps[j]["trunk"][0] for j in ctl.j["hp"]); ctl.g_hr = 1.0/sum(maps[j]["trunk"][1] for j in ctl.j["hr"])


def _tilt(d, body):
    R = d.xmat[body].reshape(3, 3); z = R[:, 2]
    return np.array([np.arctan2(z[0], z[2]), -np.arctan2(z[1], z[2])])


def _ref_info(m, kin, ctl_feet, q):
    import balance as B_
    dk = mujoco.MjData(m); dk.qpos[:] = q; mujoco.mj_forward(m, dk)
    feet = 0.5*(B_.foot_xy(dk, ctl_feet[0]) + B_.foot_xy(dk, ctl_feet[1]))
    return dict(cp_off=dk.subtree_com[0][:2] - feet, tilt=_tilt(dk, kin.torso), com_z=float(dk.subtree_com[kin.pelvis][2]),
                pelvis=dk.xpos[kin.pelvis].copy())


def plan_times(m, kin, sol):
    """Motion duration from the path: mean joint speed V_JOINT, CoM speed V_COM, hand speed V_HAND (min-jerk peak = 1.875 x mean)."""
    P = np.array(sol["path"]); hinge = [m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    dq = np.abs(np.diff(P[:, hinge], axis=0)).sum(0).max() if len(P) > 1 else 0.0
    dk = mujoco.MjData(m); coms = []
    for q in (P[0], P[-1]):
        dk.qpos[:] = q; mujoco.mj_forward(m, dk); coms.append(dk.subtree_com[kin.pelvis].copy())
    dc = float(np.linalg.norm(coms[1] - coms[0]))
    return float(np.clip(max(dq/V_JOINT, dc/V_COM, 0.0), 1.0, 8.0))


def _contact_force_hand(m, d, kin, side):
    f = np.zeros(3); fv = np.zeros(6); hs = set(kin.hand_geoms[side])
    for ci in range(d.ncon):
        c = d.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in hs and g2 not in kin.robot_geom_set) or (g2 in hs and g1 not in kin.robot_geom_set):
            mujoco.mj_contactForce(m, d, ci, fv); fw = c.frame.reshape(3, 3).T @ fv[:3]
            f += fw if g2 in hs else -fw          # force on the hand
    return f


def run_target(target, dt, seed=0, mode="wholebody", record=False, verbose=False, sol=None):
    """One target on a fresh plant at dt. mode: 'wholebody' (this controller), 'armonly' (the old way: arm IK on the settled
    stance, joint-space servo, no body, no collision term, no world loop, no feed-forward). Returns a flat dict."""
    import branch_i as BI, balance as B_
    from engine import core
    tw = time.time()
    S = _plant(dt, target.get("scene")); m = S["m"]; dt = m.opt.timestep
    d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.qpos[0] += 1e-9*(1 + int(seed)); mujoco.mj_forward(m, d)
    kin = Kin(m, S["q_settled"]); tasks = _norm_tasks(target["hands"]); sides = [t["side"] for t in tasks]
    t_s = time.time()
    if sol is None: sol = solve(m, d, target["hands"], kin=kin, mode=mode)
    t_solve = time.time() - t_s
    ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; ctl._kc = None
    ctl.p["k_cp"] = K_CP; ctl.p["k_trunk"] = K_TRUNK
    q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy()
    arm_a = _servo_setup(S, ctl, kin)
    refused = bool(mode == "wholebody" and not sol["feasible"] and (not sol["cons_ok"] or not sol["torque_ok"] or max(sol["residual_pos"]) > REFUSE_POS
                                                                     or max(sol["residual_rot"]) > REFUSE_ROT))
    if refused: sol = dict(sol, path=[sol["path"][0]], s=[0.0])
    path = np.array(sol["path"]); svals = np.array(sol["s"])
    infos = [_ref_info(m, kin, ctl.feet, q) for q in path]
    if mode == "armonly":   # body stays at the settled stance; only the arm columns of the path are used
        for k in range(len(path)):
            arm_cols = sum((kin.arm_q[s] for s in sides), []); qk = q_st.copy(); qk[arm_cols] = path[k][arm_cols]; path[k] = qk
        infos = [_ref_info(m, kin, ctl.feet, q_st)]*len(path)
    ctl.cp_offset = infos[0]["cp_off"]; ctl.tilt_ref = infos[0]["tilt"]
    T_move = plan_times(m, kin, dict(path=path)) if not refused else 1.0; t0 = T_PRE; t1 = t0 + T_move; t2 = t1 + T_SETTLE; t3 = t2 + T_HOLD
    # reference = monotone cubic (PCHIP) interpolation of the homotopy waypoints in the path parameter s (no velocity kinks at
    # waypoints, no overshoot between them), s(t) a minimum-jerk profile over T_move
    if len(svals) > 1:
        from scipy.interpolate import PchipInterpolator
        f_q = PchipInterpolator(svals, path, axis=0)
        f_i = PchipInterpolator(svals, np.array([np.concatenate([x["cp_off"], x["tilt"], [x["com_z"]]]) for x in infos]), axis=0)
    def ref_at(t):
        tau = np.clip((t - t0)/T_move, 0, 1); s = tau**3*(10 - 15*tau + 6*tau*tau)
        if len(svals) == 1: return path[0], dict(infos[0]), 1.0
        q = f_q(s); q[3:7] /= np.linalg.norm(q[3:7]); v = f_i(s)
        return q, dict(cp_off=v[:2], tilt=v[2:4], com_z=float(v[4])), s
    J = S["jarr"]; aid_set = set(int(a) for a in J["aid"])
    fing = [a for a in range(m.nu) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) or "")]
    arm_d = {s: kin.arm_dof[s] for s in SIDES}
    arm_all_a = set(arm_a["right"]) | set(arm_a["left"])
    held_body = [h[0] for h in S["held"] if h[0] not in fing and h[0] not in arm_all_a]
    corr = {s: np.zeros(7) for s in SIDES}; alpha = dt/(LAG + dt); tgt_f = None; tg = None
    qk = {t_["side"]: path[0][kin.arm_q[t_["side"]]].copy() for t_ in tasks}; qref_prev = {sd: v.copy() for sd, v in qk.items()}
    sag = {s: np.zeros(7) for s in SIDES}; dc = mujoco.MjData(m)
    lo_arm = {s: np.array([kin.lo[i] for i in kin.arm_dof[s]]) for s in SIDES}; hi_arm = {s: np.array([kin.hi[i] for i in kin.arm_dof[s]]) for s in SIDES}
    dk = mujoco.MjData(m); fz_prev = 1e3; fl = kin.floor
    feet0 = [d.site_xpos[s].copy() for s in kin.foot_sites]; pel0 = d.xpos[kin.pelvis].copy()
    st = dict(self_contact=None, nonfoot_floor=None, hand_floor=False, foot_travel=0.0, tilt_dev=0.0, comz_dev=0.0, overspeed=0.0)
    hold = dict(pos=0.0, rot=0.0, n=0, sat=np.zeros(m.nu)); motion = dict(pos=0.0, rot=0.0)
    wr_side = {t["side"]: t["wrench"] for t in tasks if t.get("wrench") is not None}; force_meas = {s: [] for s in wr_side}
    last_ref = None; regain_t = -1.0; trace = []; diag = []; worst_contact = None
    om = J["om"] if len(J["om"]) == len(J["dof"]) else np.asarray(J["om"])[J["ti"]]
    nsteps = int(round(t3/dt)); k_last = None; final_info = infos[-1]
    loop_on = mode == "wholebody"
    for step in range(nsteps):
        t = step*dt; k_c = int(round(t/CTRL_DT, 6))
        if k_c != k_last:
            k_last = k_c; tc = k_c*CTRL_DT
            q_ref, inf, s = ref_at(tc)
            # capture-point reference = planned CoM offset + planned CoM velocity / omega (the stand controller otherwise
            # resists the planned motion itself: 0.1 m/s at omega ~4 /s is 2.5 cm of capture-point error)
            h_ = CTRL_DT; vref = (ref_at(tc + h_)[1]["cp_off"] - ref_at(tc - h_)[1]["cp_off"])/(2*h_)
            w0_ = np.sqrt(G/max(inf["com_z"], 0.2))
            ctl.q_stand = q_ref.copy(); ctl.cp_offset = inf["cp_off"] + vref/w0_; ctl.tilt_ref = inf["tilt"]
            if mode == "wholebody" and t0 <= tc <= t1 + 0.1 and tc - regain_t >= 0.1: _regain(ctl, q_ref); regain_t = tc
            tg = ctl.targets(tc, d, fz_prev > 1.0)
            for a in fing: tg[a] = q_st[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
            # held joints (hip roll, ankle roll, waist roll) track the reference posture without the stand controller's roll
            # corrections, as precision_pinch's stand mode does: those I/dt^2 servos sit in the closed chain through both feet
            # and fought each other to saturation in the floor smoke (both hip rolls at their rating at 2.9 s)
            for a in held_body: tg[a] = q_ref[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
            # world-frame hand loop, every LOOP_EVERY ticks:
            # (1) body IK: the arm angles that put the hand on its reference on the body as it stands (measured base, legs,
            #     waist), evaluated with the COMMANDED arm angles, two damped Gauss-Newton steps warm-started from the last
            #     solution shifted by the reference's own arm motion. It compensates body motion with no servo lag inside
            #     the loop (integrating the measured error during motion wound up on the servo's own lag: smoke 2026-10-27).
            # (2) sag: a slow integral of the MEASURED hand error, only once the reference is stationary (s >= 1).
            if k_c % LOOP_EVERY == 0 and loop_on and tc >= t0:
                dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, dk)
                for t_ in tasks:
                    sd = t_["side"]; qa = kin.arm_q[sd]; ad = arm_d[sd]
                    if s >= 1.0 and sol["feasible"]: pr, Rr = t_["pos"], t_["R"]
                    else: pr, Rr = hand_pose(kin, dk, sd, t_["point"])
                    proj = None
                    if sd in wr_side:
                        fh = _contact_force_hand(m, d, kin, sd); nrm = wr_side[sd]/max(np.linalg.norm(wr_side[sd]), 1e-9)
                        if -fh @ nrm > 1.0: proj = nrm
                    qk[sd] = qk[sd] + (q_ref[qa] - qref_prev[sd]); qref_prev[sd] = q_ref[qa].copy()
                    dc.qpos[:] = d.qpos
                    for _ in range(2):
                        dc.qpos[qa] = qk[sd]; mujoco.mj_kinematics(m, dc); mujoco.mj_comPos(m, dc)
                        p, R = hand_pose(kin, dc, sd, t_["point"]); ep = pr - p; er = rotvec(Rr @ R.T)
                        if proj is not None: ep = ep - proj*(proj @ ep)
                        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, dc, jp, jr, p, kin.hand_body[sd])
                        Ja = np.vstack([jp[:, ad], W_ROT*jr[:, ad]]); e = np.concatenate([ep, W_ROT*er])
                        # damped LS with a pull toward the planned arm posture (the 7th dof is otherwise free to drift)
                        dqk = np.linalg.solve(Ja.T @ Ja + LOOP_DAMP**2*np.eye(7), Ja.T @ e + LOOP_DAMP**2*(q_ref[qa] - qk[sd]))
                        qk[sd] = np.clip(qk[sd] + dqk, lo_arm[sd], hi_arm[sd])
                    if s >= 1.0:
                        p, R = hand_pose(kin, d, sd, t_["point"]); ep = pr - p; er = rotvec(Rr @ R.T)
                        if proj is not None: ep = ep - proj*(proj @ ep)
                        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, p, kin.hand_body[sd])
                        Ja = np.vstack([jp[:, ad], W_ROT*jr[:, ad]]); e = np.concatenate([ep, W_ROT*er])
                        sag[sd] = np.clip(sag[sd] + K_I*(Ja.T @ np.linalg.solve(Ja @ Ja.T + LOOP_DAMP**2*np.eye(6), e)), -CORR_MAX, CORR_MAX)
                    if DEBUG_LOOP and 1.0 <= tc <= 1.6:
                        sv = np.linalg.svd(Ja, compute_uv=False)
                        print("loop", round(tc, 3), sd, "ep", np.round(1000*ep, 1), "qk-qref", np.round(qk[sd] - q_ref[qa], 3), "torso dpos mm", np.round(1000*(d.xpos[kin.torso] - dk.xpos[kin.torso]), 1),
                              "torso drot deg", round(float(np.degrees(rot_angle(d.xmat[kin.torso].reshape(3, 3), dk.xmat[kin.torso].reshape(3, 3)))), 2), "sv", np.round(sv, 3), flush=True)
                    corr[sd] = qk[sd] + sag[sd] - q_ref[qa]
            for sd in SIDES:
                cmd = q_ref[kin.arm_q[sd]] + (corr[sd] if loop_on else 0.0)
                tg[arm_a[sd]] = np.clip(cmd, m.actuator_ctrlrange[arm_a[sd], 0], m.actuator_ctrlrange[arm_a[sd], 1])
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        if loop_on:   # gravity (+ wrench) feed-forward on the arm servos, inside their ctrl ranges
            ff = d.qfrc_bias.copy()
            for sd, f in wr_side.items():
                if t >= t0:
                    t_ = [x for x in tasks if x["side"] == sd][0]; p, _ = hand_pose(kin, d, sd, t_["point"])
                    jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, p, kin.hand_body[sd])
                    ramp = float(np.clip((t - t1)/0.5, 0, 1)); ff += ramp*(jp.T @ f)
            for sd in SIDES:
                for a, dof in zip(arm_a[sd], arm_d[sd]):
                    d.ctrl[a] = np.clip(tgt_f[a] + ff[dof]/m.actuator_gainprm[a][0], *m.actuator_ctrlrange[a])
        BI.backemf_brake(m, d, S); mujoco.mj_step(m, d)
        # ---- monitors
        fz = 0.0
        for ci in range(d.ncon):
            c = d.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
            if fl in (g1, g2):
                o = g2 if g1 == fl else g1
                if step % 5 == 0:
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]
                if o in kin.robot_geom_set and o not in kin.foot_geoms:
                    if o in kin.hand_geoms["right"] or o in kin.hand_geoms["left"]: st["hand_floor"] = True
                    elif st["nonfoot_floor"] is None: st["nonfoot_floor"] = (round(t, 3), kin.bname(int(m.geom_bodyid[o])))
            elif g1 in kin.robot_geom_set and g2 in kin.robot_geom_set and (g1 in kin.arm_geom_set or g2 in kin.arm_geom_set):
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                same = any(b1 in kin.arm_bodies[s_] and b2 in kin.arm_bodies[s_] for s_ in SIDES)
                if not same and st["self_contact"] is None: st["self_contact"] = (round(t, 3), kin.bname(b1), kin.bname(b2), round(float(c.dist)*1000, 2))
        if step % 5 == 0: fz_prev = fz
        for i, s_ in enumerate(kin.foot_sites): st["foot_travel"] = max(st["foot_travel"], float(np.linalg.norm(d.site_xpos[s_] - feet0[i])))
        st["overspeed"] = max(st["overspeed"], float(np.max(np.abs(d.qvel[J["dof"]])/om)))
        if step % max(1, int(round(0.01/dt))) == 0:
            q_ref, inf, s = ref_at(t)
            dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
            # torso tilt deviation = angle between the actual and reference torso z-axes (the earlier per-axis atan2 form was
            # ill-conditioned with the torso pitched near horizontal: a false 1.14 rad in the workspace check, fixed before sealed)
            st["tilt_dev"] = max(st["tilt_dev"], float(np.arccos(np.clip(d.xmat[kin.torso].reshape(3, 3)[:, 2] @ dk.xmat[kin.torso].reshape(3, 3)[:, 2], -1, 1))))
            st["comz_dev"] = max(st["comz_dev"], float(abs(d.subtree_com[kin.pelvis][2] - dk.subtree_com[kin.pelvis][2])))
            for t_ in tasks:
                p, R = hand_pose(kin, d, t_["side"], t_["point"])
                if t >= t2:
                    ep = float(np.linalg.norm(t_["pos"] - p)); er = rot_angle(t_["R"], R)
                    hold["pos"] = max(hold["pos"], ep); hold["rot"] = max(hold["rot"], er)
                elif t0 + 0.3*T_move <= t <= t1:
                    pr, Rr = hand_pose(kin, dk, t_["side"], t_["point"])
                    motion["pos"] = max(motion["pos"], float(np.linalg.norm(pr - p))); motion["rot"] = max(motion["rot"], rot_angle(Rr, R))
            if t >= t2:
                hold["n"] += 1; lim = m.actuator_forcerange[:, 1]
                hold["sat"] += (np.abs(d.actuator_force) >= 0.99*lim) & (m.actuator_forcelimited > 0)
                for sd in wr_side: force_meas[sd].append(_contact_force_hand(m, d, kin, sd).tolist())
            if record and step % max(1, int(round(0.02/dt))) == 0:
                trace.append(d.qpos.copy())
                vcom = np.zeros(3); import plant as P_; vcom = P_.com_velocity(m, d); com = d.subtree_com[0]
                cp = com[:2] + vcom[:2]/np.sqrt(G/max(com[2], 0.2)); fc = 0.5*(B_.foot_xy(d, ctl.feet[0]) + B_.foot_xy(d, ctl.feet[1]))
                lim = m.actuator_forcerange[:, 1]; sat = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(m.nu) if abs(d.actuator_force[a]) >= 0.99*lim[a]]
                diag.append(dict(t=round(t, 3), s=round(float(s), 3), cp_err=np.round(cp - fc - inf["cp_off"], 4).tolist(), com_ref_off=np.round(inf["cp_off"], 4).tolist(),
                                 com_z=round(float(com[2]), 3), comz_ref=round(float(dk.subtree_com[kin.pelvis][2]), 3), tilt=np.round(_tilt(d, kin.torso), 3).tolist(),
                                 tilt_ref=np.round(inf["tilt"], 3).tolist(), sat=sat, hand_err_mm=round(1000*motion["pos"], 1),
                                 qerr=sorted([(round(float(d.qpos[m.jnt_qposadr[j]] - q_ref[m.jnt_qposadr[j]]), 3), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)) for j in range(1, m.njnt) if "hand" not in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")], key=lambda x: -abs(x[0]))[:5]))
    # final errors (end of hold)
    fin = []
    for t_ in tasks:
        p, R = hand_pose(kin, d, t_["side"], t_["point"]); fin.append((float(np.linalg.norm(t_["pos"] - p)), rot_angle(t_["R"], R), (t_["pos"] - p).tolist()))
    pel_plan = final_info["pelvis"] if mode == "wholebody" else _ref_info(m, kin, ctl.feet, q_st)["pelvis"]
    pelvis_drift = float(np.linalg.norm(d.xpos[kin.pelvis][:2] - pel_plan[:2])); pelvis_raw = float(np.linalg.norm(d.xpos[kin.pelvis][:2] - pel0[:2]))
    sat_frac = float(np.max(hold["sat"]/max(hold["n"], 1)))
    fall = st["nonfoot_floor"] is not None or st["tilt_dev"] > FALL_TILT or st["comz_dev"] > FALL_COMZ
    g = dict(g_pose=hold["pos"] < GATE_POS and hold["rot"] < GATE_ROT, g_self=st["self_contact"] is None, g_fall=not fall,
             g_foot=st["foot_travel"] < GATE_FOOT, g_pelvis=pelvis_drift < GATE_PELVIS, g_env=st["overspeed"] <= OVERSPEED_TOL and sat_frac < SAT_FRAC)
    ok = all(g.values())
    reasons = [k[2:] for k, v in g.items() if not v]
    if refused: reasons = ["refused_infeasible"] + reasons
    out = dict(id=target.get("id"), cls=target.get("cls"), sides="+".join(sides), dt=dt, seed=int(seed), mode=mode, ok=bool(ok), reasons=reasons, refused=refused,
               pred_feasible=bool(sol["feasible"]), pred_binding=sol["binding"], pred_res_pos_mm=round(1000*max(sol["residual_pos"]), 3),
               pred_res_rot_deg=round(float(np.degrees(max(sol["residual_rot"]))), 3), pred_com_margin_mm=round(1000*sol["com_margin"], 1),
               pred_torque_util=round(sol["torque_util_max"], 3), pred_torque_joint=sol["torque_util_joint"],
               hold_pos_mm=round(1000*hold["pos"], 3), hold_rot_deg=round(float(np.degrees(hold["rot"])), 3),
               final_pos_mm=round(1000*max(f[0] for f in fin), 3), final_rot_deg=round(float(np.degrees(max(f[1] for f in fin))), 3),
               final_err_xyz_mm=[[round(1000*v, 2) for v in f[2]] for f in fin],
               motion_pos_mm=round(1000*motion["pos"], 2), motion_rot_deg=round(float(np.degrees(motion["rot"])), 2),
               self_contact=st["self_contact"], nonfoot_floor=st["nonfoot_floor"], hand_floor=st["hand_floor"],
               foot_travel_mm=round(1000*st["foot_travel"], 2), pelvis_drift_mm=round(1000*pelvis_drift, 1), pelvis_raw_mm=round(1000*pelvis_raw, 1),
               tilt_dev=round(st["tilt_dev"], 4), comz_dev_mm=round(1000*st["comz_dev"], 1), overspeed=round(st["overspeed"], 3), sat_frac=round(sat_frac, 3),
               sat_actuator=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(np.argmax(hold["sat"]))) if sat_frac > 0 else None,
               corr_max_rad=round(float(max(np.max(np.abs(corr[s])) for s in SIDES)), 4), T_move=round(T_move, 3),
               pelvis_z_plan=round(float(final_info["pelvis"][2]), 3), com_z_plan=round(float(final_info["com_z"]), 3),
               solve_s=round(t_solve, 2), wall_s=round(time.time() - tw, 1), sim_s=round(t3, 2), **{k: bool(v) for k, v in g.items()})
    if wr_side:
        for sd in wr_side:
            F = np.array(force_meas[sd]) if force_meas[sd] else np.zeros((1, 3)); nrm = wr_side[sd]/np.linalg.norm(wr_side[sd])
            out[f"force_{sd}_mean_N"] = round(float(np.mean(-F @ nrm)), 2); out[f"force_{sd}_des_N"] = round(float(np.linalg.norm(wr_side[sd])), 2)
    if record: out["trace"] = np.array(trace); out["diag"] = diag
    if verbose: print({k: v for k, v in out.items() if k != "trace"}, flush=True)
    return out


# ------------------------------------------------------------------------------------------------ target distribution
def _rand_R(rng, side, normal, finger, yaw_max, tilt_max):
    R = hand_R(side, normal, finger)
    R = axis_angle([0, 0, 1], rng.uniform(-yaw_max, yaw_max)) @ R
    ax = rng.normal(size=3); ax[2] = 0 if np.linalg.norm(ax[:2]) > 0 else 1; ax /= np.linalg.norm(ax)
    return axis_angle(ax, rng.uniform(-tilt_max, tilt_max)) @ R


def draw_targets(seed, n_per_class):
    """The declared target distribution, fixed at 2026-10-27 09:55 after the kinematic prediction (prediction.json, 09:51) and
    before any rollout. World-frame palm-face centres, robot at the origin facing +x; y given for the right hand, mirrored for
    the left; the hand of the single-hand classes alternates by draw index. Ranges follow the predicted workspace (palm down:
    z 0.10 reachable to x 0.30 at y -0.20 and |y| 0.50 at x 0.20; in line with the knee the wrist meets the knee; the palm
    face cannot go below ~0.06 m because the thumb stands ~4 cm below it).
      table   : z 0.60-0.95, x 0.20-0.45, y -0.40..+0.05, palm down, fingers forward, yaw +-35 deg, tilt +-15 deg
      low     : z 0.20-0.50, x 0.15-0.35, y -0.40..-0.20, palm down, yaw +-35 deg, tilt +-15 deg
      floor   : z 0.07-0.12, x 0.10-0.28, y -0.45..-0.22, palm down, yaw +-35 deg, tilt +-15 deg
      far     : z 0.80-1.10, x 0.50-0.65, y -0.30..-0.10, palm forward (normal +x), fingers up, roll +-30 deg, tilt +-15 deg
      bimanual: even draws "carry": palms facing (normals inward), fingers forward, centre x 0.25-0.40, y +-0.03, z 0.45-0.95,
                half-separation 0.12-0.22; odd draws "floor pair": both palms down, x 0.12-0.25, |y| 0.24-0.40 each, z 0.08-0.12;
                tilt +-15 deg per hand."""
    rng = np.random.default_rng(seed); out = []
    def down(side): return _rand_R(rng, side, [0, 0, -1], [1, 0, 0], np.radians(35), np.radians(15)).tolist()
    for i in range(n_per_class):
        for cls in ("table", "low", "floor", "far", "bimanual"):
            side = SIDES[i % 2]; sg = 1.0 if side == "right" else -1.0
            if cls == "table":
                hands = [dict(side=side, pos=[rng.uniform(0.20, 0.45), sg*rng.uniform(-0.40, 0.05), rng.uniform(0.60, 0.95)], R=down(side))]
            elif cls == "low":
                hands = [dict(side=side, pos=[rng.uniform(0.15, 0.35), sg*rng.uniform(-0.40, -0.20), rng.uniform(0.20, 0.50)], R=down(side))]
            elif cls == "floor":
                hands = [dict(side=side, pos=[rng.uniform(0.10, 0.28), sg*rng.uniform(-0.45, -0.22), rng.uniform(0.07, 0.12)], R=down(side))]
            elif cls == "far":
                p = [rng.uniform(0.50, 0.65), sg*rng.uniform(-0.30, -0.10), rng.uniform(0.80, 1.10)]
                R = hand_R(side, [1, 0, 0], [0, 0, 1]); R = axis_angle([1, 0, 0], rng.uniform(-np.radians(30), np.radians(30))) @ R
                ax = rng.normal(size=3); ax /= np.linalg.norm(ax); R = axis_angle(ax, rng.uniform(-np.radians(15), np.radians(15))) @ R
                hands = [dict(side=side, pos=p, R=R.tolist())]
            elif i % 2 == 0:
                c = np.array([rng.uniform(0.25, 0.40), rng.uniform(-0.03, 0.03), rng.uniform(0.45, 0.95)]); h = rng.uniform(0.12, 0.22); hands = []
                for s_, sgn in (("right", -1.0), ("left", 1.0)):
                    R = hand_R(s_, [0, -sgn, 0], [1, 0, 0]); ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
                    R = axis_angle(ax, rng.uniform(-np.radians(15), np.radians(15))) @ R
                    hands.append(dict(side=s_, pos=(c + np.array([0, sgn*h, 0])).tolist(), R=R.tolist()))
            else:
                hands = []
                for s_, sgn in (("right", -1.0), ("left", 1.0)):
                    hands.append(dict(side=s_, pos=[rng.uniform(0.12, 0.25), sgn*rng.uniform(0.24, 0.40), rng.uniform(0.08, 0.12)], R=down(s_)))
            out.append(dict(id=f"s{seed}_{cls}_{i}", cls=cls, hands=hands))
    return out


# ------------------------------------------------------------------------------------------------ prediction (kinematics + balance only)
def _pred_job(args):
    import throw as T, branch_i as BI
    side, z, ray, val, orient, mode = args
    S = T.setup("G1H", ball=False); m = S["m"]; d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; mujoco.mj_forward(m, d)
    kin = _KIN.get(id(m)) or Kin(m, S["q_settled"]); _KIN[id(m)] = kin
    p = _ray_point(ray, val, z)
    tgt = [dict(side=side, pos=p, normal=[0, 0, -1] if orient == "down" else [1, 0, 0], finger=[1, 0, 0] if orient == "down" else [0, 0, 1])]
    sol = solve(m, d, tgt, kin=kin, mode=mode)
    return dict(side=side, z=z, ray=ray, val=val, orient=orient, mode=mode, feasible=sol["feasible"], res_mm=round(1000*sol["residual_pos"][0], 2),
                res_deg=round(float(np.degrees(sol["residual_rot"][0])), 2), binding=sol["binding"], com_margin=round(sol["com_margin"], 4),
                pelvis_z=round(float(sol["q"][2]), 3), torque_util=round(sol["torque_util_max"], 3), solve_s=sol["solve_s"])


_KIN = {}


def _ray_point(ray, val, z):
    if ray == "forward": return [val, -0.20, z]           # straight ahead of the right shoulder line
    if ray == "outward": return [0.20, -val, z]           # lateral, away from the body
    if ray == "inward": return [0.30, val, z]             # across the midline
    raise ValueError(ray)


def predict(workers=4, name="prediction"):
    """Reachable workspace of the right hand (left by symmetry) from kinematics + balance only: per height, the largest
    feasible value along three rays (bisection on a 1 cm grid), palm-down and palm-forward hand orientations."""
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True); path = f"{OUT}/{name}.json"
    if os.path.exists(path): print("prediction exists; not overwritten"); return json.load(open(path))
    t0 = time.time(); Z = (0.05, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20)
    RAYS = dict(forward=(0.10, 0.80), outward=(0.15, 0.75), inward=(-0.20, 0.40))
    rows = []
    # coarse grid then report the largest feasible value with every smaller grid value feasible too (no gaps assumed)
    MO = (("wholebody", "down"), ("wholebody", "forward"), ("upper", "down"))
    jobs = [("right", z, ray, round(v, 3), o, mo) for z in Z for ray, (a, b) in RAYS.items() for v in np.arange(a, b + 1e-9, 0.05)
            for mo, o in MO]
    with Pool(workers) as P:
        rows = P.map(_pred_job, jobs, chunksize=1)
    summ = {}
    for mo, o in MO:
        for z in Z:
            for ray in RAYS:
                rr = sorted([r for r in rows if r["z"] == z and r["ray"] == ray and r["orient"] == o and r["mode"] == mo], key=lambda r: r["val"])
                feas = [r["val"] for r in rr if r["feasible"]]
                summ[f"{mo}|{o}|z{z}|{ray}"] = dict(feasible_vals=feas, max=max(feas) if feas else None, min=min(feas) if feas else None,
                                               binding_beyond=next((r["binding"] for r in rr if not r["feasible"] and feas and r["val"] > max(feas)), None))
    note = ("written BEFORE any wholebody rollout; kinematics + balance + static torque only (solve()), right hand, left by mirror symmetry"
            if name == "prediction" else "post-smoke re-prediction with the frozen solver (after the smoke rollouts in SMOKE_NOTES.md, before the dev and sealed batteries); kinematics + balance + static torque only")
    pred = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), note=note,
                code_sha=_code_sha(), rays={k: f"{v}" for k, v in dict(forward="x along y=-0.20", outward="y=-val at x=0.20", inward="y=+val at x=0.30").items()},
                orientations=dict(down="palm normal -z, fingers +x", forward="palm normal +x, fingers +z"),
                modes=dict(wholebody="base+legs+waist+arms (stance change allowed)", upper="waist+arms on the settled stance (CoM/collision still enforced)"),
                summary=summ, rows=rows, wall_s=round(time.time() - t0, 1))
    json.dump(pred, open(path, "w"), indent=1, default=float); print(f"wrote {path} ({pred['wall_s']} s)")
    return pred


def _code_sha():
    return hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ batteries
def _job(args):
    target, dt, seed, mode = args
    try:
        r = run_target(target, dt, seed, mode=mode)
    except Exception as ex:
        import traceback
        r = dict(id=target.get("id"), cls=target.get("cls"), dt=dt, mode=mode, ok=False, reasons=["error"], error=repr(ex)[:300], tb=traceback.format_exc()[-800:])
    return r


def _free_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"): return int(line.split()[1])/1e6
    except Exception: pass
    return 99.0


def run_battery(name, targets, workers=4, mode="wholebody", dts=(0.001, 0.0005), tag=None):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    if _free_gb() < 8.0: raise SystemExit(f"only {_free_gb():.1f} GB available; need > 8")
    jobs = [(t, dt, 0, mode) for t in targets for dt in dts]; t0 = time.time()
    path = f"{OUT}/{tag or name}_runs.jsonl"
    with Pool(workers) as P, open(path, "w") as fh:
        rows = []
        for r in P.imap(_job, jobs, chunksize=1):
            rows.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print(f"[{len(rows)}/{len(jobs)}] {r.get('id')} dt={r.get('dt')} ok={r.get('ok')} {r.get('reasons')} pos={r.get('hold_pos_mm')} rot={r.get('hold_rot_deg')} wall={r.get('wall_s')}", flush=True)
    summ = summarize(rows, targets); summ.update(name=name, mode=mode, code_sha=_code_sha(), wall_s=round(time.time() - t0, 1),
                                                  created=datetime.datetime.now().isoformat(timespec="seconds"), targets=targets)
    json.dump(summ, open(f"{OUT}/{tag or name}_summary.json", "w"), indent=1, default=float)
    return summ


def summarize(rows, targets):
    by = {}
    for r in rows: by.setdefault(r["id"], []).append(r)
    per = []; mech = {}
    for t in targets:
        rr = by.get(t["id"], []); ok_both = len(rr) == 2 and all(r["ok"] for r in rr)
        per.append(dict(id=t["id"], cls=t["cls"], ok_both=ok_both, ok_1ms=any(r["ok"] for r in rr if abs(r["dt"] - 0.001) < 1e-9),
                        ok_05ms=any(r["ok"] for r in rr if abs(r["dt"] - 0.0005) < 1e-9), pred_feasible=rr[0].get("pred_feasible") if rr else None,
                        pred_binding=rr[0].get("pred_binding") if rr else None,
                        hold_pos_mm=[r.get("hold_pos_mm") for r in rr], hold_rot_deg=[r.get("hold_rot_deg") for r in rr],
                        reasons=sorted(set(sum((r.get("reasons", []) for r in rr), [])))))
        for r in rr:
            for x in r.get("reasons", []): mech[x] = mech.get(x, 0) + 1
    k = sum(p["ok_both"] for p in per); n = len(per)
    cls = {}
    for p in per:
        c = cls.setdefault(p["cls"], [0, 0]); c[0] += p["ok_both"]; c[1] += 1
    pf = [p for p in per if p["pred_feasible"]]
    return dict(n_targets=n, pass_both=k, rate=round(k/max(n, 1), 3), wilson95=wilson(k, n),
                pass_1ms=sum(p["ok_1ms"] for p in per), pass_05ms=sum(p["ok_05ms"] for p in per),
                predicted_feasible=len(pf), pass_given_pred_feasible=sum(p["ok_both"] for p in pf),
                wilson95_pred_feasible=wilson(sum(p["ok_both"] for p in pf), len(pf)),
                by_class={c: dict(pass_both=v[0], n=v[1]) for c, v in cls.items()}, failures_by_mechanism=mech, per_target=per)


# ------------------------------------------------------------------------------------------------ comparisons
def pinch_pose(name, dt=0.001):
    """The planned pinch pose of precision_pinch (pinch_v1, z = 0, nominal object pose): hand body point c_h at p_c with
    orientation R_star. Captured by recording the module's own arm_ik calls (the grasp call is third from last: grasp, lift,
    via) in a rollout stopped after its first step (H2_TEND). precision_pinch is not edited."""
    from engine import h5a_heldout  # noqa: F401  registers sphere15 / cube4 and their plan file
    from engine import precision_pinch as PP
    PP.use_construction("pinch_v1"); PP.PLAN_FILE = f"{h5a_heldout.OUT}/plans.json"
    calls = []; orig = PP.arm_ik
    def rec(m, d, qa, dofs, lo, hi, c_body, c_local, p_star, R_star, iters=400):
        calls.append((int(c_body), np.array(c_local), np.array(p_star), np.array(R_star))); return orig(m, d, qa, dofs, lo, hi, c_body, c_local, p_star, R_star, iters)
    PP.arm_ik = rec; os.environ["H2_TEND"] = "0.0"
    for k in ("H2_APPROACH",): os.environ.pop(k, None)
    try:
        PP.run_one(name, np.zeros(PP.NZ), dt, pert=None, seed=0, reflex=False)
    finally:
        PP.arm_ik = orig; os.environ.pop("H2_TEND", None)
    b, c_h, p_c, R = calls[-3]
    return dict(point=c_h.tolist(), pos=p_c.tolist(), R=R.tolist(), pre=calls[-4][2].tolist())


def compare_pinch(workers=4):
    from multiprocessing import Pool
    stored = {}
    for f, lab in (("lalima-h5a-baseline-03", "pinch_v1"), ("lalima-h5a-rated-bodyik-05", "pinch_v1+body_ik")):
        r = json.load(open(f"{_REPO}/results/lab/runs/{f}.json"))
        for x in r["rows"]:
            if x["obj"] in ("sphere15", "cube4") and x["cond"] == "nom":
                stored.setdefault(x["obj"], {})[f"{lab}_dt{x['dt']}"] = dict(pre_mm=x["pre_mm"], c_err_mm=x["c_err_mm"])
    targets = []
    for name in ("sphere15", "cube4"):
        pp = pinch_pose(name)
        targets.append(dict(id=f"pinch_{name}", cls="pinch", hands=[dict(side="right", pos=pp["pos"], R=pp["R"], point=pp["point"])], pinch_pose=pp))
    jobs = [(t, dt, 0, mode) for t in targets for dt in (0.001, 0.0005) for mode in ("wholebody", "armonly")]
    with Pool(workers) as P: rows = P.map(_job, jobs, chunksize=1)
    out = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), code_sha=_code_sha(),
               note="kinematic tracking of the planned pinch pose (pad-midpoint point c_h, orientation R*) from the standing start; no object, no table, fingers held. stored = pre-close pad height error (pre_mm, z, end of descent) and close error (c_err_mm) of the pinch rollouts on the nominal draw",
               stored=stored, targets=targets, rows=rows)
    json.dump(out, open(f"{OUT}/compare_pinch.json", "w"), indent=1, default=float)
    for r in rows: print(r["id"], r["mode"], r["dt"], "ok", r["ok"], "hold mm", r.get("hold_pos_mm"), "deg", r.get("hold_rot_deg"), "final xyz", r.get("final_err_xyz_mm"), r.get("reasons"))
    return out


def wall_targets(x_face=0.40, z=0.95, half=0.20, force=0.0):
    """Both palms flat on a wall face at x = x_face (palm normal +x, fingers up), palm centres at height z, y = +-half."""
    hands = [dict(side=s, pos=[x_face, -half if s == "right" else half, z], normal=[1, 0, 0], finger=[0, 0, 1]) for s in SIDES]
    for h in hands: h["R"] = hand_R(h["side"], h["normal"], h["finger"]).tolist()
    if force > 0:
        for h in hands: h["wrench"] = [force, 0.0, 0.0]
    return hands


def hand_protrusion(m, d, kin, side, point, normal):
    """Largest extent of the side's hand collision geoms beyond the palm-face point along `normal` (m), from mesh vertices
    (other geom types: centre + rbound)."""
    best = -1.0; p0, _ = hand_pose(kin, d, side, point); n = np.asarray(normal, float)/np.linalg.norm(normal)
    for g in kin.hand_geoms[side]:
        R = d.geom_xmat[g].reshape(3, 3); c = d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g]); a = int(m.mesh_vertadr[mid]); k = int(m.mesh_vertnum[mid])
            V = m.mesh_vert[a:a + k] @ R.T + c; best = max(best, float(np.max((V - p0) @ n)))
        else:
            best = max(best, float((c - p0) @ n + m.geom_rbound[g]))
    return best


def compare_wall(workers=4):
    """(b) Flat palms on a wall face at x = 0.40 m with the palm normal (+x) held. b1: the palm pose in free space (orientation
    hold, arm-torso clearance); b2: a real wall whose face is where the hands' most protruding collision vertices are at the
    solved pose (+1 mm), contact-ready with no force; b3: the same wall with a 20 N normal force per palm (hybrid). Each in
    the whole-body controller and in the old way (armonly)."""
    from multiprocessing import Pool
    import throw as T
    S = T.setup("G1H", ball=False); m = S["m"]; d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; mujoco.mj_forward(m, d)
    kin = Kin(m, S["q_settled"]); hands = wall_targets(force=0.0); sol = solve(m, d, hands, kin=kin)
    dd = mujoco.MjData(m); dd.qpos[:] = sol["q"]; mujoco.mj_forward(m, dd)
    prot = max(hand_protrusion(m, dd, kin, h["side"], PALM_C[h["side"]], [1, 0, 0]) for h in hands)
    x_face = 0.40 + prot + 0.001
    cases = [dict(id="wall_free", cls="wall", hands=wall_targets(force=0.0)),
             dict(id="wall_contact_0N", cls="wall", hands=wall_targets(force=0.0), scene=dict(wall_x=x_face)),
             dict(id="wall_contact_20N", cls="wall", hands=wall_targets(force=20.0), scene=dict(wall_x=x_face))]
    jobs = [(t, dt, 0, mode) for t in cases for dt in (0.001, 0.0005) for mode in ("wholebody", "armonly")]
    with Pool(workers) as P: rows = P.map(_job, jobs, chunksize=1)
    out = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), code_sha=_code_sha(), cases=cases, rows=rows, x_face=x_face,
               hand_protrusion_m=prot, plan=dict(feasible=sol["feasible"], binding=sol["binding"], residual_pos=sol["residual_pos"]),
               note="flat palms at x = 0.40 m, palm normal +x, fingers up, y = +-0.20, z = 0.95; the wall face sits at the hands' most protruding collision vertex (thumb) at the solved pose; armonly = the old way (arm IK on the settled stance, joint-space servo, no collision term, no world loop)")
    json.dump(out, open(f"{OUT}/compare_wall.json", "w"), indent=1, default=float)
    for r in rows: print(r["id"], r["mode"], r["dt"], "ok", r["ok"], r.get("reasons"), "hold mm", r.get("hold_pos_mm"), "deg", r.get("hold_rot_deg"), "self", r.get("self_contact"), {k: v for k, v in r.items() if k.startswith("force_")})
    return out


def workspace_check(pred_name="prediction_v2", workers=4, heights=(0.10, 0.20, 0.30, 0.60, 0.90, 1.20)):
    """Predicted vs reached workspace: for each height and ray (forward, outward) with the palm down (forward-facing palm above
    1.0 m), roll out the predicted boundary value v* (predicted feasible) and v* + 0.05 m (predicted infeasible), both dt."""
    from multiprocessing import Pool
    P = json.load(open(f"{OUT}/{pred_name}.json")); targets = []
    for z in heights:
        for ray in ("forward", "outward"):
            o = "down" if z <= 0.95 else "forward"; key = f"wholebody|{o}|z{z}|{ray}"; v = P["summary"][key]["max"]
            if v is None: continue
            for tag, val in (("edge", v), ("beyond", round(v + 0.05, 3))):
                pos = _ray_point(ray, val, z)
                h = dict(side="right", pos=pos, normal=[0, 0, -1] if o == "down" else [1, 0, 0], finger=[1, 0, 0] if o == "down" else [0, 0, 1])
                h["R"] = hand_R("right", h["normal"], h["finger"]).tolist()
                targets.append(dict(id=f"ws_{ray}_z{z}_{tag}", cls=f"ws_{tag}", hands=[h], pred=dict(key=key, v=val, predicted_feasible=tag == "edge")))
    jobs = [(t, dt, 0, "wholebody") for t in targets for dt in (0.001, 0.0005)]
    with Pool(workers) as Pl: rows = Pl.map(_job, jobs, chunksize=1)
    out = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), code_sha=_code_sha(), prediction=pred_name, targets=targets, rows=rows)
    json.dump(out, open(f"{OUT}/workspace_check.json", "w"), indent=1, default=float)
    for r in rows: print(r["id"], r["dt"], "ok", r["ok"], r.get("reasons"), "pred_feas", r.get("pred_feasible"), "hold", r.get("hold_pos_mm"), r.get("hold_rot_deg"))
    return out


# ------------------------------------------------------------------------------------------------ CLI
DEV_SEED, SEALED_SEED = 101, 202
N_DEV, N_SEALED = 4, 10    # per class (5 classes): dev 20 targets, sealed 50 targets


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "smoke"
    if cmd == "predict": predict(name=argv[2] if len(argv) > 2 else "prediction")
    elif cmd == "smoke":
        tg = draw_targets(DEV_SEED, 1)
        for t in tg[:int(argv[2]) if len(argv) > 2 else 4]:
            r = run_target(t, 0.001, verbose=False); print(json.dumps({k: v for k, v in r.items() if k != "trace"}, default=float))
    elif cmd == "dev":
        tag = argv[2] if len(argv) > 2 else "dev"
        s = run_battery("dev", draw_targets(DEV_SEED, N_DEV), tag=tag); print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets")}, indent=1))
    elif cmd == "sealed":
        lock = f"{OUT}/sealed.lock"
        if os.path.exists(lock): raise SystemExit(f"sealed set already run ({open(lock).read().strip()}); refusing to run twice")
        open(lock, "w").write(f"{datetime.datetime.now().isoformat(timespec='seconds')} code {_code_sha()}\n")
        s = run_battery("sealed", draw_targets(SEALED_SEED, N_SEALED)); print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets")}, indent=1))
    elif cmd == "compare_pinch": compare_pinch()
    elif cmd == "compare_wall": compare_wall()
    elif cmd == "workspace": workspace_check()
    else: raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
