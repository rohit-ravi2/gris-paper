"""WALL PUSH: a sustained horizontal palm force on a rigid wall (2026-10-25). Robot G1H (stock G1 + Dex3 hands), simulator only.

The stock G1H stands facing a rigid vertical wall and pushes on it with both palms through ordinary unilateral contact (no weld,
no applied external force), producing a declared total horizontal force F* and holding it for 4 s after a ~1 s ramp, at dt 1 ms
and 0.5 ms (a fresh plant built and settled at each dt). Hardware frozen: stock masses, vendor ratings, model friction (the wall
copies the floor's friction/solimp; solref is the robot's declared override applied to every geom, as for the floor).

PHYSICS (sagittal, quasi-static). The wall pushes the robot back with -F x at palm height h; the floor supplies +F x by friction
at the feet. Moments about the centre of pressure x_p on the ground:
        M g (x_c - x_p) = F h            ->   F = M g (x_c - x_p) / h
so the force must come from LEAN (COM ahead of the CoP). Following engine.dynpred_sled, the CoP is held at the MIDDLE of the
support's fore-aft extent (equal stabilising authority both ways), so at a given pose F is fixed by the pose. Joint torques
J^T f must stay within the vendor ratings (the 5 N m wrist yaw sees F_palm x the 8.5 cm palm-centre offset), the feet within
the model's friction pyramid.

PREDICTOR (spec only, before any rollout): a pose family = symmetric crouch c, waist pitch w (engine.leverage_dyn), arm
geometry (palm-face distance r ahead of the shoulders, palm height dz relative to them; palms at shoulder width, palm normal +x,
fingers up) and a rigid lean phi about the ankles (soles flat). The END pose (phi*) places the wall: its face at the palm faces.
A RAMP path keeps the wall fixed and leans from phi_0 (F = 0) to phi*; every one of K+1 path points must be reachable by arm IK
(damped least squares on the 14 arm joints) and statically feasible in the capacity LP (engine.leverage family, interface
"point": a pure normal palm force at each palm centre; joints within ratings; foot friction pyramid; CoP at the support middle;
joints resting on a limit may take a one-sided limit torque). F_max = the largest end force over the family with a feasible
path; the binding joint/limit is what fails just above it.

CONSTRUCTION (run): for a requested F the plan is the family member whose end pose gives exactly F (bisection on the end lean),
taken in order of the lowest peak ramp utilisation, the first whose ramp is CONTINUOUS (arm IK re-solved on 24 knots with a
nullspace pull to the previous knot: one IK branch, <= 0.25 rad per joint per knot; the predictor's 7-knot reachability check does
not enforce this). Above every feasible member (F > the prediction) the F_max member's pose is used and F is commanded anyway.
Hand and wall: FLAT HAND finger targets (index/middle straight, thumb at the in-range configuration with the least protrusion
beyond the palm face; the Dex3 thumb still stands 2.9 cm proud); the wall face is placed where the hands' first collision vertex
touches at the end pose (exact, from the convex-hull vertices). During the 1.5 s pre-phase the stand controller's posture and
the arm targets blend from the settled stance to the F ~ 0 path pose. During the ramp (smoothstep, 1 s) and the 4 s hold,
with F_ref(t):
  * stand controller (core.landing_controller, "stand" mode, gains as tuned in Phase 14, unchanged): posture q_stand =
    path pose interpolated at F_ref, trunk reference tilt_ref = that pose's torso tilt, capture-point target
        cp_offset = (COM - feet)(pose(F_ref)) - (COM - feet)(settled)
    i.e. the COM is driven to the lean that balances the wall reaction moment F_ref h (the settled stance's own offset is kept).
  * arms: torque motors (clipped at the rating) running an explicit PD on the path's arm posture every physics step, GAIN RULE
    kp = max(w_arm^2 I_eff, frictionloss / 0.05 rad), w_arm = 2 sqrt(g / z_com) (twice the body's toppling rate), critically
    damped; plus gravity feed-forward qfrc_bias; plus the PALM LAW: desired total wrench (F_cmd x, zero yaw moment) allocated to
    the two hands' force points by capacity-weighted least squares through the arm Jacobians (headcarry.law_torques'
    construction), tau = J^T f, scaled uniformly so no arm joint exceeds 0.9 tau_max. The force point of each hand is its
    measured contact centre (force-weighted; Dex3 tactile), else the predicted first-touch vertex. HYBRID SPLIT: the PD's
    stiffness torque is projected out of each hand's wall-normal direction (dynamically consistent, arm inertia block), so along
    the normal the force is the law's alone. FORCE LOOP: F_cmd = F_ref + I, dI/dt = (w_arm/2)(F_ref - F_measured) once both
    hands touch, |I| <= F_ref (removes the open-loop bias from joint frictionloss and posture interaction).
  * law=False (ablation): same plan, wall, hand shape, stand controller and ramp; the arms only hold the path posture (plain
    PD + gravity feed-forward), no palm law, no projection, no force loop.
One gain rule for all F; no per-F constants. The predictor (spec only) keeps the palm-centre point force; the construction's
force point is the actual contact (the thumb tip, 2.9 cm proud of the palm face, touches first).

GATES (both dt): no fall/divergence; mean measured palm-wall normal force over the hold within +-15% of F; each palm in contact
on >= 95% of hold samples and palm-centre tangential travel (path length in the wall plane, sampled every 20 ms) < 2 cm; loaded
foot travel < 3 cm from the ramp start (headcarry's support definition: path length while the foot carries >= 5% of the weight,
sampled every 20 ms); pelvis drift < 10 cm over the hold; only the hands touch the wall (no forearm/torso bracing, <= 5% of hold
samples). Actuator forces are clipped by MuJoCo, so utilisation and the saturated fraction are reported (not gated).
"""
import os, sys, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from scipy.optimize import linprog

G = 9.80665
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "wall_push")
WALL_HALF = (0.05, 0.60, 0.90)      # wall box half-extents (thickness, width, height); centre z = WALL_HALF[2]
PALM_C = {"r": np.array([0.085, 0.017, 0.0]), "l": np.array([0.085, -0.017, 0.0])}   # palm-face centre, wrist_yaw_link frame (headcarry)
PALM_N = {"r": np.array([0.0, 1.0, 0.0]), "l": np.array([0.0, -1.0, 0.0])}          # local palm normal (out of the palm, into the wall)
ARM7 = ["shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_joint", "wrist_roll_joint", "wrist_pitch_joint", "wrist_yaw_joint"]
ARMS = [f"{s}_{j}" for s in ("right", "left") for j in ARM7]
TAG = "wall_push"

# family grid (fixed before any rollout)
WAISTS = (-0.25, 0.0, 0.25, 0.5)
CROUCHES = (0.0, 0.25)
REACH = (0.10, 0.15, 0.22, 0.30, 0.38)   # palm-face distance ahead of the shoulder line, m (horizontal)
DZ = (-0.40, -0.30, -0.20, -0.10, 0.0)   # palm height relative to the shoulders, m
PHIS = tuple(np.round(np.arange(0.0, 32.51, 2.5), 2))   # lean (deg) of the END pose (ankle range ends near 30)
K_PATH = 6                         # ramp path points: K_PATH + 1 (predictor)
K_CONT = 24                        # construction ramp knots (continuity-enforced arm IK)
F_START = 2.0                      # N: the ramp's start pose carries this light touch (keeps the start LP well-posed)

# timing and gates
T_PRE, T_RAMP, T_HOLD = 1.5, 1.0, 4.0
CTRL_DT = 0.002
SUP_DT = 0.02
F_SAMPLE_DT = 0.005
LOAD_FRAC = 0.05
GATE_F = 0.15
FRIC_TOL = 0.05        # rad: arm gain floor, frictionloss / FRIC_TOL
GATE_CONTACT = 0.95
GATE_PALM_SLIP = 0.02
GATE_FOOT = 0.03
GATE_PELVIS = 0.10
GATE_BODY_WALL = 0.05
SAT = 0.99
IK_TOL = 0.005


# ------------------------------------------------------------------------------------------------ plant (wall built in memory)
def _wall_model_loader(path):
    """MjModel.from_xml_path replacement: the stock scene plus ONE static box (the wall) parked 5 m away; built with MjSpec in
    memory (nothing written). Friction and solimp copy the floor geom's (the model's own contact constants)."""
    m0 = mujoco.MjModel.from_xml_path(path); fl = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    spec = mujoco.MjSpec.from_file(path)
    g = spec.worldbody.add_geom(name="wall", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(WALL_HALF), pos=[5.0, 0.0, WALL_HALF[2]],
                                rgba=[0.7, 0.7, 0.75, 1.0])
    g.friction = list(m0.geom_friction[fl]); g.solimp = list(m0.geom_solimp[fl]); g.solref = list(m0.geom_solref[fl])
    g.contype = int(m0.geom_contype[fl]); g.conaffinity = int(m0.geom_conaffinity[fl]); g.condim = int(m0.geom_condim[fl])
    return spec.compile()


class _Shim:
    """Module proxy for robot_bound: only MjModel.from_xml_path is redirected to the wall loader."""
    class MjModel:
        from_xml_path = staticmethod(_wall_model_loader)
    def __getattr__(self, k): return getattr(mujoco, k)


def plant(dt):
    """Fresh G1H plant with the wall, built and settled at dt (cache entry dropped first, as headcarry.plant(fresh=True))."""
    import throw as TH, branch_i as BI, robot_bound as RB
    for k in [k for k in TH._CACHE if k[-1] == TAG]: TH._CACHE.pop(k)
    orig = RB.mujoco; RB.mujoco = _Shim()
    try:
        S = TH.setup("G1H", ball=False, tag=TAG)
    finally:
        RB.mujoco = orig
    BI.apply_dt(S, dt)
    m = S["m"]; S["wall"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall"); assert S["wall"] >= 0
    S["robot_bodies"] = set(S["robot_bodies"])
    return S


def set_wall(m, x_face):
    """Wall face (its -x side) at world x = x_face."""
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall"); m.geom_pos[g] = [x_face + WALL_HALF[0], 0.0, WALL_HALF[2]]


def park_wall(m): set_wall(m, 5.0)


# ------------------------------------------------------------------------------------------------ handles
def _jid(m, n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
def _bid(m, n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)


def _under(m, g, root):
    b = int(m.geom_bodyid[g])
    while b > 0:
        if b == root: return True
        b = int(m.body_parentid[b])
    return False


def handles(m):
    wb = {s: _bid(m, f"{'right' if s == 'r' else 'left'}_wrist_yaw_link") for s in "rl"}
    arm = {s: [_jid(m, f"{'right' if s == 'r' else 'left'}_{j}") for j in ARM7] for s in "rl"}
    aid = {s: [[a for a in range(m.nu) if int(m.actuator_trnid[a][0]) == j][0] for j in arm[s]] for s in "rl"}
    hand_g = {s: [g for g in range(m.ngeom) if m.geom_contype[g] and _under(m, g, wb[s])] for s in "rl"}
    fingers = [a for a in range(m.nu) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) or "")]
    sh = {s: _bid(m, f"{'right' if s == 'r' else 'left'}_shoulder_pitch_link") for s in "rl"}
    return dict(wb=wb, arm=arm, aid=aid, hand_g=hand_g, fingers=fingers, sh=sh, torso=_bid(m, "torso_link"), pelvis=_bid(m, "pelvis"))


def palm_point(d, wb, s):
    return d.xpos[wb[s]] + d.xmat[wb[s]].reshape(3, 3) @ PALM_C[s]


def torso_tilt(d, tb):
    z = d.xmat[tb].reshape(3, 3)[:, 2]
    return np.array([np.arctan2(z[0], z[2]), -np.arctan2(z[1], z[2])])     # balance.BalanceController._tilt convention


def _protrusion(m, d, H, s):
    """Max extent of side s's hand collision geoms beyond the palm face along the palm normal (m; vertices of mesh geoms)."""
    wb = H["wb"][s]; R = d.xmat[wb].reshape(3, 3); o = d.xpos[wb]; nrm = PALM_N[s]; face = float(PALM_C[s] @ nrm); best = -np.inf
    for g in H["hand_g"][s]:
        mid = m.geom_dataid[g]
        if mid < 0: continue
        a = m.mesh_vertadr[mid]; V = m.mesh_vert[a:a + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        best = max(best, float(((V - o) @ R @ nrm).max()) - face)
    return best


def flat_hand(m, q):
    """FLAT HAND (finger servo targets, a control choice within joint ranges): index/middle straight (0, clipped to range), thumb
    at the grid configuration (7 values per joint over its range) that minimises the hand's protrusion beyond the palm face.
    Returns {qpos address: value} for every finger joint."""
    H = handles(m); d = mujoco.MjData(m); q = np.array(q, float); out = {}
    for s, side in (("r", "right"), ("l", "left")):
        fj = [j for j in range(m.njnt) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(f"{side}_hand")]
        for j in fj: q[m.jnt_qposadr[j]] = float(np.clip(0.0, *m.jnt_range[j]))
        th = [j for j in fj if "thumb" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)]
        grids = [np.linspace(*m.jnt_range[j], 7) for j in th]; best = (np.inf, None)
        for vals in np.array(np.meshgrid(*grids)).reshape(len(th), -1).T:
            for j, v in zip(th, vals): q[m.jnt_qposadr[j]] = v
            d.qpos[:] = q; mujoco.mj_kinematics(m, d); pr = _protrusion(m, d, H, s)
            if pr < best[0] - 1e-9: best = (pr, vals.copy())
        for j, v in zip(th, best[1]): q[m.jnt_qposadr[j]] = v
        for j in fj: out[int(m.jnt_qposadr[j])] = float(q[m.jnt_qposadr[j]])
    return out


def touch_points(m, q):
    """Per hand, the collision-hull vertex furthest along +x (into the wall) at pose q: where the flat hand first meets the wall.
    Returned in the wrist_yaw_link frame (the finger servos hold the flat-hand shape, so the point rides with the wrist)."""
    H = handles(m); d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_kinematics(m, d); out = {}
    for s in "rl":
        best = (-np.inf, None)
        for g in H["hand_g"][s]:
            mid = m.geom_dataid[g]
            if mid < 0: continue
            a = m.mesh_vertadr[mid]; V = m.mesh_vert[a:a + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            i = int(np.argmax(V[:, 0]))
            if V[i, 0] > best[0]: best = (V[i, 0], V[i].copy())
        wb = H["wb"][s]; out[s] = d.xmat[wb].reshape(3, 3).T @ (best[1] - d.xpos[wb])
    return out


def wall_contact_face(m, q):
    """Wall face position at which the hands' first collision geom just touches the wall at pose q: the largest world x over
    the vertices of every hand collision mesh (MuJoCo collides with their convex hulls, whose extreme points are vertices; exact,
    unlike mj_geomDistance's penetration estimate for a box against a mesh). Returns (x, the protruding body's name)."""
    H = handles(m); d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_kinematics(m, d); best = (-np.inf, None)
    for s in "rl":
        for g in H["hand_g"][s]:
            mid = m.geom_dataid[g]
            if mid < 0: continue
            a = m.mesh_vertadr[mid]; V = m.mesh_vert[a:a + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            x = float(V[:, 0].max())
            if x > best[0]: best = (x, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])))
    return best


# ------------------------------------------------------------------------------------------------ pose family
def body_pose(m, q0, phi_deg, waist, crouch):
    from engine import leverage_dyn as LD
    q = LD.crouch_pose(m, q0, crouch); q[m.jnt_qposadr[_jid(m, "waist_pitch_joint")]] = waist
    return LD.lean_pose(m, q, np.radians(phi_deg))


def body_out_of_range(m, q, tol=1e-6):
    """Name of the first leg/waist joint outside its range at q, or None."""
    for n in [f"{s}_{j}" for s in ("left", "right") for j in ("hip_pitch_joint", "knee_joint", "ankle_pitch_joint")] + ["waist_pitch_joint"]:
        j = _jid(m, n)
        if m.jnt_limited[j] and not (m.jnt_range[j][0] - tol <= q[m.jnt_qposadr[j]] <= m.jnt_range[j][1] + tol): return n
    return None


def body_in_range(m, q): return body_out_of_range(m, q) is None


def wall_targets(m, q, r, dz):
    """Palm targets implied by the body pose q: palm faces r ahead of the shoulder line, dz above the shoulders, at shoulder width."""
    H = handles(m); d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_forward(m, d)
    shx = 0.5*(d.xpos[H["sh"]["r"]][0] + d.xpos[H["sh"]["l"]][0]); shz = 0.5*(d.xpos[H["sh"]["r"]][2] + d.xpos[H["sh"]["l"]][2])
    y = 0.5*(abs(d.xpos[H["sh"]["r"]][1]) + abs(d.xpos[H["sh"]["l"]][1]))
    x_face = shx + r; z = shz + dz
    return float(x_face), {"r": np.array([x_face, -y, z]), "l": np.array([x_face, y, z])}


ARM_STARTS = [dict(shoulder_pitch_joint=-1.3, elbow_joint=0.3), dict(shoulder_pitch_joint=-1.0, elbow_joint=0.9),
              dict(shoulder_pitch_joint=-1.6, elbow_joint=-0.2), dict(shoulder_pitch_joint=-1.2, elbow_joint=0.6, wrist_roll_joint=1.5)]
_HC = {}


def _arm_index(m):
    if id(m) not in _HC:
        H = handles(m); j = [_jid(m, n) for n in ARMS]
        _HC[id(m)] = dict(H=H, qa=np.array([m.jnt_qposadr[k] for k in j]), dof=np.array([m.jnt_dofadr[k] for k in j]),
                          lo=np.array([m.jnt_range[k][0] for k in j]), hi=np.array([m.jnt_range[k][1] for k in j]))
    return _HC[id(m)]


def _ik(m, d, q, T, X, iters, step=0.5, damp=1e-3, tol=1e-5):
    """Damped least squares on the 14 arm joints (kinematics only: mj_kinematics + mj_comPos, no collision). T: [(body, local
    point, world target)]. Joint limits clipped. Returns q, residual norm."""
    q = np.array(q, float); jp = np.zeros((3, m.nv)); e = None
    for _ in range(iters):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); E = []; Js = []
        for bid, lp, tgt in T:
            p = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ lp; E.append(tgt - p)
            mujoco.mj_jac(m, d, jp, None, p, bid); Js.append(jp[:, X["dof"]].copy())
        e = np.concatenate(E)
        if e @ e < tol*tol: break
        J = np.vstack(Js); dq = J.T @ np.linalg.solve(J @ J.T + damp*np.eye(len(e)), e)*step
        q[X["qa"]] = np.clip(q[X["qa"]] + dq, X["lo"], X["hi"])
    return q, float(np.linalg.norm(e))


def arm_ik(m, q, tg, warm=None):
    """Arm IK: palm centre on the target and palm normal along +x (into the wall); the rotation about the normal is free (any
    flat-palm placement). warm: arm posture to start from (path continuation); else a few fixed starts. Returns q, palm-centre
    error (m), normal-point error (m, at 6 cm along the normal)."""
    X = _arm_index(m); H = X["H"]; ex = np.array([1.0, 0, 0]); L = 0.06
    T = []
    for s in "rl": T += [(H["wb"][s], PALM_C[s], np.asarray(tg[s], float)), (H["wb"][s], PALM_C[s] + L*PALM_N[s], np.asarray(tg[s], float) + L*ex)]
    d = mujoco.MjData(m); best = None
    if warm is not None:
        q0 = np.array(q, float); q0[X["qa"]] = np.asarray(warm)[X["qa"]]; cands = [q0]
    else:
        cands = []
        for st in ARM_STARTS:
            q0 = np.array(q, float)
            for s, sg in (("r", -1), ("l", 1)):
                for j, v in st.items(): q0[m.jnt_qposadr[_jid(m, f"{'right' if s == 'r' else 'left'}_{j}")]] = v*sg if ("roll" in j or "yaw" in j) else v
            cands.append(q0)
    for q0 in cands:
        qs, err = _ik(m, d, q0, T, X, 250 if warm is not None else 400)
        if best is None or err < best[1]: best = (qs, err)
        if err < 1e-4: break
    qs = best[0]; d.qpos[:] = qs; mujoco.mj_kinematics(m, d)
    ep = max(np.linalg.norm(palm_point(d, H["wb"], s) - tg[s]) for s in "rl")
    eo = max(np.linalg.norm(d.xpos[H["wb"][s]] + d.xmat[H["wb"][s]].reshape(3, 3) @ (PALM_C[s] + L*PALM_N[s]) - (np.asarray(tg[s]) + L*ex)) for s in "rl")
    return qs, float(ep), float(eo)


# ------------------------------------------------------------------------------------------------ capacity LP (spec only)
def capacity(m, q, robot_bodies, foot_geoms, lim_tol=0.02, tol=0.003, limits=True):
    """Static LP at pose q with both palms pushing on the wall (pure normal force N_s >= 0 at each palm centre; the wall pushes
    the robot with -N_s x). Feet: unilateral, 8-facet inner friction pyramid at the model's foot friction, CoP at the middle of
    the support's fore-aft extent (dynpred_sled realisability row). Joints within ratings (u = tau/tau_max); joints within lim_tol
    of a limit may take a one-sided limit torque. Minimises s = max |u| over non-finger actuators. F is fixed by the pose
    (moment balance), so s <= 1 is the feasibility certificate. Returns F, s, the worst joint, per-joint utilisation."""
    import plant as P; from engine import leverage as LV
    H = handles(m); d = mujoco.MjData(m); d.qpos[:] = q; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    rb = robot_bodies; rd = np.array([i for i in range(m.nv) if int(m.dof_bodyid[i]) in rb]); nu = m.nu
    W = float(sum(m.body_mass[b] for b in rb))*G
    cp = P.potential_contacts(m, d, sorted(foot_geoms), tol, with_geom=True); pts = np.array([c[:3] for c in cp], float); nc = len(pts)
    if nc < 3: return dict(status="NO_SUPPORT")
    cbody = [int(m.geom_bodyid[int(c[3])]) for c in cp]
    tm = LV.tau_max(m); names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) for a in range(nu)]
    fing = set(H["fingers"])
    lims = []
    for j in (range(m.njnt) if limits else []):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or not m.jnt_limited[j] or int(m.jnt_bodyid[j]) not in rb: continue
        qv = q[m.jnt_qposadr[j]]; lo, hi = m.jnt_range[j]
        if qv - lo < lim_tol: lims.append((int(m.jnt_dofadr[j]), +1.0, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)))
        elif hi - qv < lim_tol: lims.append((int(m.jnt_dofadr[j]), -1.0, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)))
    nl = len(lims)
    iu, iF, iL, iN, iS = 0, nu, nu + 3*nc, nu + 3*nc + nl, nu + 3*nc + nl + 2; n = iS + 1
    Aeq = np.zeros((m.nv, n)); b = np.array(d.qfrc_bias, float)
    for a in range(nu): Aeq[int(m.jnt_dofadr[int(m.actuator_trnid[a][0])]), a] = float(m.actuator_gear[a][0])*tm[a]
    jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    for i in range(nc):
        mujoco.mj_jac(m, d, jp, jr, pts[i], cbody[i]); Aeq[:, iF+3*i:iF+3*i+3] = jp.T*W
    for k, (dof, sg, _) in enumerate(lims): Aeq[dof, iL+k] = sg*W
    pp = {}
    for i, s in enumerate("rl"):
        pp[s] = palm_point(d, H["wb"], s); mujoco.mj_jac(m, d, jp, jr, pp[s], H["wb"][s]); Aeq[:, iN+i] = -jp[0]*W
    xm = 0.5*(pts[:, 0].min() + pts[:, 0].max()); row = np.zeros(n)
    for i in range(nc): row[iF+3*i+2] = pts[i, 0] - xm
    Aeq = np.vstack([Aeq[rd]/W, row]); beq = np.concatenate([b[rd]/W, [0.0]])
    rows = []
    mf = max(float(m.geom_friction[int(c[3])][0]) for c in cp); mu_f = mf*np.cos(np.pi/8)
    for i in range(nc):
        o = iF + 3*i
        for ang in np.arange(8)*np.pi/4:
            r_ = np.zeros(n); r_[o] = np.cos(ang); r_[o+1] = np.sin(ang); r_[o+2] = -mu_f; rows.append(r_)
    for a in range(nu):
        if a in fing: continue
        for sg in (1, -1):
            r_ = np.zeros(n); r_[a] = sg; r_[iS] = -1.0; rows.append(r_)
    bnds = [(-1, 1) if a in fing else (None, None) for a in range(nu)]
    bnds += [(0, None) if j % 3 == 2 else (None, None) for j in range(3*nc)] + [(0, None)]*nl + [(0, None)]*2 + [(0, None)]
    c = np.zeros(n); c[iS] = 1.0
    res = linprog(c, A_ub=np.array(rows), b_ub=np.zeros(len(rows)), A_eq=Aeq, b_eq=beq, bounds=bnds, method="highs")
    com = np.array(d.subtree_com[1]); h = float(np.mean([pp[s][2] for s in "rl"]))
    F_closed = float(W*(com[0] - xm)/max(h, 1e-3))
    if not res.success: return dict(status="INFEASIBLE", detail=str(res.message)[:80], F_closed=F_closed, xm=float(xm), com=com.tolist(), h=h)
    x = res.x; u = np.abs(x[:nu]); f = x[iF:iL].reshape(nc, 3)*W; N = x[iN:iN+2]*W
    keep = [a for a in range(nu) if a not in fing]; wj = max(keep, key=lambda a: u[a])
    fz = f[:, 2].sum(); fric_use = float(np.hypot(f[:, 0], f[:, 1]).sum()/max(mf*fz, 1e-9))
    lim_used = [lims[k][2] for k in range(nl) if x[iL+k]*W > 1e-3]
    top = {names[a]: round(float(u[a]), 3) for a in sorted(keep, key=lambda a: -u[a])[:5]}
    return dict(status="OK", F=float(N.sum()), N_r=float(N[0]), N_l=float(N[1]), F_closed=F_closed, s=float(x[iS]), worst=names[wj],
                util_top=top, fric_use=fric_use, xm=float(xm), com=com.tolist(), h=h, limit_torques_used=lim_used, mu_foot=mf)


# ------------------------------------------------------------------------------------------------ path (ramp) evaluation
def _settled(S):
    return np.array(S["q_settled"])


def end_pose(S, combo, phi):
    """End pose of a family member: body lean phi, arms on the wall points that pose implies. Returns dict or None."""
    m = S["m"]; w, c, r, dz = combo
    qb = body_pose(m, _settled(S), phi, w, c)
    if not body_in_range(m, qb): return None
    x_face, tg = wall_targets(m, qb, r, dz)
    qa, ep, eo = arm_ik(m, qb, tg)
    return dict(q=qa, x_face=x_face, tg=tg, ik_err=ep, ik_orient_err=eo, ok=bool(ep < IK_TOL and eo < 2*IK_TOL))


def _F_closed(S, q, tg):
    """F = M g (x_c - x_m) / h at pose q (palm forces horizontal at height h, CoP at the support middle x_m)."""
    m = S["m"]; import plant as P
    d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_forward(m, d)
    cp = P.potential_contacts(m, d, sorted(S["foot_geoms"]), 0.003, with_geom=True); xs = np.array([c_[0] for c_ in cp])
    W = float(sum(m.body_mass[b] for b in S["robot_bodies"]))*G; h = float(np.mean([tg[s][2] for s in "rl"]))
    return float(W*(d.subtree_com[1][0] - 0.5*(xs.min() + xs.max()))/h)


def path_eval(S, combo, phi_end, waist_start=None, ep=None, K=K_PATH):
    """Ramp from F ~ F_START to the end pose, the wall fixed where the end pose put it. The path is linear in (lean, waist pitch)
    from a START member (waist pitch waist_start >= the end's, lean solved so F = F_START with the palms on the wall points) to the
    END member: torso forward at the start, hips moving in during the ramp (or a pure ankle lean when waist_start = end waist).
    Every point: arm IK (continuation) + capacity LP. Returns the path table and the first failure (None if feasible)."""
    m = S["m"]; w, c, r, dz = combo; ws = w if waist_start is None else waist_start; ep = ep or end_pose(S, combo, phi_end)
    base = dict(phi_end=phi_end, waist_start=ws)
    if ep is None: return dict(ok=False, fail=dict(kind="BODY_RANGE", joint=body_out_of_range(m, body_pose(m, _settled(S), phi_end, w, c))), **base)
    if not ep["ok"]: return dict(ok=False, fail=dict(kind="ARM_UNREACHABLE_END", ik_err=ep["ik_err"]), **base)
    tg = ep["tg"]
    def pose_at(phi, wst, warm):
        qb = body_pose(m, _settled(S), phi, wst, c)
        if not body_in_range(m, qb): return None, False
        qa, e1, e2 = arm_ik(m, qb, tg, warm=warm)
        if not (e1 < IK_TOL and e2 < 2*IK_TOL): qa, e1, e2 = arm_ik(m, qb, tg)
        return qa, bool(e1 < IK_TOL and e2 < 2*IK_TOL)
    # start lean: secant on F(phi) at waist ws so that F = F_START
    pb = phi_end; pa = phi_end - 2.0; qb_, okb = (ep["q"], True) if ws == w else pose_at(pb, ws, ep["q"]); qa_, oka = pose_at(pa, ws, qb_ if okb else ep["q"])
    if not oka: return dict(ok=False, fail=dict(kind="ARM_UNREACHABLE_UPRIGHT", at_phi=float(pa)), **base)
    if not okb: pb, qb_ = pa, qa_; pa = pa - 2.0; qa_, oka = pose_at(pa, ws, qb_)     # start waist pose at the end lean unreachable: bracket further back
    if not oka: return dict(ok=False, fail=dict(kind="ARM_UNREACHABLE_UPRIGHT", at_phi=float(pa)), **base)
    Fa, Fb = _F_closed(S, qa_, tg) - F_START, _F_closed(S, qb_, tg) - F_START; phi0 = None
    for _ in range(8):
        if abs(Fb - Fa) < 1e-9: break
        pn = pb - Fb*(pb - pa)/(Fb - Fa); pt = pn
        for _h in range(4):           # damped secant: halve a step that leaves the reachable set (the true start must be reachable)
            qn, okn = pose_at(pt, ws, qb_ if okb else qa_)
            if okn: break
            pt = 0.5*(pt + pb)
        if not okn: return dict(ok=False, fail=dict(kind="ARM_UNREACHABLE_UPRIGHT", at_phi=float(pn)), **base)
        pn = pt
        pa, Fa, pb, qb_ = pb, Fb, pn, qn; Fb = _F_closed(S, qn, tg) - F_START; phi0 = pn
        if abs(Fb) < 0.5: break
    if phi0 is None or abs(Fb) > 2.0: return dict(ok=False, fail=dict(kind="NO_FORCE_FREE_START"), **base)
    rows = []; warm = ep["q"]
    for k in range(K, -1, -1):                     # walk from the end pose back to the start (continuation)
        lam = k/K; phi = phi0 + (phi_end - phi0)*lam; wk = ws + (w - ws)*lam
        q, ok = (ep["q"], True) if k == K else pose_at(phi, wk, warm)
        if q is None or not ok: return dict(ok=False, fail=dict(kind="ARM_UNREACHABLE_PATH", at_phi=float(phi), at_waist=float(wk)), **base)
        warm = q; lp = capacity(m, q, S["robot_bodies"], S["foot_geoms"]); lp0 = capacity(m, q, S["robot_bodies"], S["foot_geoms"], limits=False)
        rows.append(dict(k=k, phi=float(phi), waist=float(wk), q=q, lp=lp, lp_nostop=lp0))
    rows = rows[::-1]
    fail = None
    for rw in rows:
        lp = rw["lp"]
        if lp["status"] != "OK": fail = dict(kind="LP_" + lp["status"], at_phi=rw["phi"], F_closed=lp.get("F_closed")); break
        if lp["s"] > 1.0: fail = dict(kind="RATING", joint=lp["worst"], s=lp["s"], at_phi=rw["phi"], F=lp["F"]); break
    s_peak = max((rw["lp"]["s"] for rw in rows if rw["lp"]["status"] == "OK"), default=np.inf)
    s_peak0 = max((rw["lp_nostop"]["s"] if rw["lp_nostop"]["status"] == "OK" else np.inf for rw in rows), default=np.inf)
    return dict(ok=fail is None, fail=fail, ok_nostop=bool(fail is None and s_peak0 <= 1.0), s_peak_nostop=float(s_peak0),
                phi0=float(phi0), x_face=ep["x_face"], tg={k: v.tolist() for k, v in tg.items()},
                F_end=(rows[-1]["lp"].get("F") if rows[-1]["lp"]["status"] == "OK" else rows[-1]["lp"].get("F_closed")), s_peak=float(s_peak), rows=rows, **base)


def _row_summary(rw):
    lp = rw["lp"]; l0 = rw.get("lp_nostop", {})
    return dict(phi=rw["phi"], waist=rw.get("waist"), F=lp.get("F", lp.get("F_closed")), s=lp.get("s"), worst=lp.get("worst"), util_top=lp.get("util_top"),
                fric_use=lp.get("fric_use"), status=lp["status"], limit_torques_used=lp.get("limit_torques_used"),
                s_nostop=l0.get("s"), worst_nostop=l0.get("worst"), status_nostop=l0.get("status"))


def combos():
    return [(w, c, r, dz) for w in WAISTS for c in CROUCHES for r in REACH for dz in DZ]


def starts_for(w): return [ws for ws in WAISTS if ws >= w]


def _scan_combo(args):
    """One end-member family (w, c, r, dz): every end lean in PHIS, every admissible start waist. Per (lean, start waist): the
    path result (summary)."""
    dt, combo = args
    S = _plant_cached(dt); out = []
    for phi in PHIS:
        ep = end_pose(S, combo, float(phi))
        for ws in starts_for(combo[0]):
            pe = path_eval(S, combo, float(phi), ws, ep=ep)
            out.append(dict(phi_end=float(phi), waist_start=ws, ok=pe["ok"], ok_nostop=pe.get("ok_nostop", False), s_peak_nostop=pe.get("s_peak_nostop"),
                            fail=pe["fail"], F_end=pe.get("F_end"), s_peak=pe.get("s_peak"), x_face=pe.get("x_face"), phi0=pe.get("phi0"),
                            rows=[_row_summary(rw) for rw in pe.get("rows", [])]))
        if ep is None: break          # deeper leans leave the joint range too
    return dict(combo=list(combo), scan=out)


_PL = {}
def _plant_cached(dt):
    if dt not in _PL: _PL[dt] = plant(dt)
    park_wall(_PL[dt]["m"]); return _PL[dt]


def predict(dt=0.001, workers=1, verbose=False):
    """Spec-only prediction: F_max over the family with a feasible ramp, the binding joint/limit just above it, the chosen pose.
    Deterministic (fixed grid, no randomness). Also the RATINGS-ONLY variant (no load carried by a mechanical joint stop)."""
    t0 = time.time(); jobs = [(dt, cb) for cb in combos()]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as p: res = p.map(_scan_combo, jobs, chunksize=1)
    else: res = [_scan_combo(j) for j in jobs]
    def best_of(key_ok):
        b = None
        for r in res:
            for s_ in r["scan"]:
                if s_[key_ok] and s_["F_end"] is not None and s_["F_end"] > 0 and (b is None or s_["F_end"] > b[1]["F_end"] + 1e-9): b = (r, s_)
        return b
    def stopper(r, s_, key_ok):
        """What fails for the same family member (same combo, same start waist) at the next deeper end lean."""
        later = [x for x in r["scan"] if x["phi_end"] > s_["phi_end"] and x["waist_start"] == s_["waist_start"]]
        if not later: return dict(kind="GRID_EDGE")
        nx = later[0]
        if key_ok == "ok_nostop" and nx["ok"]:
            ex = [rw for rw in nx["rows"] if rw.get("s_nostop") is not None and rw["s_nostop"] > 1.0]
            return dict(kind="RATING (no stops)", joint=ex[0]["worst_nostop"] if ex else None, s=ex[0]["s_nostop"] if ex else None, phi_end=nx["phi_end"], F_end=nx["F_end"])
        return dict(nx["fail"] or {}, phi_end=nx["phi_end"], F_end=nx["F_end"])
    per = []
    for r in res:
        okp = [x for x in r["scan"] if x["ok"] and x["F_end"] and x["F_end"] > 0]
        fm = max(okp, key=lambda x: x["F_end"]) if okp else None
        per.append(dict(combo=r["combo"], F_max=(fm["F_end"] if fm else 0.0), phi_end=(fm["phi_end"] if fm else None), waist_start=(fm["waist_start"] if fm else None),
                        s_peak=(fm["s_peak"] if fm else None), stop=(stopper(r, fm, "ok") if fm else None)))
        if verbose: print(per[-1], flush=True)
    best = best_of("ok")
    if best is None: return dict(status="NOTHING_FEASIBLE", per_combo=per, dt=dt, scan=res)
    r, fm = best; end = fm["rows"][-1]
    b0 = best_of("ok_nostop"); nostop = None
    if b0:
        r0, s0 = b0
        nostop = dict(F_max=float(s0["F_end"]), combo=r0["combo"], waist_start=s0["waist_start"], lean_deg=s0["phi_end"], s_peak=s0["s_peak_nostop"],
                      worst_at_end=s0["rows"][-1]["worst_nostop"], binding=stopper(r0, s0, "ok_nostop"))
    # the global limit: the largest F any member reaches is set by what stops that member
    return dict(status="OK", dt=dt, F_max=float(fm["F_end"]),
                pose=dict(waist_pitch_end=r["combo"][0], waist_pitch_start=fm["waist_start"], crouch=r["combo"][1], reach=r["combo"][2], dz=r["combo"][3],
                          lean_end_deg=fm["phi_end"], lean_start_deg=fm["phi0"], x_wall_face=fm["x_face"], palm_height=None),
                at_F_max=dict(s=end["s"], worst=end["worst"], util_top=end["util_top"], fric_use=end["fric_use"], s_peak_ramp=fm["s_peak"], limit_torques_used=end["limit_torques_used"]),
                binding=stopper(r, fm, "ok"), ramp=fm["rows"], ratings_only_no_stops=nostop, per_combo=per, creep_limit_N=_creep_limit(dt),
                wall_s=time.time() - t0, grid=dict(waists=WAISTS, crouches=CROUCHES, reach=REACH, dz=DZ, phis=PHIS, K_path=K_PATH, F_start=F_START), scan=res)


def _creep_limit(dt):
    from engine import dynpred_sled as DS
    return DS.creep_limit(_plant_cached(dt))


def _ik_cont(m, q, tg, q_ref_arm, iters=600, damp=1e-3, k_null=0.2, tol=1e-5):
    """Arm IK with a nullspace pull toward q_ref_arm (the previous knot): the solution stays on the same branch (continuity)."""
    X = _arm_index(m); H = X["H"]; ex = np.array([1.0, 0, 0]); L = 0.06; d = mujoco.MjData(m); jp = np.zeros((3, m.nv))
    T = []
    for s in "rl": T += [(H["wb"][s], PALM_C[s], np.asarray(tg[s], float)), (H["wb"][s], PALM_C[s] + L*PALM_N[s], np.asarray(tg[s], float) + L*ex)]
    q = np.array(q, float); q[X["qa"]] = q_ref_arm
    for _ in range(iters):
        d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); E = []; Js = []
        for bid, lp, tgt in T:
            p = d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ lp; E.append(tgt - p); mujoco.mj_jac(m, d, jp, None, p, bid); Js.append(jp[:, X["dof"]].copy())
        e = np.concatenate(E); J = np.vstack(Js); Jp = J.T @ np.linalg.inv(J @ J.T + damp*np.eye(len(e)))
        dq = 0.5*(Jp @ e) + (np.eye(len(X["qa"])) - Jp @ J) @ (k_null*(q_ref_arm - q[X["qa"]]))
        q[X["qa"]] = np.clip(q[X["qa"]] + dq, X["lo"], X["hi"])
        if e @ e < tol*tol: break
    d.qpos[:] = q; mujoco.mj_kinematics(m, d)
    ep = max(np.linalg.norm(palm_point(d, H["wb"], s) - tg[s]) for s in "rl")
    eo = max(np.linalg.norm(d.xpos[H["wb"][s]] + d.xmat[H["wb"][s]].reshape(3, 3) @ (PALM_C[s] + L*PALM_N[s]) - (np.asarray(tg[s]) + L*ex)) for s in "rl")
    return q, float(ep), float(eo)


def continuous_path(S, combo, phi_end, waist_start, phi0, q_end, tg, K=K_CONT, max_step=0.25):
    """The construction's ramp: K+1 knots from the start (lean phi0, waist waist_start) to the end pose, arm IK continued knot to
    knot from the end pose's arm posture (one branch: every joint moves <= max_step rad between knots). LP at every knot."""
    m = S["m"]; w, c, r, dz = combo; X = _arm_index(m); tg = {k: np.asarray(v, float) for k, v in tg.items()}
    rows = []; prev = np.asarray(q_end)[X["qa"]].copy()
    for k in range(K, -1, -1):
        lam = k/K; phi = phi0 + (phi_end - phi0)*lam; wk = waist_start + (w - waist_start)*lam
        qb = body_pose(m, _settled(S), phi, wk, c)
        if not body_in_range(m, qb): return dict(ok=False, fail=dict(kind="BODY_RANGE", at_phi=phi))
        q, e1, e2 = _ik_cont(m, qb, tg, prev)
        jump = float(np.abs(q[X["qa"]] - prev).max()) if k < K else 0.0
        if not (e1 < IK_TOL and e2 < 2*IK_TOL): return dict(ok=False, fail=dict(kind="ARM_UNREACHABLE_CONT", at_phi=float(phi), ik_err=e1))
        if jump > max_step: return dict(ok=False, fail=dict(kind="ARM_BRANCH_JUMP", at_phi=float(phi), jump=jump))
        prev = q[X["qa"]].copy(); lp = capacity(m, q, S["robot_bodies"], S["foot_geoms"])
        rows.append(dict(k=k, phi=float(phi), waist=float(wk), q=q, lp=lp))
    rows = rows[::-1]; fail = None
    for rw in rows:
        if rw["lp"]["status"] != "OK": fail = dict(kind="LP_" + rw["lp"]["status"], at_phi=rw["phi"]); break
        if rw["lp"]["s"] > 1.0: fail = dict(kind="RATING", joint=rw["lp"]["worst"], s=rw["lp"]["s"], at_phi=rw["phi"]); break
    return dict(ok=fail is None, fail=fail, rows=rows, s_peak=max((rw["lp"].get("s", np.inf) for rw in rows), default=np.inf))


# ------------------------------------------------------------------------------------------------ plan for a requested F
def plan(F, dt, S=None, n_refine=None):
    """The family member whose END pose gives F (bisection on the end lean), lowest peak ramp utilisation among the feasible
    ones. Candidates are ranked from the prediction's scan table (bracketing end leans), the best n_refine are refined.
    Cached on disk per (F, dt, grid)."""
    key = hashlib.sha256(json.dumps([F, dt, WAISTS, CROUCHES, REACH, DZ, list(PHIS), K_PATH, F_START, "v4", K_CONT]).encode()).hexdigest()[:10]
    path = os.path.join(RES, "plans", f"plan_F{F:g}_dt{dt:g}_{key}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True); return z["plan"].item()
    scan = json.load(open(os.path.join(RES, "prediction_scan.json")))["scan"]
    S = S or _plant_cached(dt); cands = []
    for r in scan:
        cb = tuple(r["combo"])
        for ws in starts_for(cb[0]):
            xs = [x for x in r["scan"] if x["waist_start"] == ws and x["ok"] and x["F_end"] is not None]
            for a_, b_ in zip(xs[:-1], xs[1:]):
                if a_["F_end"] <= F <= b_["F_end"] and b_["phi_end"] - a_["phi_end"] < 2.6:
                    cands.append((max(a_["s_peak"], b_["s_peak"]), cb, ws, a_["phi_end"], b_["phi_end"]))
            exact = [x for x in xs if abs(x["F_end"] - F) < 1e-6]
            for x in exact: cands.append((x["s_peak"], cb, ws, x["phi_end"], x["phi_end"]))
    above = False
    if not cands:
        # F above every feasible member (above the prediction): run the construction at the F_max member's pose and command F
        # anyway (the posture/COM schedule saturates at that member's force; the palm law still demands F). Flagged infeasible.
        best = max(((x["F_end"], tuple(r["combo"]), x["waist_start"], x["phi_end"]) for r in scan for x in r["scan"] if x["ok"] and x["F_end"]), default=None)
        if best is None: raise RuntimeError(f"no feasible family member at all (F={F})")
        cands = [(np.inf, best[1], best[2], best[3], best[3])]; above = True
    cands.sort(key=lambda c: c[0]); chosen = None; fallback = None; tried = []
    for sp, cb, ws, lo, hi in cands[:n_refine]:
        for _ in range(0 if above else 7):
            if hi - lo < 1e-3: break
            mid = 0.5*(lo + hi); ep = end_pose(S, cb, mid)
            if ep is None or not ep["ok"]: break
            if _F_closed(S, ep["q"], ep["tg"]) < F: lo = mid
            else: hi = mid
        pe = path_eval(S, cb, 0.5*(lo + hi), ws)
        if "rows" not in pe: tried.append(dict(combo=list(cb), waist_start=ws, ok=False, fail=pe["fail"])); continue
        cp = continuous_path(S, cb, pe["phi_end"], ws, pe["phi0"], pe["rows"][-1]["q"], pe["tg"])
        tried.append(dict(combo=list(cb), waist_start=ws, ok=bool(cp["ok"] and pe["ok"]), fail=cp["fail"] or pe["fail"]))
        if verbose_plan: print("plan cand", cb, ws, "pred-path ok", pe["ok"], "continuous", cp["ok"], cp["fail"], cp.get("s_peak"), flush=True)
        if "rows" in cp and fallback is None: fallback = (True, cb, ws, pe, cp)
        if cp["ok"] and pe["ok"]: chosen = (False, cb, ws, pe, cp); break
    chosen = chosen or fallback
    if chosen is None: raise RuntimeError(f"no continuous ramp for F={F}: {tried[:10]}")
    bad, cb, ws, pe, cp = chosen; sp = cp["s_peak"]
    rows = cp["rows"]
    P_ = dict(F=F, dt=dt, combo=list(cb), waist_start=ws, phi_end=pe["phi_end"], phi0=pe["phi0"], x_face=pe["x_face"], tg=pe["tg"], feasible=bool(not bad and not above), above_prediction=above,
              fail=cp["fail"], s_peak=sp, F_end=float(rows[-1]["lp"].get("F", rows[-1]["lp"].get("F_closed"))), phis=np.array([rw["phi"] for rw in rows]), waists=np.array([rw["waist"] for rw in rows]),
              Fk=np.array([rw["lp"].get("F", rw["lp"].get("F_closed")) for rw in rows], float),
              qk=np.array([rw["q"] for rw in rows]), lp=[_row_summary(rw) for rw in rows], n_cands=len(cands), n_tried=len(tried), continuity_tried=tried)
    os.makedirs(os.path.dirname(path), exist_ok=True); np.savez(path, plan=np.array(P_, dtype=object))
    return P_


verbose_plan = False


# ------------------------------------------------------------------------------------------------ rollout
def _smooth(x):
    x = min(1.0, max(0.0, x)); return x*x*(3 - 2*x)


def _foot_ref(m, d, feet):
    import balance as B
    return 0.5*(B.foot_xy(d, feet[0]) + B.foot_xy(d, feet[1]))


def law_torques(m, d, F_ref, H, tm, jp, pts=None):
    """Palm law: desired total wrench on the wall (F_ref x, zero yaw moment about the palm midpoint) -> two palm point forces by
    capacity-weighted least squares through the arm Jacobians -> tau = J^T f, uniformly scaled so no arm joint exceeds 0.9 tau_max.
    Returns (tau over all actuators, scale k <= 1)."""
    tau = np.zeros(m.nu)
    if F_ref <= 0: return tau, 1.0
    Bs = []; ps = []
    for s in "rl":
        p = palm_point(d, H["wb"], s) if pts is None else d.xpos[H["wb"][s]] + d.xmat[H["wb"][s]].reshape(3, 3) @ pts[s]
        ps.append(p); mujoco.mj_jac(m, d, jp, None, p, H["wb"][s])
        Bs.append(jp[:, [int(m.jnt_dofadr[j]) for j in H["arm"][s]]].T)
    c = 0.5*(ps[0] + ps[1]); Lr = max(0.05, 0.5*np.linalg.norm(ps[0] - ps[1]))
    A = np.zeros((4, 6))      # rows: total force (3), yaw moment about c / Lr
    for i, p in enumerate(ps):
        A[:3, 3*i:3*i+3] = np.eye(3); r_ = p - c; A[3, 3*i:3*i+3] = np.array([-r_[1], r_[0], 0.0])/Lr
    tgt = np.array([F_ref, 0, 0, 0.0])
    Wt = np.r_[1.0/tm[H["aid"]["r"]]**2, 1.0/tm[H["aid"]["l"]]**2]; Bb = np.zeros((14, 6)); Bb[:7, :3] = Bs[0]; Bb[7:, 3:] = Bs[1]
    rho = 1e-3*np.max(1.0/Wt)/14.0      # torque cost small against a force-sized error (tracking first, capacity as tie-break)
    Hm = A.T @ A + rho*(Bb.T @ (Wt[:, None]*Bb)); f = np.linalg.solve(Hm + 1e-9*np.eye(6), A.T @ tgt)
    ts = Bb @ f; k = min(1.0, 0.9/max(1e-9, float(np.max(np.abs(ts)*np.sqrt(Wt)))))
    for i, a in enumerate(H["aid"]["r"] + H["aid"]["l"]): tau[a] = k*ts[i]
    return tau, k


def run(F, dt=0.001, law=True, seed=0, T_hold=T_HOLD, T_ramp=T_RAMP, t_pre=T_PRE, record=False, P_=None, diag=None):
    """One rollout. Returns a flat dict of numeric outputs (plus `reason`, a string or None, and `fail_gates`, a string)."""
    import balance as B, branch_i as BI; from engine import core, leverage as LV
    t_wall0 = time.time()
    P_ = P_ or plan(F, dt)
    S = plant(dt); m = S["m"]; H = handles(m)
    tm = LV.tau_max(m); qs0 = _settled(S); d = mujoco.MjData(m); jp = np.zeros((3, m.nv)); jc = np.zeros((3, m.nv))
    FH = flat_hand(m, qs0); qk = np.array(P_["qk"], float)
    for adr, v in FH.items(): qk[:, adr] = v
    x_wall, first_touch = wall_contact_face(m, qk[-1]); set_wall(m, x_wall); TP = touch_points(m, qk[-1])
    fing_a = [a for a in H["fingers"]]; fing_q = np.array([FH[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])] for a in fing_a])
    ctl, par = core.landing_controller(S, "G1H"); ctl.p["mode"] = "stand"; ctl.t_touch = -1e9
    feet = ctl.feet; tb = H["torso"]; pel = H["pelvis"]
    # reference quantities along the plan (COM - feet, torso tilt) and at the settled stance
    def ref(q):
        d.qpos[:] = q; mujoco.mj_forward(m, d)
        return np.array(d.subtree_com[1][:2]) - _foot_ref(m, d, feet), torso_tilt(d, tb)
    off_s, tilt_s = ref(qs0); offs = []; tilts = []
    for q in qk:
        o, tl = ref(q); offs.append(o - off_s); tilts.append(tl)
    offs = np.array(offs); tilts = np.array(tilts); Fk = np.maximum.accumulate(np.asarray(P_["Fk"], float)); Fk[0] = min(Fk[0], 0.0)
    def interp(Fr):
        if Fr <= Fk[0]: return 0, 0.0
        if Fr >= Fk[-1]: return len(Fk) - 2, 1.0
        i = int(np.searchsorted(Fk, Fr) - 1); i = max(0, min(i, len(Fk) - 2)); w = (Fr - Fk[i])/max(Fk[i+1] - Fk[i], 1e-9); return i, float(w)
    d.qpos[:] = qs0; mujoco.mj_forward(m, d); z_com = float(d.subtree_com[1][2])
    # initial state (seed > 0: base perturbed by N(0, 2e-5 m) in x/y, the T2 robustness convention)
    d.qpos[:] = qs0; d.qvel[:] = np.array(S["v_settled"])
    if seed: rng = np.random.default_rng(seed); d.qpos[:2] += rng.normal(0, 2e-5, 2)
    mujoco.mj_forward(m, d)
    restore = B.all_servos(S, ctl.p["stiff"])
    AA = np.array(H["aid"]["r"] + H["aid"]["l"]); DA = np.array([int(m.jnt_dofadr[j]) for s in "rl" for j in H["arm"][s]]); QA = np.array([int(m.jnt_qposadr[j]) for s in "rl" for j in H["arm"][s]])
    # ARM GAIN RULE: w_arm = 2 sqrt(g / z_com) (twice the body's toppling rate), critically damped, and stiff enough that the
    # model's own joint frictionloss holds a joint at most FRIC_TOL rad off target: kp = max(w_arm^2 I_eff, frictionloss/FRIC_TOL).
    # The arm actuators run this PD EXPLICITLY every physics step as torque motors (clipped at the rating) plus the feed-forward
    # (gravity + palm law): a soft implicit servo would need target offsets tau/kp far outside the joint range, which its
    # ctrlrange clips (the feed-forward and the law would silently not be delivered).
    w_arm = 2.0*np.sqrt(G/z_com); ie = np.array([float(m.actuator_gainprm[a, 0])/ctl.p["stiff"]**2 for a in AA])
    floss = np.array([float(m.dof_frictionloss[int(m.jnt_dofadr[int(m.actuator_trnid[a][0])])]) for a in AA])
    kp_arm = np.maximum(w_arm**2*ie, floss/FRIC_TOL); kv_arm = 2.0*np.sqrt(kp_arm*ie); tq_arm = tm[AA]
    for a in AA: BI._as_motor(m, int(a), float(tm[a]))
    q_arm_tgt = qs0[QA].copy(); tau_ff_arm = np.zeros(len(AA)); Pn = np.eye(len(AA)); Mfull = np.zeros((m.nv, m.nv))
    # FORCE LOOP (law only): integral feedback on the measured hand-wall normal force (tactile), gain k_I = w_arm/2 (time
    # constant 2/w_arm, slower than the arm), anti-windup |I| <= F_ref. Removes the bias of the open-loop torque law (joint
    # frictionloss band, posture interaction); active once both hands touch.
    I_F = 0.0; k_I = 0.5*2.0*np.sqrt(G/z_com)
    nx = np.array([1.0, 0.0, 0.0])
    keep = np.array([np.isfinite(tm[a]) and a not in set(H["fingers"]) for a in range(m.nu)])
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) for a in range(m.nu)]
    wall = S["wall"]; floor = set(g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and g != wall)
    hand_g = {s: set(H["hand_g"][s]) for s in "rl"}; any_hand = hand_g["r"] | hand_g["l"]
    feet_b = {s: _bid(m, f"{'right' if s == 'r' else 'left'}_ankle_roll_link") for s in "rl"}
    feet_g = {s: set(g for g in range(m.ngeom) if _under(m, g, feet_b[s])) for s in "rl"}; all_feet = feet_g["r"] | feet_g["l"]
    W_tot = S["M"]*G; cf = np.zeros(6)
    n_pre = int(round(t_pre/dt)); n_ramp = int(round(T_ramp/dt)); n = n_pre + n_ramp + int(round(T_hold/dt))
    n_sup = max(1, int(round(SUP_DT/dt))); n_f = max(1, int(round(F_SAMPLE_DT/dt)))
    st = dict(F=[], Fr=[], Fl=[], c_r=0, c_l=0, k=0, body_wall=0, umax=[], sat=0, sat_by={}, law_k=[], Fcmd=[])
    sup = dict(prev={s: None for s in "rl"}, travel={s: 0.0 for s in "rl"}, n_load={s: 0 for s in "rl"}, k=0, pel0=None, drift=0.0)
    palm = dict(prev={s: None for s in "rl"}, travel={s: 0.0 for s in "rl"})
    tilt_end = tilts[-1]; reason = None; t = 0.0; trace = []; tau = np.zeros(m.nu); k_law = 1.0
    try:
        for (a_, dof, qad, tq, kp_, kd_) in S["held"]: d.ctrl[a_] = qs0[qad]
        for s_ in range(n):
            t = s_*dt; k_c = int(round(t/CTRL_DT, 6))
            if k_c != getattr(ctl, "_kc", None):
                ctl._kc = k_c; tc = k_c*CTRL_DT
                if tc < t_pre: wpre = _smooth(tc/min(1.0, t_pre)); Fref = 0.0
                else: wpre = 1.0; Fref = F*_smooth((tc - t_pre)/T_ramp)
                i, w = interp(Fref)
                q_pl = (1 - w)*qk[i] + w*qk[i+1]; off = (1 - w)*offs[i] + w*offs[i+1]; tl = (1 - w)*tilts[i] + w*tilts[i+1]
                q_ref = (1 - wpre)*qs0 + wpre*q_pl
                ctl.q_stand = q_ref; ctl.cp_offset = wpre*off; ctl.tilt_ref = (1 - wpre)*tilt_s + wpre*tl
                d.ctrl[:] = ctl.targets(tc, d, True); d.ctrl[fing_a] = (1 - wpre)*d.ctrl[fing_a] + wpre*fing_q
                q_arm_tgt = q_ref[QA].copy()
                tau[:] = 0; tau[AA] = d.qfrc_bias[DA]
                if law and Fref > 0:
                    # force point per hand: the measured contact centre on that hand (force-weighted; Dex3 palms/fingers carry
                    # tactile arrays), else the predicted first-touch point TP. Expressed in the wrist frame for law_torques.
                    acc = {"r": [np.zeros(3), 0.0], "l": [np.zeros(3), 0.0]}
                    for ci in range(d.ncon):
                        con = d.contact[ci]
                        if wall not in (con.geom1, con.geom2): continue
                        o_ = con.geom2 if con.geom1 == wall else con.geom1
                        for s2 in "rl":
                            if o_ in hand_g[s2]:
                                mujoco.mj_contactForce(m, d, ci, cf); fn = abs(cf[0]); acc[s2][0] += fn*np.array(con.pos); acc[s2][1] += fn
                    pts = {}
                    for s2 in "rl":
                        wb_ = H["wb"][s2]
                        pts[s2] = d.xmat[wb_].reshape(3, 3).T @ (acc[s2][0]/acc[s2][1] - d.xpos[wb_]) if acc[s2][1] > 1e-6 else TP[s2]
                    Fm = acc["r"][1] + acc["l"][1]
                    if acc["r"][1] > 0 and acc["l"][1] > 0: I_F = float(np.clip(I_F + k_I*(Fref - Fm)*CTRL_DT, -Fref, Fref))
                    tl_, k_law = law_torques(m, d, Fref + I_F, H, tm, jp, pts); tau += tl_
                    # HYBRID SPLIT: along each hand's wall normal the force is the law's alone; the posture PD's stiffness torque
                    # is projected out of that direction (dynamically consistent, arm inertia block): P = I - Jn^T (Jn A Jn^T)^-1 Jn A,
                    # A = M_arm^-1. It still holds every other direction (tangential, orientation, elbow swivel).
                    mujoco.mj_fullM(m, Mfull, d.qM); Pn = np.eye(len(AA))
                    for i_s, s2 in enumerate("rl"):
                        sl = slice(7*i_s, 7*i_s + 7); dof_s = DA[sl]; wb_ = H["wb"][s2]
                        mujoco.mj_jac(m, d, jp, None, d.xpos[wb_] + d.xmat[wb_].reshape(3, 3) @ pts[s2], wb_)
                        Jn = (nx @ jp[:, dof_s])[None, :]; A_ = np.linalg.inv(Mfull[np.ix_(dof_s, dof_s)])
                        Pn[sl, sl] = np.eye(7) - Jn.T @ np.linalg.solve(Jn @ A_ @ Jn.T, Jn @ A_)
                tau_ff_arm = np.clip(tau[AA], -0.9*tm[AA], 0.9*tm[AA])
                st["_Fref"] = Fref
            d.ctrl[AA] = np.clip(Pn @ (kp_arm*(q_arm_tgt - d.qpos[QA])) - kv_arm*d.qvel[DA] + tau_ff_arm, -tq_arm, tq_arm)
            BI.backemf_brake(m, d, S); mujoco.mj_step(m, d)
            if not np.isfinite(d.qacc).all(): reason = "DIVERGED"; break
            if diag is not None and s_ % max(1, int(round(0.01/dt))) == 0:
                fw = 0.0; fx_all = 0.0; cl = []
                for ci in range(d.ncon):
                    con = d.contact[ci]
                    if wall in (con.geom1, con.geom2):
                        mujoco.mj_contactForce(m, d, ci, cf); fw += abs(cf[0]); o_ = con.geom2 if con.geom1 == wall else con.geom1
                        cl.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[o_]))[:14], round(float(cf[0]), 1), np.round(con.pos, 3).tolist()))
                pd_ = kp_arm*(q_arm_tgt - d.qpos[QA]) - kv_arm*d.qvel[DA]
                diag_extra = dict(pel_plan=float(ctl.q_stand[0]), pel_z=float(d.qpos[2]), pel_z_plan=float(ctl.q_stand[2]), contacts=cl, pd=np.round(pd_, 2).tolist(), ff=np.round(tau_ff_arm, 2).tolist(), qerr=np.round(q_arm_tgt - d.qpos[QA], 3).tolist(),
                                  lim=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(d.efc_id[i])) for i in range(d.nefc) if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT])
                feetc = _foot_ref(m, d, feet); u = np.abs(d.actuator_force)/np.where(np.isfinite(tm), tm, 1.0)
                diag.append(dict(t=t, Fref=st.get("_Fref", 0.0), Fw=fw, com_x=float(d.subtree_com[1][0] - feetc[0]), cp_tgt=float(np.atleast_1d(ctl.cp_offset)[0]) if np.ndim(ctl.cp_offset) else float(ctl.cp_offset),
                                 com_vx=float(d.qvel[0]), pel_x=float(d.xpos[pel][0]), palm_r=palm_point(d, H["wb"], "r").round(4).tolist(), palm_l=palm_point(d, H["wb"], "l").round(4).tolist(),
                                 tilt=torso_tilt(d, tb).round(3).tolist(), tilt_ref=np.round(ctl.tilt_ref, 3).tolist(), **diag_extra, u_top=sorted(((round(float(u[a]), 2), names[a]) for a in range(m.nu) if keep[a]), reverse=True)[:3]))
            if s_ % n_f == 0:
                tilt = torso_tilt(d, tb); ref_t = ctl.tilt_ref
                if abs(tilt[0] - ref_t[0]) > np.radians(35) or abs(tilt[1] - ref_t[1]) > np.radians(35) or d.subtree_com[1][2] < 0.6*z_com: reason = "FELL"; break
            in_ramp = s_ >= n_pre; in_hold = s_ >= n_pre + n_ramp
            if in_ramp and (s_ - n_pre) % n_sup == 0:     # support (headcarry definitions), from the ramp start
                fz = {"r": 0.0, "l": 0.0}; nonfoot = False
                for ci in range(d.ncon):
                    con = d.contact[ci]; g1, g2 = con.geom1, con.geom2
                    if (g1 in floor) == (g2 in floor): continue
                    other = g2 if g1 in floor else g1
                    if other not in all_feet: nonfoot = True
                    for s2 in "rl":
                        if other in feet_g[s2]: mujoco.mj_contactForce(m, d, ci, cf); fz[s2] += abs(cf[0])
                if nonfoot: reason = "FELL_NONFOOT_FLOOR"; break
                for s2 in "rl":
                    p2 = np.array(d.xpos[feet_b[s2]][:2])
                    if fz[s2] >= LOAD_FRAC*W_tot:
                        if sup["prev"][s2] is not None: sup["travel"][s2] += float(np.linalg.norm(p2 - sup["prev"][s2]))
                        sup["prev"][s2] = p2; sup["n_load"][s2] += 1
                    else: sup["prev"][s2] = None
                sup["k"] += 1
                if in_hold:
                    pp = np.array(d.xpos[pel][:2])
                    if sup["pel0"] is None: sup["pel0"] = pp
                    sup["drift"] = max(sup["drift"], float(np.linalg.norm(pp - sup["pel0"])))
                    for s2 in "rl":
                        pt = palm_point(d, H["wb"], s2)[1:]       # (y, z): the wall plane
                        if palm["prev"][s2] is not None: palm["travel"][s2] += float(np.linalg.norm(pt - palm["prev"][s2]))
                        palm["prev"][s2] = pt
            if in_hold and (s_ - n_pre - n_ramp) % n_f == 0:
                fs = {"r": 0.0, "l": 0.0}; cs = {"r": False, "l": False}; bw = False
                for ci in range(d.ncon):
                    con = d.contact[ci]; g1, g2 = con.geom1, con.geom2
                    if wall not in (g1, g2): continue
                    other = g2 if g1 == wall else g1; mujoco.mj_contactForce(m, d, ci, cf)
                    hit = False
                    for s2 in "rl":
                        if other in hand_g[s2]: fs[s2] += abs(cf[0]); cs[s2] = cs[s2] or abs(cf[0]) > 1e-6; hit = True
                    if not hit: bw = True
                st["F"].append(fs["r"] + fs["l"]); st["Fr"].append(fs["r"]); st["Fl"].append(fs["l"])
                st["c_r"] += int(cs["r"]); st["c_l"] += int(cs["l"]); st["body_wall"] += int(bw); st["k"] += 1
                u = np.abs(d.actuator_force)/np.where(np.isfinite(tm), tm, 1.0); u = np.where(keep, u, 0.0); st["umax"].append(float(u.max()))
                if (u >= SAT).any():
                    st["sat"] += 1
                    for a in np.where(u >= SAT)[0]: st["sat_by"][names[a]] = st["sat_by"].get(names[a], 0) + 1
                st["law_k"].append(k_law)
                if record: trace.append(d.qpos.copy())
    finally:
        restore(); park_wall(m)
    k = max(1, st["k"]); held = (t - t_pre - T_ramp) if reason else T_hold
    Fm = float(np.mean(st["F"])) if st["F"] else 0.0
    sat_top = max(st["sat_by"].items(), key=lambda kv: kv[1])[0] if st["sat_by"] else None
    r = dict(F_target=float(F), dt=float(dt), law=int(bool(law)), seed=int(seed), t_held=float(max(0.0, held)), reason=reason,
             F_mean=Fm, F_err_frac=float((Fm - F)/F) if F else 0.0, F_std=float(np.std(st["F"])) if st["F"] else 0.0,
             F_r_mean=float(np.mean(st["Fr"])) if st["Fr"] else 0.0, F_l_mean=float(np.mean(st["Fl"])) if st["Fl"] else 0.0,
             palm_contact_frac=float(min(st["c_r"], st["c_l"])/k) if st["k"] else 0.0, palm_contact_frac_r=st["c_r"]/k, palm_contact_frac_l=st["c_l"]/k,
             palm_slip_m=float(max(palm["travel"].values())), palm_slip_r=palm["travel"]["r"], palm_slip_l=palm["travel"]["l"],
             body_wall_frac=st["body_wall"]/k, foot_travel_max=float(max(sup["travel"].values())), foot_travel_r=sup["travel"]["r"], foot_travel_l=sup["travel"]["l"],
             foot_loaded_frac=float(min(sup["n_load"].values())/max(1, sup["k"])), pelvis_drift=float(sup["drift"]),
             util_max=float(max(st["umax"])) if st["umax"] else 0.0, util_p95=float(np.percentile(st["umax"], 95)) if st["umax"] else 0.0,
             sat_frac=st["sat"]/k, sat_joint=sat_top, law_scale_min=float(min(st["law_k"])) if st["law_k"] else 1.0,
             w_arm=float(w_arm), x_wall_face=float(x_wall), x_wall_plan=float(P_["x_face"]), plan_lean_deg=float(P_["phi_end"]), plan_lean0_deg=float(P_["phi0"]),
             plan_waist=float(P_["combo"][0]), plan_crouch=float(P_["combo"][1]), plan_reach=float(P_["combo"][2]), plan_dz=float(P_["combo"][3]),
             plan_feasible=int(bool(P_["feasible"])), plan_s_peak=float(P_["s_peak"]), plan_above_prediction=int(bool(P_.get("above_prediction", False))),
             plan_F_end=float(P_.get("F_end", np.nan)), plan_waist_start=float(P_.get("waist_start", P_["combo"][0])), n_hold_samples=int(st["k"]), wall_s=time.time() - t_wall0)
    fails = []
    if reason: fails.append(reason)
    if not reason:
        if abs(r["F_err_frac"]) > GATE_F: fails.append("FORCE")
        if r["palm_contact_frac"] < GATE_CONTACT: fails.append("PALM_CONTACT")
        if r["palm_slip_m"] >= GATE_PALM_SLIP: fails.append("PALM_SLIP")
        if r["foot_travel_max"] >= GATE_FOOT: fails.append("FOOT_TRAVEL")
        if r["pelvis_drift"] >= GATE_PELVIS: fails.append("PELVIS_DRIFT")
        if r["body_wall_frac"] > GATE_BODY_WALL: fails.append("BODY_ON_WALL")
    r["ok"] = int(not fails); r["fail_gates"] = ",".join(fails)
    if record: r["trace"] = np.array(trace)
    return r


# ------------------------------------------------------------------------------------------------ ladder CLI
def _run_job(args):
    F, dt, law = args
    try: return run(F, dt, law=law)
    except Exception as ex: return dict(F_target=F, dt=dt, law=int(law), ok=0, reason=f"ERROR {type(ex).__name__}: {ex}", fail_gates="ERROR")


def _plan_job(args):
    F, dt = args; plan(F, dt); return F, dt


def ladder(out="ladder.json", workers=4, Fs=None):
    os.makedirs(RES, exist_ok=True)
    pred = json.load(open(os.path.join(RES, "prediction.json")))
    Fmax = pred["prediction"]["F_max"]
    base = [20, 40, 60, 80, 100, 140]
    if Fs is None:
        Fs = [f for f in base if f <= Fmax]; above = [f for f in base if f > Fmax]
        Fs += above[:1] if above else []
    jobs = [(float(F), dt) for F in Fs for dt in (0.001, 0.0005)]
    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("fork").Pool(workers) as p: p.map(_plan_job, jobs, chunksize=1)
    rjobs = [(F, dt, law) for (F, dt) in jobs for law in (True, False)]
    with mp.get_context("fork").Pool(workers) as p: R = p.map(_run_job, rjobs, chunksize=1)
    R = [{k: v for k, v in r.items() if k != "trace"} for r in R]
    doc = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), F_pred_max=Fmax, ladder=Fs, wall_s=time.time() - t0, runs=R)
    json.dump(doc, open(os.path.join(RES, out), "w"), indent=1, default=float)
    return doc


def report(ladder_file="ladder.json", out="RESULTS.md", notes=""):
    """Short RESULTS.md from prediction.json + a ladder file: predicted vs found, every run with its failing gates."""
    pr = json.load(open(os.path.join(RES, "prediction.json"))); p = pr["prediction"]; L = json.load(open(os.path.join(RES, ladder_file)))
    R = L["runs"]; Fs = sorted(set(r["F_target"] for r in R))
    def get(F, dt, law): return next((r for r in R if r["F_target"] == F and r["dt"] == dt and r["law"] == int(law)), None)
    found = [F for F in Fs if all((get(F, dt, True) or {}).get("ok") for dt in (0.001, 0.0005))]
    found_off = [F for F in Fs if all((get(F, dt, False) or {}).get("ok") for dt in (0.001, 0.0005))]
    po = p["pose"]; ns = p.get("ratings_only_no_stops") or {}
    lines = [f"# Wall push (G1H, palms on a rigid wall, unilateral contact): {ladder_file}", "",
             f"- Prediction (spec only, `prediction.json`, written {pr['created']} before any rollout): **F_max = {p['F_max']:.1f} N** "
             f"(capacity LP over the pose family, CoP at the support middle, joints within ratings, one-sided limit torques allowed as in engine.leverage_dyn).",
             f"  - chosen pose: lean {po['lean_end_deg']:.1f} deg (ramp starts at {po['lean_start_deg']:.1f} deg), waist pitch {po['waist_pitch_start']:+.2f} -> {po['waist_pitch_end']:+.2f} rad, crouch {po['crouch']}, "
             f"palms {po['reach']} m ahead of the shoulders and {po['dz']:+.2f} m relative to them; wall face at x = {po['x_wall_face']:.3f} m.",
             f"  - at F_max: max utilisation {p['at_F_max']['s']:.2f} ({p['at_F_max']['worst']}); limit torques used: {p['at_F_max']['limit_torques_used']}.",
             f"  - binding (what fails at the next deeper lean of that member): {json.dumps(p['binding'])}",
             f"  - ratings-only variant (no load on a mechanical stop): F_max = {ns.get('F_max', float('nan')):.1f} N, binding {json.dumps(ns.get('binding'))}",
             f"  - soft-contact creep limit (dynpred_sled.creep_limit): {p['creep_limit_N']:.0f} N",
             f"- Found (law on, every gate at BOTH dt): **{max(found) if found else 'none'} N** of the ladder {Fs}. Law off (ablation) passes at: {found_off or 'none'}.",
             "", "| F (N) | dt | law | ok | failing gates | F_mean (N) | err | contact | palm slip (m) | foot travel (m) | pelvis drift (m) | body-wall | util_max | sat_frac (joint) | law scale min | wall s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for F in Fs:
        for dt in (0.001, 0.0005):
            for law in (True, False):
                r = get(F, dt, law)
                if r is None: continue
                if r.get("fail_gates") == "ERROR": lines.append(f"| {F:g} | {dt*1e3:g} ms | {'on' if law else 'off'} | 0 | {r.get('reason')} |" + " |"*11); continue
                lines.append(f"| {F:g} | {dt*1e3:g} ms | {'on' if law else 'off'} | {r['ok']} | {r['fail_gates'] or '-'}{' @ %.2f s of hold' % r['t_held'] if r.get('reason') else ''} | {r['F_mean']:.1f} | {r['F_err_frac']:+.2f} | "
                             f"{r['palm_contact_frac']:.2f} | {r['palm_slip_m']:.3f} | {r['foot_travel_max']:.3f} | {r['pelvis_drift']:.3f} | {r['body_wall_frac']:.2f} | {r['util_max']:.2f} | "
                             f"{r['sat_frac']:.2f} ({r.get('sat_joint') or '-'}) | {r['law_scale_min']:.2f} | {r['wall_s']:.0f} |")
    lines += ["", "Gates: no fall/divergence; |F_mean - F|/F <= 0.15 over the 4 s hold; each palm in contact >= 95% of hold samples; palm tangential travel < 2 cm; "
              "loaded foot travel < 3 cm (from the ramp start); pelvis drift < 10 cm (over the hold); only the hands touch the wall (<= 5% of samples). "
              "util/sat are reported, not gated (MuJoCo clips actuator force).", "", notes]
    open(os.path.join(RES, out), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["predict", "ladder", "run", "plan", "report"]); ap.add_argument("--F", type=float, default=40.0)
    ap.add_argument("--dt", type=float, default=0.001); ap.add_argument("--law", type=int, default=1); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--T_hold", type=float, default=T_HOLD); ap.add_argument("--out", default="ladder.json")
    a = ap.parse_args(); os.makedirs(RES, exist_ok=True)
    if a.cmd == "predict":
        p = predict(a.dt, workers=a.workers, verbose=True); scan = p.pop("scan", None)
        enc = lambda o: o.tolist() if hasattr(o, "tolist") else float(o)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(dict(created=stamp, dt=a.dt, scan=scan), open(os.path.join(RES, "prediction_scan.json"), "w"), default=enc)
        doc = dict(created=stamp, note="spec-only prediction (capacity LP over the pose family, no rollout), written before any wall_push rollout", prediction=p)
        json.dump(doc, open(os.path.join(RES, "prediction.json"), "w"), indent=1, default=enc)
        print(json.dumps({k: p.get(k) for k in ("F_max", "pose", "at_F_max", "binding", "ratings_only_no_stops", "creep_limit_N", "wall_s")}, indent=1, default=enc))
    elif a.cmd == "plan":
        P_ = plan(a.F, a.dt); print({k: v for k, v in P_.items() if k not in ("qk",)})
    elif a.cmd == "run":
        r = run(a.F, a.dt, law=bool(a.law), T_hold=a.T_hold); r.pop("trace", None); print(json.dumps(r, indent=1, default=float))
    elif a.cmd == "report":
        report(a.out, a.out.replace("ladder", "RESULTS").replace(".json", ".md"))
    else:
        doc = ladder(a.out, a.workers); report(a.out, a.out.replace("ladder", "RESULTS").replace(".json", ".md")); print(json.dumps([{k: r.get(k) for k in ("F_target", "dt", "law", "ok", "fail_gates", "F_mean", "wall_s")} for r in doc["runs"]], indent=0, default=float))
