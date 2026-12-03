"""H1 FINGERTIP POINTING (2026-10-20). Stock menagerie G1 with Dex3 hands (G1H), standing under the balance controller, touches
8 targets on a vertical panel and 8 on a table with the RIGHT INDEX fingertip: each touch = fingertip contact inside the target
(radius R_TGT), contact normal force in [1, 3] N for a 0.3 s dwell, no other hand/arm contact with anything. No welds.

Construction (spec -> scaffold -> search on the true contact dynamics -> hard gates):
  spec       stock G1H MJCF (menagerie unitree_g1/g1_hands_palm), torque ceilings = the model's declared actuatorfrcrange (verified at
             runtime, verify_ratings()), finger servos = the stock position servos (kp 500, dampratio 1, +-1.4 N m; thumb_0 +-2.45),
             joint speed envelope = spec/g1.yaml omega_max, 14-bit output encoders (quantised joint measurement, ENC_RES).
  contact    ONE fingertip contract, identical for the panel and the table (explicit pairs tip-geom x surface; dynamic collisions of
             the index distal link with the world excluded so the pair is the only tip contact): CONTACT below.
  scaffold   pointing hand (middle + thumb flexed, index extended at the pre-shape angles), the controlled point = the SUPPORT POINT
             of the index distal collision hull along the approach direction (the vertex that touches first), damped-LS IK of that
             point + the distal axis onto the target normal, over waist yaw + the 7 right-arm joints; per target: transit to a
             standoff point on the normal, guarded approach along -n, admittance on the normal force (F_REF), dwell, retract.
  actuators  body: explicit PD on q + LAG qdot -> first-order torque lag LAG (10 ms) -> torque-speed envelope -> declared ceiling
             (boxjump2 convention); fingers: stock position servos whose COMMAND passes the same 10 ms first-order lag.
  balance    legs + waist roll/pitch: the Phase-14 BalanceController in stand mode (capture point over the stance capture point,
             trunk vertical; k_cp 0.25, k_trunk 0.5 as the quasi-static reach), lagged servos at stance effective inertia.
  sensing    joint angles quantised at ENC_RES; base pose = simulator truth (stated assumption); fingertip force = the tip-pair
             contact normal force through a 10 ms first-order filter (Dex3 fingertip tactile pad stand-in).
Gates per run: every touch passes (error <= R_TGT, filtered force in band for DWELL continuous, tip inside target through the dwell),
no non-tip robot contact with the panel/table/own body-world, both feet planted (travel <= 2 cm), torso tilt <= 0.2 rad.
Robust = nominal valid at 1 ms and 0.5 ms AND >= 3/4 fresh perturbations valid at both dt."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import branch_i as BI, balance as BAL
from engine import core

ROOT = _REPO; OUT = f"{ROOT}/results/hands/H1_fingertip_pointing"; MODELS = f"{OUT}/models"
LAG = 0.010
ENC_RES = 2*np.pi/2**14                       # 14-bit absolute output encoder (ASSUMED; Unitree does not publish the G1 joint encoder resolution)
# ENC note: applied to the waist, both arms and the fingers. Applied to the stiff leg stance servos it dithered the feet into a
# 13 mm / 6 s creep at 1 ms (0.4 mm at 0.5 ms, 0.4 mm unquantised) whenever the trunk was turned; the legs therefore read their joints
# unquantised (the stand-in for the motor-side encoder x gear ratio a real leg servo closes on). Measured 2026-10-20, RESULTS.md.
R_TGT = 0.010                                 # m, declared target radius (a 2 cm button)
F_BAND = (1.0, 3.0); F_REF = 2.0; DWELL = 0.3; F_TAU = 0.005     # tactile force channel: 5 ms first-order (200 Hz class)
CTRL_DT = 0.002
F_DET = 0.3            # N, filtered force at which the guarded approach hands over to the admittance loop
T_LOOP = F_TAU + LAG + CTRL_DT     # s: force-filter + actuator lag + control tick between touching and the arm reacting
# ---- fingertip contact contract (identical for every surface) ----
CONTACT = dict(condim=3,                                   # point contact with sliding friction; no torsional/rolling needed to point
               friction=[1.0, 1.0, 0.005, 0.0001, 0.0001],  # silicone/rubber tactile pad on a dry rigid board: mu 0.8-1.2; 1.0 = MuJoCo/stock default
               solref=[0.010, 1.0],                         # 10 ms time constant: >= 10x the coarser dt (1 ms) so 1 ms and 0.5 ms resolve the same
                                                            # contact; critically damped (a pad does not bounce); softer than the stock 0.02? no: stiffer, so
                                                            # penetration at 3 N stays sub-mm (measured, RESULTS.md)
               solimp=[0.9, 0.95, 0.001, 0.5, 2.0])         # stock MuJoCo / stock model default
# ---- scene: a desk with a back panel, placed in front of the standing robot (feet centre x ~ 0) ----
# CONTRACT RECONCILIATION CHECK (repair, honesty verifier): FP_CONTRACT=H2 runs this task under the H2 precision-pinch fingertip
# contract (condim 4, mu 0.8, solref 0.004, solimp 0.99/0.999; src/engine/precision_pinch.py) so one contract can serve both tasks.
# UNIFIED FINGERTIP CONTRACT (grip reflex H-B, 2026-10-21): the H2 contract is now the default for H1 too (one contract for
# every hand task; justification in results/hands/grip_reflex/PREDICTION.md). FP_CONTRACT=H1 reproduces the legacy H1 contract.
CONTRACT_TAG = os.environ.get("FP_CONTRACT", "H2")
if CONTRACT_TAG == "H2":
    CONTACT = dict(condim=4, friction=[0.8, 0.8, 0.003, 0.0001, 0.0001], solref=[0.004, 1.0], solimp=[0.99, 0.999, 0.001, 0.5, 2.0])
DESK = dict(x0=0.20, x1=0.46, y0=-0.50, y1=0.20, top=0.68, th=0.04)
PANEL = dict(x=0.46, z0=0.68, z1=1.30, th=0.02)
ARM = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
       "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
IKJ = ["waist_yaw_joint"] + ARM
FINGERS = ["right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint", "right_hand_index_0_joint",
           "right_hand_index_1_joint", "right_hand_middle_0_joint", "right_hand_middle_1_joint"]
POINT_HAND = {"right_hand_thumb_0_joint": 0.0, "right_hand_thumb_1_joint": -0.3, "right_hand_thumb_2_joint": -1.0,
              "right_hand_middle_0_joint": 1.4, "right_hand_middle_1_joint": 1.6}          # middle + thumb flexed out of the way (overwritten by the scan check)
TIP_BODY = "right_hand_index_1_link"
ARM_BODIES_ROOT = "right_shoulder_pitch_link"


def _stock():
    return mujoco.MjModel.from_xml_path(BI.ROBOTS["G1H"]["mjcf"])


def scene(dn=0.0, mu=1.0, soft=1.0):
    """Base G1H scene + desk + panel + the fingertip contract. dn: true surfaces shifted along their normals TOWARD the robot (m)
    relative to the declared geometry (perturbation); mu, soft: friction and solref time-constant scale (perturbations)."""
    os.makedirs(MODELS, exist_ok=True)
    path = f"{MODELS}/scene_dn{dn:+.3f}_mu{mu:.2f}_s{soft:.2f}" + ("" if CONTRACT_TAG == "H1" else f"_c{CONTRACT_TAG}") + ".xml"
    if os.path.exists(path): return path
    base = BI.ROBOTS["G1H"]["mjcf"]; ms = mujoco.MjSpec.from_file(base)
    ms.meshdir = os.path.join(os.path.dirname(base), ms.meshdir or "assets") if not os.path.isabs(ms.meshdir or "") else ms.meshdir
    if ms.texturedir and not os.path.isabs(ms.texturedir): ms.texturedir = os.path.join(os.path.dirname(base), ms.texturedir)
    D = DESK; P = PANEL
    g = ms.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(D["x1"]-D["x0"])/2, (D["y1"]-D["y0"])/2, D["th"]/2],
                              pos=[(D["x0"]+D["x1"])/2, (D["y0"]+D["y1"])/2, D["top"] + dn - D["th"]/2], rgba=[0.62, 0.48, 0.33, 1])
    g = ms.worldbody.add_geom(name="panel", type=mujoco.mjtGeom.mjGEOM_BOX, size=[P["th"]/2, (D["y1"]-D["y0"])/2, (P["z1"]-P["z0"])/2],
                              pos=[P["x"] - dn + P["th"]/2, (D["y0"]+D["y1"])/2, (P["z0"]+P["z1"])/2], rgba=[0.85, 0.85, 0.8, 1])
    tipg = None
    for b in ms.bodies:
        if b.name == TIP_BODY:
            for gg in b.geoms:
                if gg.contype or gg.conaffinity:
                    if gg.group == 3: tipg = gg
    assert tipg is not None; tipg.name = "r_index_tip"
    ms.add_exclude(bodyname1=TIP_BODY, bodyname2="world")
    for s in ("table", "panel"):
        p = ms.add_pair(name=f"tip_{s}", geomname1="r_index_tip", geomname2=s); p.condim = CONTACT["condim"]
        p.friction = [mu*CONTACT["friction"][0], mu*CONTACT["friction"][1]] + CONTACT["friction"][2:]
        p.solref = [soft*CONTACT["solref"][0], CONTACT["solref"][1]]; p.solimp = CONTACT["solimp"]
    ms.compile(); open(path, "w").write(ms.to_xml()); return path


def verify_ratings(m):
    """Runtime ceilings must equal the stock model's declared limits (no fallback): body actuators = jnt_actfrcrange, finger
    servos = the stock actuator forcerange + gains. Returns the table it checked."""
    st = _stock(); out = {}
    for a in range(m.nu):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])); js = mujoco.mj_name2id(st, mujoco.mjtObj.mjOBJ_JOINT, n)
        jm = int(m.actuator_trnid[a][0]); decl = float(st.jnt_actfrcrange[js][1])
        run = float(m.jnt_actfrcrange[jm][1]) if "hand" in n else float(m.actuator_forcerange[a][1])     # hand servos: the joint-level actuatorfrcrange clips them (stock)
        if "hand" in n: assert m.jnt_actfrclimited[jm], n
        assert abs(decl - run) < 1e-9, (n, decl, run); out[n] = run
        if "hand" in n:
            as_ = mujoco.mj_name2id(st, mujoco.mjtObj.mjOBJ_ACTUATOR, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a))
            assert np.allclose(m.actuator_gainprm[a][:3], st.actuator_gainprm[as_][:3]) and np.allclose(m.actuator_biasprm[a][:3], st.actuator_biasprm[as_][:3]), n
    return out


def make_plant(dt, pert=None):
    """FRESH plant at dt. pert: dict(dn, mu, soft, noise (rad, start-joint noise sd), seed, mass (link-mass scale))."""
    pert = pert or {}; path = scene(pert.get("dn", 0.0), pert.get("mu", 1.0), pert.get("soft", 1.0))
    cfg = BI.ROBOTS["G1H"]; old = cfg["mjcf"]; cfg["mjcf"] = path
    try: S = BI._build(None, {}, "G1H")
    finally: cfg["mjcf"] = old
    m = S["m"]
    if pert.get("mass"): m.body_mass[1:] *= pert["mass"]; m.body_inertia[1:] *= pert["mass"]
    BI.apply_dt(S, dt); BI.settle(S)
    # restore the STOCK finger servos (apply_dt rebuilt every held actuator, fingers included, as kp = I_eff/dt^2: dt-dependent)
    st = _stock()
    for a in range(m.nu):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a); as_ = mujoco.mj_name2id(st, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)
        if "hand" in nm:
            for k in ("actuator_gaintype", "actuator_biastype", "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "actuator_forcerange", "actuator_ctrllimited", "actuator_forcelimited"):
                getattr(m, k)[a] = getattr(st, k)[as_]
        else: BI._as_motor(m, a, float(st.jnt_actfrcrange[int(m.actuator_trnid[a][0])][1]))
    S["ratings"] = verify_ratings(m)
    S["tip_g"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_index_tip"); S["surf"] = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, s) for s in ("table", "panel")}
    S["pert"] = pert; S["dt"] = dt
    if pert.get("noise"):
        rng = np.random.default_rng(pert.get("seed", 0)); q = np.array(S["q_settled"]); legs = [m.jnt_qposadr[j] for j in range(1, m.njnt) if any(w in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "") for w in ("waist", "shoulder", "elbow", "wrist"))]
        q[legs] += rng.normal(0, pert["noise"], len(legs)); S["q_start"] = q
    if os.environ.get("FP_SEED") is not None:     # seeded replicate: the H2 1 nm start offset, 1e-9 x U(seed) on every qpos
        sd = int(os.environ["FP_SEED"]); S["q_start"] = np.array(S.get("q_start", S["q_settled"])) + 1e-9*float(np.random.default_rng(sd).random()); S["start_seed"] = sd
    return S


# ------------------------------------------------------------------ kinematics
class Kin:
    def __init__(self, m):
        self.m = m; self.d = mujoco.MjData(m)
        self.tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TIP_BODY)
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_index_tip"); mid = int(m.geom_dataid[g])
        V = np.array(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]], float)
        Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g]); self.V = V @ Rg.reshape(3, 3).T + m.geom_pos[g]     # hull vertices, link frame
        self.jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in IKJ]
        self.dof = np.array([int(m.jnt_dofadr[j]) for j in self.jid]); self.qad = np.array([int(m.jnt_qposadr[j]) for j in self.jid])
        self.lo = m.jnt_range[self.jid, 0] + 0.03; self.hi = m.jnt_range[self.jid, 1] - 0.03; self.lo[0] = max(self.lo[0], -WAIST_YAW_MAX); self.hi[0] = min(self.hi[0], WAIST_YAW_MAX)
        self.lo[6] = max(self.lo[6], -WRIST_PITCH_MAX); self.hi[6] = min(self.hi[6], WRIST_PITCH_MAX)
        self.fq = {n: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in FINGERS}
        self.jp = np.zeros((3, m.nv)); self.jr = np.zeros((3, m.nv))
        ax = self.V[np.argmax(self.V[:, 0])]; self.axis_local = np.array([1.0, 0, 0])     # distal axis = link x (finger extends along +x)

    def fwd(self, q):
        self.d.qpos[:] = q; mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)

    def support(self, u):
        """Support point of the tip hull along world direction u (the first point to touch a surface approached along u)."""
        R = self.d.xmat[self.tb].reshape(3, 3); vw = self.V @ R.T; i = int(np.argmax(vw @ u)); return self.d.xpos[self.tb] + vw[i], self.V[i]

    def axis(self):
        return self.d.xmat[self.tb].reshape(3, 3) @ self.axis_local

    def jac(self, p):
        mujoco.mj_jac(self.m, self.d, self.jp, self.jr, p, self.tb); return self.jp[:, self.dof].copy(), self.jr[:, self.dof].copy()


W_WAIST = 0.3          # waist-yaw column weight in the IK (sqrt of the inverse cost)
WAIST_YAW_MAX = 0.6    # rad, IK range for the waist yaw (trunk turn)
WRIST_PITCH_MAX = 9.0
WP_RUN = 1.45          # rad, runtime wrist-pitch bound for the IK: the wrist-roll and wrist-yaw links touch at |pitch| ~ 1.56 (seen at a 3 cm standoff)


def ik_step(K, q, p_star, u, a_star, w_a=0.3, q_nom=None, lam=1e-4, k_post=0.1, step=1.0, dq_max=None):
    """One damped-LS step on (support point along u -> p_star, distal axis -> a_star) over IKJ, posture (q_nom) in the null space
    (waist yaw weighted 5x: the trunk turns only when the arm needs it); returns the new q (ranges clipped)."""
    K.fwd(q); p, _ = K.support(u); a = K.axis(); Jp, Jr = K.jac(p)
    e = np.concatenate([p_star - p, w_a*np.cross(a, a_star)]); J = np.vstack([Jp, w_a*Jr])
    Sw = np.ones(len(K.qad)); Sw[0] = W_WAIST                                  # weighted least norm: the trunk (waist yaw) is expensive
    Js = J*Sw[None, :]; Jpinv = Sw[:, None]*(Js.T @ np.linalg.inv(Js @ Js.T + lam*np.eye(J.shape[0]))); dq = Jpinv @ e
    if q_nom is not None:
        wpost = np.ones(len(K.qad)); wpost[0] = 5.0
        dq += (np.eye(len(K.qad)) - Jpinv @ J) @ (k_post*wpost*(q_nom - q[K.qad]))
    dq = step*dq
    if dq_max is not None: dq = np.clip(dq, -dq_max, dq_max)
    q = q.copy(); q[K.qad] = np.clip(q[K.qad] + dq, K.lo, K.hi); return q


def ik(K, q0, p_star, u, a_star, iters=200, **kw):
    q = q0.copy()
    for _ in range(iters): q = ik_step(K, q, p_star, u, a_star, **kw)
    K.fwd(q); p, _ = K.support(u); a = K.axis()
    return q, float(np.linalg.norm(p_star - p)), float(np.degrees(np.arccos(np.clip(a @ a_star, -1, 1))))


def surfaces():
    """(name, outward normal n, plane point) of the DECLARED surfaces."""
    return {"table": (np.array([0, 0, 1.0]), np.array([0.3, 0, DESK["top"]])), "panel": (np.array([-1.0, 0, 0]), np.array([PANEL["x"], 0, 1.0]))}


def pointing_axis(surf, tgt, tilt):
    """Desired distal axis: into the surface (-n), tilted by `tilt` rad toward the shoulder side (a pointing finger leans back toward
    the body a little; straight -n on the table near the body needs an extreme wrist)."""
    n, _ = surfaces()[surf]; a = -n.copy()
    sh = np.array([0.025, -0.10, 1.05]); v = sh - tgt; v -= (v @ n)*n
    if np.linalg.norm(v) > 1e-6 and tilt > 0: a = np.cos(tilt)*a - np.sin(tilt)*v/np.linalg.norm(v)
    return a/np.linalg.norm(a)


def hand_clear(K, q, surf, tip_p):
    """Smallest height above the surface plane of any right-hand/forearm collision geom other than the tip (geom AABB in world
    via its rbound-free extent): a pointing pose must keep every other part > 10 mm off the surface."""
    m = K.m; d = K.d; n, p0 = surfaces()[surf]; K.fwd(q); mujoco.mj_forward(m, d) if False else None
    best = 1e9; tipg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_index_tip"); root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_elbow_link")
    for g in range(m.ngeom):
        if g == tipg or not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
        b = int(m.geom_bodyid[g]); x = b; under = False
        while x > 0:
            if x == root: under = True; break
            x = int(m.body_parentid[x])
        if not under: continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g]); V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            W = d.geom_xpos[g] + V @ d.geom_xmat[g].reshape(3, 3).T
        else: W = d.geom_xpos[g][None]
        best = min(best, float(np.min((W - p0) @ n)))
    return best - float((tip_p - p0) @ n)


# ------------------------------------------------------------------ targets (declared up front from the kinematic reachable set)
def arm_collisions(K, q, tol=0.003, tip=False):
    """Contacts (dist < tol) of any right-arm geom other than the tip with anything, in the kinematic pose q (the scan's
    collision gate: elbow/forearm/hand into the panel, the table or the robot's own body)."""
    m = K.m; d = K.d; d.qpos[:] = q; mujoco.mj_fwdPosition(m, d); root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ARM_BODIES_ROOT)
    tipg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_index_tip"); bad = []
    def in_arm(g):
        x = int(m.geom_bodyid[g])
        while x > 0:
            if x == root: return True
            x = int(m.body_parentid[x])
        return False
    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist > tol or (tipg in (c.geom1, c.geom2) and not tip): continue
        if in_arm(c.geom1) or in_arm(c.geom2):
            if in_arm(c.geom1) and in_arm(c.geom2) and abs(int(m.geom_bodyid[c.geom1]) - int(m.geom_bodyid[c.geom2])) <= 1: continue
            bad.append((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or "world"))
    return bad


def start_pose(S, K):
    q0 = np.array(S["q_settled"])
    for n_, v in POINT_HAND.items(): q0[K.fq[n_]] = v
    q0[K.fq["right_hand_index_0_joint"]] = 0.10; q0[K.fq["right_hand_index_1_joint"]] = 0.10
    return q0


def nominal_pose(K, q0):
    """Posture prior for the null space: the IK pose pointing at the CENTRE of the panel band at z 1.0 with a 0.35 rad tilt
    (the 'ready to point' arm: elbow bent, hand in front of the chest), reached by continuation from the hanging arm."""
    p = np.array([PANEL["x"] - 0.06, -0.20, 0.95]); q = q0.copy()
    for w in np.linspace(0, 1, 6)[1:]:
        K.fwd(q0); pa, _ = K.support(np.array([1.0, 0, 0])); pt = (1 - w)*pa + w*p
        q, e, _ = ik(K, q, pt, np.array([1.0, 0, 0]), pointing_axis("panel", p, 0.35), iters=60, q_nom=q0[K.qad])
    return q


def reach_scan(tilts=(0.0, 0.35, 0.6), step=0.03):
    """Kinematic reachable set on both surfaces with the pointing hand: a grid point is REACHABLE when some declared tilt gives
    IK error < 1 mm, axis error < 10 deg, joints inside range - 0.03, every other hand/forearm geom >= 10 mm off the surface, and
    no right-arm geom (tip excluded) within 3 mm of anything (panel, table, own body). IK seeded at the nominal pointing pose."""
    S = make_plant(core.DT_OPT); m = S["m"]; K = Kin(m); q0 = start_pose(S, K); qn = nominal_pose(K, q0); q_nom = qn[K.qad].copy(); out = {}
    grids = {"table": [(x, y, DESK["top"]) for x in np.arange(DESK["x0"] + 0.03, DESK["x1"] - 0.03 + 1e-9, step) for y in np.arange(-0.45, 0.10 + 1e-9, step)],
             "panel": [(PANEL["x"], y, z) for y in np.arange(-0.45, 0.10 + 1e-9, step) for z in np.arange(DESK["top"] + 0.06, PANEL["z1"] - 0.02 + 1e-9, step)]}
    for surf, pts in grids.items():
        n, _ = surfaces()[surf]; res = []
        for p in pts:
            p = np.array(p); ok = None; why = []
            for tl, wy in [(t_, w_) for w_ in (0.0, 0.5) for t_ in tilts]:      # second pass: trunk turned 0.5 rad toward the target side (waist yaw prior)
                qn_ = qn.copy(); qn_[K.qad[0]] += wy; qnn = q_nom.copy(); qnn[0] += wy
                a = pointing_axis(surf, p, tl); qs, e_p, e_a = ik(K, qn_, p, -n, a, iters=150, q_nom=qnn)
                if not (e_p < 1e-3 and e_a < 10): why.append(f"ik{e_p*1e3:.0f}mm"); continue
                K.fwd(qs); tp, _ = K.support(-n); cl = hand_clear(K, qs, surf, tp)
                if cl < 0.010: why.append(f"clear{cl*1e3:.0f}"); continue
                bad = arm_collisions(K, qs)
                if bad: why.append(f"coll:{bad[0][0]}-{bad[0][1]}"); continue
                ok = dict(tilt=tl, waist_prior=wy, clear=cl, q=qs[K.qad].tolist()); break
            res.append(dict(p=p.tolist(), ok=ok is not None, why=why, **({} if ok is None else ok)))
        out[surf] = res
        print(surf, sum(r["ok"] for r in res), "/", len(res), flush=True)
    json.dump(dict(q_nom=q_nom.tolist(), **out), open(f"{OUT}/reach_scan.json", "w")); return out


def choose_targets(scan, k=8, margin=1):
    """8 targets per surface spread over the reachable set: farthest-point sampling over grid points whose 8-neighbourhood
    (margin rings) is reachable too (interior points: a target on the reach boundary has no tolerance)."""
    T = {}
    for surf, res in scan.items():
        if surf == "q_nom": continue
        P = np.array([r["p"] for r in res]); ok = np.array([r["ok"] for r in res]); step = 0.03
        inner = []
        for i, p in enumerate(P):
            if not ok[i]: continue
            nb = [j for j in range(len(P)) if np.max(np.abs(P[j] - p)) <= margin*step + 1e-6]
            if all(ok[j] for j in nb) and len(nb) >= (2*margin + 1)**2: inner.append(i)
        C = P[inner]; c0 = C.mean(0); sel = [int(np.argmax(np.linalg.norm(C - c0, axis=1)))]
        while len(sel) < k:
            dmin = np.min(np.linalg.norm(C[:, None] - C[sel][None], axis=2), axis=1); sel.append(int(np.argmax(dmin)))
        pts = C[sel]
        # visiting order: nearest-neighbour tour from the point closest to the robot's hand side
        order = [int(np.argmin(np.linalg.norm(pts - np.array([0.25, -0.25, 0.8]), axis=1)))]
        while len(order) < k:
            rest = [i for i in range(k) if i not in order]; order.append(min(rest, key=lambda i: np.linalg.norm(pts[i] - pts[order[-1]])))
        T[surf] = [[round(float(v), 3) for v in pts[i]] for i in order]
    return T


# ------------------------------------------------------------------ dynamics: the pointing controller on the true contact
PAR0 = dict(v_scale=1.0, g_adm=15.0, k_int=6.0, qd_tr=1.0, f_det=F_DET)    # defaults stated before the search (spec-derived meaning)
PAR_BOUNDS = dict(v_scale=(0.3, 2.5), g_adm=(4.0, 40.0), k_int=(1.0, 20.0), qd_tr=(0.4, 2.0), f_det=(0.15, 0.8))
LIFT = 0.10; VIA_Z = 0.80   # m: lift off the previous surface along its normal before a transit; the first lift raises the hanging hand to VIA_Z
PATH_CLEAR = 0.02      # m: a planned joint path must keep every non-tip arm/hand geom 2 cm off the panel and the table
READY = [((0.18, -0.28, 0.90), (1, 0, -1)), ((0.25, -0.35, 1.00), (1, 0, 0)), ((0.30, -0.25, 0.95), (1, 0, -0.5)), ((0.20, -0.40, 0.85), (1, 0, -1)),
         ((0.28, -0.30, 0.82), (0, 0, -1)), ((0.32, -0.18, 1.05), (1, 0, 0))]     # READY via poses (support point, distal axis): tried in order when a direct path is not collision-free
RETRACT = 0.02         # m: retract along the normal after a touch (3 cm let the middle-finger knuckle graze the table on the table->panel transit)
U_SURF = 0.006         # m, declared surface-location uncertainty (slow zone = U_SURF + 3 mm)
STANCE_CAP = float(os.environ.get("FP_CAP", "30"))    # stance I_eff cap (x free-floating); boxjump2 used 100: with the fingertip pressing, 100 left a 10 Hz ankle-roll limit cycle (rms 0.47 rad/s)
QD_WAIST = 0.3         # rad/s peak waist-yaw speed in transits (a 0.5 rad trunk swing at 1 rad/s slipped the feet 2 cm)
QD_MAX = 1.5         # rad/s, command rate limit per joint (well under the spec omega_max)
STANDOFF = 0.03; V_FAST = 0.10; T_TIMEOUT = 6.0; T_PRESS = 3.0; T_SETTLE = 0.30
PERTS = {"P1": dict(dn=+0.005, noise=0.01, seed=1), "P2": dict(dn=-0.005, mu=0.7, noise=0.01, seed=2),
         "P3": dict(soft=2.0, noise=0.02, seed=3), "P4": dict(mass=1.05, mu=0.8, dn=+0.003, noise=0.01, seed=4)}
# FRESH held-out perturbations (declared 2026-10-20 after P1-P4 were used to choose between controller candidates; run once on the chosen one)
PERTS.update({"F1": dict(dn=+0.004, noise=0.015, seed=11), "F2": dict(dn=-0.004, mu=0.75, noise=0.01, seed=12),
              "F3": dict(soft=1.5, noise=0.015, seed=13), "F4": dict(mass=0.95, mu=0.85, dn=-0.002, noise=0.01, seed=14)})
# VERIFIER-declared perturbations (verify/vrun.py, 2026-10-20; never used by the construction): a second held-out set for the repair
PERTS.update({"V1": dict(dn=+0.003, mu=0.9, noise=0.012, seed=21), "V2": dict(soft=1.25, mass=1.03, noise=0.01, seed=22),
              "V3": dict(dn=-0.003, mu=0.8, noise=0.015, seed=23)})


def _minjerk(w):
    w = min(max(w, 0.0), 1.0); return w*w*w*(10 - 15*w + 6*w*w)


def _subtree(m, root_name):
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_name); out = set()
    for b in range(m.nbody):
        x = b
        while x > 0:
            if x == root: out.add(b); break
            x = int(m.body_parentid[x])
    return out


def rollout(S, targets, par=None, record=False, verbose=False):
    """Full 16-touch sequence on plant S. Returns dict(valid, reasons, touches=[...], technique, ...)."""
    par = dict(PAR0, **(par or {})); m = S["m"]; d = mujoco.MjData(m); dt = m.opt.timestep; K = Kin(m); K.lo[6] = max(K.lo[6], -WP_RUN); K.hi[6] = min(K.hi[6], WP_RUN)
    nu = m.nu; names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) for a in range(nu)]
    hand = np.array(["hand" in n for n in names]); body = ~hand
    qad = np.array([m.jnt_qposadr[int(m.actuator_trnid[a][0])] for a in range(nu)]); dof = np.array([m.jnt_dofadr[int(m.actuator_trnid[a][0])] for a in range(nu)])
    tq = np.array([S["ratings"][n] for n in names]); import yaml
    sp = yaml.safe_load(open(f"{ROOT}/spec/g1.yaml")); om = np.array([float(sp["joints"].get(n, {}).get("omega_max", {}).get("value", np.inf)) for n in names]); has_om = np.isfinite(om)
    # gains: w = 2/LAG on I_eff; stance joints (legs) on the contact-constrained I_eff (boxjump2 Body), capped 100x free
    w = 2.0/LAG; Minv = S["Minv_key"]; ieff = np.array([1.0/float(Minv[k, k]) for k in dof])
    dd = mujoco.MjData(m); dd.qpos[:] = S["q_settled"]; mujoco.mj_forward(m, dd); fb = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in BI.ROBOTS["G1H"]["foot_bodies"]]
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, M, dd.qM); Mi = np.linalg.inv(M); Js = []
    for b in fb:
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, dd, jp, jr, b); Js += [jp, jr]
    Jc = np.vstack(Js); Mc = Mi - Mi @ Jc.T @ np.linalg.solve(Jc @ Mi @ Jc.T, Jc @ Mi)
    leg = np.array([any(k in n for k in ("hip", "knee", "ankle")) for n in names])
    leg_q = np.zeros(m.nq - 7, bool)
    for j_ in range(1, m.njnt):
        if any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j_) or '') for k in ('hip', 'knee', 'ankle')): leg_q[m.jnt_qposadr[j_] - 7] = True
    ieff_st = np.clip(np.array([1.0/max(float(Mc[k, k]), 1e-9) for k in dof]), ieff, STANCE_CAP*ieff); ie = np.where(leg, ieff_st, ieff)
    kp = w*w*ie; kv = 2*w*ie; alpha = 1.0 - np.exp(-dt/LAG)
    # CONTACT-PHASE ARM IMPEDANCE: the right-arm servos (shoulder/elbow/wrist) run at s_arm x kp, sqrt(s_arm) x kv (same damping ratio)
    # from the guarded approach to the end of the press; at s_arm = 1 the lagged arm PD bounced on the table at ~50 Hz (target 2, 0.5 ms)
    s_arm = float(par.get("s_arm", 1.0)); rarm = np.array([n.startswith("right_") and any(k in n for k in ("shoulder", "elbow", "wrist")) for n in names])
    kp0 = kp.copy(); kv0 = kv.copy(); s_c = s_arm      # s_c: contact-phase arm impedance scale of the current touch (= s_arm unless the F1 law lowers it)
    # balance controller (stand mode, quasi-static gains as the reach task)
    ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy()
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fpts = BAL.foot_points(S); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(BAL.foot_xy(d_st, fpts[0]) + BAL.foot_xy(d_st, fpts[1]))
    # start: settled stance (+ start noise on the upper body), finger pre-shape commanded
    q0 = np.array(S.get("q_start", q_st)); d.qpos[:] = q0; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    q_hand_cmd = q_st[qad].copy(); q_pre = start_pose(S, K)
    hand_tgt = q_pre[qad].copy(); fing_lag = q_st[qad].copy()
    mujoco.mj_inverse(m, d); act = np.clip(d.qfrc_inverse[dof], -tq, tq)
    ff = np.zeros(nu); upper_ff = np.array([any(k in n for k in ("shoulder", "elbow", "wrist", "waist")) for n in names])
    nq_mask = np.array([n in par.get("diag_noquant", ()) for n in names])      # diagnostic only: joints read without the encoder quantum
    def servo(tgt_body):
        qm = np.where(leg | nq_mask, d.qpos[qad], np.round(d.qpos[qad]/ENC_RES)*ENC_RES); wq = d.qvel[dof]     # legs: motor-side resolution (see ENC note)
        u_ = np.clip(kp*(tgt_body - (qm + LAG*wq)) - kv*wq + ff, -tq, tq); act[:] += alpha*(u_ - act)
        frac = np.where(has_om, np.clip(1.0 - np.abs(wq)/np.where(has_om, om, 1.0), 0.0, 1.0), 1.0)
        return np.clip(act, -np.where(wq < 0, tq*frac, tq), np.where(wq > 0, tq*frac, tq))
    # pre-settle 1.0 s under this rollout's own law (balance controller on the legs, the start posture on the arms; not part of the trial)
    tgt_all = q0[qad].copy(); upper = np.array([any(k in n for k in ("shoulder", "elbow", "wrist")) or n == "waist_yaw_joint" for n in names])
    for k_ in range(int(1.0/dt)):
        if k_ % int(round(CTRL_DT/dt)) == 0: tg = ctl.targets(k_*dt - 1.0, d, True); tgt_all = np.where(upper, q0[qad], tg)
        c_ = servo(tgt_all); fing_lag += alpha*(q_st[qad] - fing_lag); d.ctrl[body] = c_[body]; d.ctrl[hand] = fing_lag[hand]; mujoco.mj_step(m, d)
    start_rest = float(np.max(np.abs(d.qvel[6:]))) < 0.05; d.time = 0.0
    # bookkeeping
    tipg = S["tip_g"]; surf_g = S["surf"]; floor = S["floor"]; foot_g = set(S["foot_geoms"])
    robot_b = _subtree(m, "pelvis"); rhand_b = _subtree(m, "right_wrist_yaw_link"); lhand_b = _subtree(m, "left_wrist_yaw_link")
    gb = m.geom_bodyid; is_robot = np.array([int(gb[g]) in robot_b for g in range(m.ngeom)]); is_rhand = np.array([int(gb[g]) in rhand_b for g in range(m.ngeom)]); is_lhand = np.array([int(gb[g]) in lhand_b for g in range(m.ngeom)])
    feet0 = [d.xpos[b].copy() for b in fb]; tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link"); pel0 = d.qpos[:3].copy()
    seq = [("table", np.array(t, float)) for t in targets["table"]] + [("panel", np.array(t, float)) for t in targets["panel"]]
    sfc = surfaces(); q_cmd = d.qpos.copy(); q_cmd[K.qad] = q0[K.qad]      # the command continues from the pre-settle targets (PD has no gravity feedforward: the measured, sagged pose would drop the arm)
    sc = json.load(open(f"{OUT}/reach_scan.json")); q_nom = np.array(sc["q_nom"]); q_nom[0] = 0.0; q_nom[2] = -0.25     # posture prior: trunk square to the desk, upper arm abducted (the scan prior's +0.17 roll pressed the shoulder-yaw link into the torso on the way up)
    # phase machine: joint-space transits between IK-planned standoff poses, Cartesian (per-tick DLS) for settle / approach / press / retract
    i_t = -1; F_f = 0.0; c_int = np.zeros(3); touches = []; forb = []; tilt_max = 0.0; foot_trav = 0.0; u = np.array([0, 0, -1.0]); n_ = -u
    tick = int(round(CTRL_DT/dt)); s_adm = 0.0; dvec = None; cur = None; t = 0.0; n_steps = int(400.0/dt); rec = []; p_des = None; a_des = None
    tgt_body = tgt_all.copy(); k_step = 0; mujoco.mj_forward(m, d); feet0 = [d.xpos[b].copy() for b in fb]; done = False; fail = None
    st = dict(i=-1); forb_keys = set(); stray = dict(n=0, F_max=0.0, F_ret_max=0.0, first=None); cur_fail = []
    def plan_joint(p_goal_, u_, a_, q_from, q_seed=None, qn=None):
        q_s = q_from.copy()
        if q_seed is not None: q_s[K.qad] = q_seed                     # seed: the declared reachable pose of this target (scan)
        qg, e_p, e_a = ik(K, q_s, p_goal_ + c_int, u_, a_, iters=200, q_nom=q_nom if qn is None else qn)
        dq_ = np.abs(qg[K.qad] - q_from[K.qad]); dq_[0] *= 1.0/QD_WAIST          # the trunk turns at most QD_WAIST (its reaction yaws the feet)
        return qg[K.qad].copy(), max(0.6, 1.875*float(np.max(dq_))), e_p
    def seg_T(qa, qb):
        dq_ = np.abs(qb - qa); dq_[0] *= 1.0/QD_WAIST; return max(0.5, 1.875*float(np.max(dq_))/par["qd_tr"])
    def path_free(qs):
        """Kinematic check of a joint-space path (25 samples per segment, fingers at the pointing pre-shape, measured base)."""
        qk = q_cmd.copy(); qk[[K.fq[f] for f in FINGERS]] = q_pre[[K.fq[f] for f in FINGERS]]; sg = list(S["surf"].values()); mg0 = m.geom_margin[sg].copy(); m.geom_margin[sg] = PATH_CLEAR
        try:
            for qa, qb in zip(qs[:-1], qs[1:]):
                for w_ in np.linspace(0, 1, 25):
                    qk[K.qad] = qa + w_*(qb - qa)
                    bc = arm_collisions(K, qk, tol=PATH_CLEAR, tip=True)
                    if bc:
                        st.setdefault("pf_log", []).append((st["i"], len(qs), float(w_), bc[:3])); return False
            return True
        finally: m.geom_margin[sg] = mg0
    def start_next():
        """Next target: IK pose at the standoff point (seeded by the declared scan pose), reached by a joint-space min-jerk path;
        if that path is not collision-free (kinematic check), it goes through the READY pose (hand raised in front of the chest)."""
        st["i"] += 1
        if st["i"] >= len(seq): return None
        surf, tgt = seq[st["i"]]; n_ = sfc[surf][0]; r_ = [r for r in sc[surf] if np.allclose(r["p"], tgt, atol=1e-6)][0]; a_tgt = pointing_axis(surf, tgt, r_["tilt"])
        qn_t = q_nom.copy(); qn_t[0] = r_["q"][0]; st["q_nom_t"] = qn_t       # posture prior for this target: the declared pose's trunk turn
        p_goal = tgt + n_*STANDOFF; qa0 = q_cmd[K.qad].copy(); qa1, _, e_p = plan_joint(p_goal, -n_, a_tgt, q_cmd, np.array(r_["q"]), qn_t)
        # candidate paths: direct; lift off the previous surface + pre-approach 10 cm out on the new normal; the same through READY
        K.fwd(q_cmd); n_prev = st.get("n_prev", np.array([0, 0, 1.0])); p0, _ = K.support(-n_prev); a0 = K.axis()
        lift = LIFT if st["i"] > 0 else max(0.0, VIA_Z - p0[2])
        q_l, _, _ = ik(K, q_cmd.copy(), p0 + n_prev*lift, -n_prev, a0, iters=150, q_nom=q_nom)
        qs_ = q_cmd.copy(); qs_[K.qad] = qa1; q_a, _, _ = ik(K, qs_, p_goal + n_*0.10, -n_, a_tgt, iters=150, q_nom=qn_t)
        cands = [[qa0, qa1], [qa0, q_l[K.qad], q_a[K.qad], qa1]] + [[qa0, q_l[K.qad], qr_, q_a[K.qad], qa1] for qr_ in q_readys] + [[qa0, qr_, qa1] for qr_ in q_readys]
        Q = None; free = False; poly = False; h_used = None
        for ci_, Qc in enumerate(cands):
            if path_free(Qc): Q = Qc; free = True; break
        via = ci_ if free else -1
        if not free:
            # REPAIR (2026-10-20, after the physics verifier found the old fallback ran a colliding path): CARTESIAN-CLEARANCE TRANSIT.
            # The support point is carried along a straight line between the point h off the previous surface and the point h off the
            # new one, every waypoint pushed out to >= h from BOTH declared surfaces, the pointing axis blended; IK by continuation
            # (posture prior: the new target's, with its trunk turn BLENDED from the current waist yaw along the path, so the trunk
            # turns with the hand instead of first; a trunk turned ahead of the hand folded the shoulder roll into the torso), a joint-space
            # polyline through the dense waypoints, timed as ONE min-jerk on its (waist-weighted) L-inf length. Clearance ladder
            # h = LIFT, 0.75 LIFT, 0.5 LIFT (>= PATH_CLEAR + 3 cm), 1.5 LIFT, 2 LIFT: pulling far back off a high panel point folds the
            # arm into the body, so the ladder also goes down. Same construction for every target.
            for h_ in (LIFT, 0.75*LIFT, 0.5*LIFT, 1.5*LIFT, 2.0*LIFT):
                Qc = cart_path(p0, n_prev, a0, p_goal, n_, a_tgt, qa1, h_, qn_t)
                if Qc is not None and path_free(Qc): Q = Qc; free = True; poly = True; via = 100 + int(round(h_*100)); h_used = h_; break
        st["n_prev"] = n_
        if not free: cur_fail.append(dict(i=st["i"], why=st.get("pf_log", [])[-12:], q_cmd=q_cmd.tolist(), p0=p0.tolist(), n_prev=n_prev.tolist(), a0=a0.tolist(), qa1=qa1.tolist(), p_goal=p_goal.tolist(), qn_t=qn_t.tolist()))
        if not free:
            # REPAIR, last resort: bidirectional RRT-connect in the 8-D waist+arm joint space on the SAME kinematic checker
            # (every non-tip arm/hand geom and the tip PATH_CLEAR off both surfaces, no self-penetration), waist confined to the
            # endpoints' span +- 0.1 rad (trunk swings slip the feet), seeded by the target index (reproducible), shortcut-smoothed.
            Qc = rrt_connect(qa0, qa1, seed=1000 + st["i"])
            if Qc is not None: Q = Qc; free = True; poly = True; via = 200
        st["pf_log"] = []
        if not free:      # no collision-free transit exists in this construction: the run FAILS here rather than strike the surface
            return dict(surf=surf, tgt=tgt, n=n_, u=-n_, a_tgt=a_tgt, p_goal=p_goal, Q=None, Ts=[], T=0.0, ik_err=e_p, via=-1, path_free=False, poly=False)
        if poly:
            L = 0.0
            for a, b in zip(Q[:-1], Q[1:]):
                dq_ = np.abs(b - a); dq_[0] *= 1.0/QD_WAIST; L += float(np.max(dq_))
            Ts = [max(1.0, 1.875*L/par["qd_tr"])]
        else: Ts = [seg_T(a, b) for a, b in zip(Q[:-1], Q[1:])]
        return dict(surf=surf, tgt=tgt, n=n_, u=-n_, a_tgt=a_tgt, p_goal=p_goal, Q=Q, Ts=Ts, T=float(sum(Ts)), ik_err=e_p, via=via, path_free=free, poly=poly, h_clear=h_used)
    def rrt_connect(qa, qb, seed, iters=4000, eps=0.10, res=0.02):
        rng = np.random.default_rng(seed); qk = q_cmd.copy(); qk[[K.fq[f] for f in FINGERS]] = q_pre[[K.fq[f] for f in FINGERS]]
        sg = list(S["surf"].values()); mg0 = m.geom_margin[sg].copy(); m.geom_margin[sg] = PATH_CLEAR
        lo = np.maximum(K.lo, np.minimum(qa, qb) - 0.8); hi = np.minimum(K.hi, np.maximum(qa, qb) + 0.8)
        lo[0] = max(K.lo[0], min(qa[0], qb[0]) - 0.1); hi[0] = min(K.hi[0], max(qa[0], qb[0]) + 0.1)
        def ok(q):
            qk[K.qad] = q; return not arm_collisions(K, qk, tol=PATH_CLEAR, tip=True)
        def seg_ok(a, b):
            n = max(1, int(np.ceil(np.max(np.abs(b - a))/res)))
            return all(ok(a + w_*(b - a)) for w_ in np.linspace(0, 1, n + 1)[1:])
        def extend(T, P, x):
            k = int(np.argmin([np.max(np.abs(v - x)) for v in T])); v = T[k]; dv = x - v; L = np.max(np.abs(dv))
            y = x if L <= eps else v + dv*eps/L
            if seg_ok(v, y): T.append(y); P.append(k); return len(T) - 1, np.allclose(y, x)
            return None, False
        try:
            if not ok(qb): return None          # the root qa (just retracted) is where the arm already is
            Ta, Pa, Tb, Pb = [qa.copy()], [-1], [qb.copy()], [-1]; A, B = (Ta, Pa), (Tb, Pb); path = None
            for it in range(iters):
                x = qb.copy() if rng.random() < 0.1 else lo + rng.random(len(lo))*(hi - lo)
                ka, _ = extend(A[0], A[1], x)
                if ka is not None:
                    tgt_ = A[0][ka]; kb = None
                    while True:
                        kb_, reached = extend(B[0], B[1], tgt_)
                        if kb_ is None: break
                        kb = kb_
                        if reached: break
                    if kb is not None and np.allclose(B[0][kb], tgt_):
                        def chain(T, P, k):
                            out = []
                            while k >= 0: out.append(T[k]); k = P[k]
                            return out
                        pa_ = chain(A[0], A[1], ka)[::-1]; pb_ = chain(B[0], B[1], kb)
                        path = pa_ + pb_[1:]
                        if A[0] is Tb: path = path[::-1]
                        break
                A, B = B, A
            if path is None: return None
            for _ in range(150):           # shortcut smoothing
                if len(path) <= 2: break
                i_, j_ = sorted(rng.choice(len(path), 2, replace=False))
                if j_ - i_ > 1 and seg_ok(path[i_], path[j_]): path = path[:i_ + 1] + path[j_:]
            return [np.array(v) for v in path]
        finally: m.geom_margin[sg] = mg0
    def cart_path(p0, n0, a0, p_goal_, n1, a1, qa1, h_, qn, step=0.03):
        A = p0 + n0*h_; B = p_goal_ + n1*h_
        pts = [p0 + n0*s_ for s_ in np.linspace(STANDOFF, h_, max(2, int(np.ceil((h_ - STANDOFF)/step)) + 1))[1:]]
        nl = max(2, int(np.ceil(np.linalg.norm(B - A)/step)) + 1)
        for w_ in np.linspace(0, 1, nl)[1:]:
            x = A + w_*(B - A)
            for (nn, pp0) in sfc.values(): x = x + max(0.0, h_ - float((x - pp0) @ nn))*nn
            pts.append(x)
        pts += [p_goal_ + n1*s_ for s_ in np.linspace(h_, STANDOFF, max(2, int(np.ceil((h_ - STANDOFF)/step)) + 1))[1:-1]]
        qk = q_cmd.copy(); Q_ = [q_cmd[K.qad].copy()]; N = len(pts); wy0 = float(q_cmd[K.qad][0]); qn_ = qn.copy()
        for k_, x in enumerate(pts):
            w_ = (k_ + 1)/N; a_ = (1 - w_)*a0 + w_*a1; a_ /= np.linalg.norm(a_); u_ = -n0 if w_ < 0.5 else -n1
            qn_[0] = (1 - w_)*wy0 + w_*qn[0]
            qk, e_, _ = ik(K, qk.copy(), x, u_, a_, iters=80, q_nom=qn_)
            if e_ > 0.01: return None
            Q_.append(qk[K.qad].copy())
        Q_.append(qa1.copy()); return Q_
    def jpath(P, tt):
        if P.get("poly"):          # one min-jerk along the joint polyline's waist-weighted L-inf length
            Q_ = P["Q"]; ls = [0.0]
            for a, b in zip(Q_[:-1], Q_[1:]):
                dq_ = np.abs(b - a); dq_[0] *= 1.0/QD_WAIST; ls.append(ls[-1] + float(np.max(dq_)))
            s_ = _minjerk(min(1.0, tt/P["T"]))*ls[-1]; k_ = int(np.searchsorted(ls, s_, side="right")) - 1; k_ = min(max(k_, 0), len(Q_) - 2)
            seg = max(ls[k_ + 1] - ls[k_], 1e-12); return Q_[k_] + (s_ - ls[k_])/seg*(Q_[k_ + 1] - Q_[k_])
        acc_ = 0.0
        for a, b, T_ in zip(P["Q"][:-1], P["Q"][1:], P["Ts"]):
            if tt <= acc_ + T_: return a + _minjerk((tt - acc_)/T_)*(b - a)
            acc_ += T_
        return P["Q"][-1]
    def begin(P, t):
        return dict(i=st["i"], surf=P["surf"], tgt=P["tgt"].tolist(), t0=t, t_contact=None, F_raw_max=0.0, F_f_max=0.0, ok=False, ik_plan_err=P["ik_err"], via_ready=P["via"], path_free=P["path_free"], h_clear=P.get("h_clear"), T_transit_plan=P["T"])
    # READY pose: support point (0.18, -0.28, 0.90) pointing forward-down 45 deg, seeded by the posture prior
    qr = q_cmd.copy(); qr[K.qad] = q_nom; qr[[K.fq[f] for f in FINGERS]] = q_pre[[K.fq[f] for f in FINGERS]]
    q_readys = []
    for p_r, a_r in READY:
        a_r = np.asarray(a_r, float)/np.linalg.norm(a_r); qr_, e_r, _ = ik(K, qr.copy(), np.asarray(p_r), a_r, a_r, iters=300, q_nom=q_nom)
        if e_r < 0.01 and not arm_collisions(K, qr_, tol=0.0): q_readys.append(qr_[K.qad].copy())
    if par.get("stand_only"): ph = "stand"; T_ph = float(par["stand_only"]); qa0 = q_cmd[K.qad].copy(); qa1 = qa0.copy()
    else:
        P = start_next(); surf, tgt, n_, u, a_tgt, p_goal, T_ph = P["surf"], P["tgt"], P["n"], P["u"], P["a_tgt"], P["p_goal"], P["T"]; ph = "transit"; i_t = 0; cur = begin(P, 0.0)
        if P["Q"] is None: fail = "no collision-free transit to target 0"; done = True
    T_via = 1.0; t_ph = 0.0
    while k_step < n_steps and not done:
        t = k_step*dt
        # ---- raw tip force (every step) ----
        G = d.contact.geom[:d.ncon] if d.ncon else np.zeros((0, 2), int); F_raw = 0.0; cp = np.zeros(3)
        if d.ncon:
            rows = np.where((G[:, 0] == tipg) | (G[:, 1] == tipg))[0]
            for r_ in rows:
                f6 = np.zeros(6); mujoco.mj_contactForce(m, d, int(r_), f6); F_raw += f6[0]; cp += f6[0]*d.contact.pos[r_]
            # forbidden: a robot geom (not the tip) touching anything except foot-floor; intra-right-hand pairs allowed
            for (g1, g2) in G:
                if g1 == tipg or g2 == tipg: continue
                r1, r2 = is_robot[g1], is_robot[g2]
                if not (r1 or r2): continue
                if (g1 in foot_g and g2 == floor) or (g2 in foot_g and g1 == floor): continue
                if (is_rhand[g1] and is_rhand[g2]) or (is_lhand[g1] and is_lhand[g2]): continue      # finger-on-own-hand contacts (stock, internal)
                key = (int(g1), int(g2))
                if key not in forb_keys and len(forb) < 20:
                    forb_keys.add(key); forb.append((round(t, 3), ph, i_t, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g1)) or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(gb[g1])), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g2)) or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(gb[g2])), np.round(d.qpos[K.qad], 2).tolist()))
        # STRAY-TIP GATE (repair): any tip contact outside the touch window (guarded slow approach, press, retract) is an unintended strike
        if par.get("efc_probe") and F_raw > 0 and cur is not None and len(cur.setdefault("efc", [])) < 3:      # diagnostic: constraint rows of the tip contact
            for r_ in rows:
                a0_, dim_ = int(d.contact.efc_address[r_]), int(d.contact.dim[r_]); nr_ = 2*(dim_ - 1) if m.opt.cone == 0 else dim_
                Jr = np.zeros((nr_, m.nv)); mujoco.mj_mulM  # placeholder
                Jr = d.efc_J.reshape(-1, m.nv)[a0_:a0_ + nr_] if d.efc_J.size == d.nefc*m.nv else None
                if Jr is not None:
                    MiJ_ = np.zeros_like(Jr); mujoco.mj_solveM(m, d, MiJ_, Jr); A_ = Jr @ MiJ_.T
                    cur["efc"].append(dict(t=round(t, 4), dim=dim_, A=np.round(np.diag(A_), 4).tolist(), Asum=round(float(A_.sum()), 4), R=np.round(d.efc_R[a0_:a0_ + nr_], 5).tolist(), aref=np.round(d.efc_aref[a0_:a0_ + nr_], 4).tolist(),
                                           vel=np.round(d.efc_vel[a0_:a0_ + nr_], 5).tolist(), f=np.round(d.efc_force[a0_:a0_ + nr_], 3).tolist(), F=round(F_raw, 3), pos=np.round(d.efc_pos[a0_:a0_ + nr_], 6).tolist()))
        if F_raw > 0 and ph == "slow" and cur is not None and "v_td" not in cur:      # diagnostic: actual tip velocity along -n at first contact
            v6 = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, tipg, v6, 0); cur["v_td"] = round(float(-(v6[3:] @ n_)), 5)
            if par.get("diag_imp"):          # impact law check: F = b_c * cone(Lambda v) with Lambda the 3x3 tip operational-space inertia
                pc_ = d.contact.pos[rows[0]].copy(); Jt_ = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, Jt_, None, pc_, int(gb[tipg])); MiJt = np.zeros((3, m.nv)); mujoco.mj_solveM(m, d, MiJt, Jt_)
                Lam = np.linalg.inv(Jt_ @ MiJt.T); vt_ = Jt_ @ d.qvel; fv = Lam @ (-vt_)       # force that arrests the tip velocity in unit time
                t1_ = np.cross(n_, [0, 1.0, 0]) if abs(n_[1]) < 0.9 else np.cross(n_, [1.0, 0, 0]); t1_ /= np.linalg.norm(t1_); t2_ = np.cross(n_, t1_)
                cur["a_free_n"] = round(float(-(Jt_ @ d.qacc_smooth) @ n_), 3)
                cur["imp"] = dict(v=np.round(vt_*1e3, 3).tolist(), vn=round(float(-(vt_ @ n_))*1e3, 3), vt=round(float(np.linalg.norm(vt_ - (vt_ @ n_)*n_))*1e3, 3), Lnn=round(float(n_ @ Lam @ n_), 3), m_n=round(1.0/float(n_ @ np.linalg.inv(Lam) @ n_), 3),
                                  fn=round(float(fv @ n_), 4), fcone=round(float(max(fv @ n_, (abs(fv @ t1_) + abs(fv @ t2_))/CONTACT["friction"][0])), 4), F0=round(F_raw, 3))
        if par.get("diag") and cur is not None and ph in ("slow", "press") and len(cur.setdefault("diag_td", [])) < 120 and (F_raw > 0 or cur["diag_td"]):
            v6 = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, tipg, v6, 0); cur["diag_td"].append((round(t, 4), ph, round(F_raw, 3), round(F_f, 3), round(float(-(v6[3:] @ n_))*1e3, 2), round(float(d.qfrc_actuator[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "right_elbow_joint")]]), 2)))
        if par.get("diag_imp") and ph == "slow" and F_raw == 0 and cur is not None:     # free tip acceleration along -n during the slow approach
            Ja_ = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, Ja_, None, d.geom_xpos[tipg], int(gb[tipg])); an_ = float(-(Ja_ @ d.qacc) @ n_)
            cur.setdefault("a_slow", []).append(an_)
        if F_raw > 0 and ph not in ("slow", "press", "retract"):
            if stray["n"] == 0: stray["first"] = (round(t, 3), ph, i_t)
            stray["n"] += 1; stray["F_max"] = max(stray["F_max"], F_raw)
        F_f += (dt/F_TAU)*(F_raw - F_f) if F_TAU > 0 else (F_raw - F_f)
        if ph == "retract": stray["F_ret_max"] = max(stray["F_ret_max"], F_f)      # filtered, the same channel as the touch force gate
        if cur is not None and cur.get("t_contact") is not None:
            cur["F_raw_max"] = max(cur["F_raw_max"], F_raw); cur["F_f_max"] = max(cur["F_f_max"], F_f)
            fp_ = cur.setdefault("F_ph", {}); k_ph = ph + ("_dwell" if ph == "press" and dwell > 0 else "")      # per-phase peak (diagnostic only)
            fp_[k_ph] = max(fp_.get(k_ph, 0.0), round(float(F_f), 3))
            if F_raw > cur["F_raw_max"] - 1e-12 and F_raw > 0: cur["t_rawpk"] = round(t - cur["t_contact"], 4); cur["ph_rawpk"] = ph
            if par.get("diag") and len(cur.setdefault("diag", [])) < 3000: cur["diag"].append((t, F_raw, d.qvel[dof].copy()))
        # ---- controller tick ----
        if k_step % tick == 0:
            qm = d.qpos.copy(); qm[7:] = np.where(leg_q, qm[7:], np.round(qm[7:]/ENC_RES)*ENC_RES)       # measured (quantised non-leg joints, true base)
            q_cmd[:7] = qm[:7]; q_cmd[[K.fq[f] for f in FINGERS]] = qm[[K.fq[f] for f in FINGERS]]
            K.fwd(qm); p_meas, _ = K.support(u)
            # GRAVITY FEEDFORWARD on the waist + arms (model-based, at the measured pose): without it the arm PD sagged 2-3 cm
            K.d.qvel[:] = 0; mujoco.mj_comVel(m, K.d); g_ = np.zeros(m.nv); mujoco.mj_rne(m, K.d, 0, g_); ff[:] = np.where(upper_ff, g_[dof], 0.0)
            t_ph += CTRL_DT; cart = True
            soft_ = ph in (("press",) if par.get("s_press_only") else ("fast", "slow", "press") + (("retract",) if (par.get("soft_ret") or par.get("tdl")) else ())); kp[rarm] = kp0[rarm]*(s_c if soft_ else 1.0); kv[rarm] = kv0[rarm]*(np.sqrt(s_c) if soft_ else 1.0)
            if ph == "stand":
                cart = False; q_cmd[K.qad] = qa0
                if t_ph >= T_ph: done = True; break
            elif ph == "transit":
                cart = False; q_cmd[K.qad] = jpath(P, t_ph)
                if t_ph >= T_ph: ph = "settle"; t_ph = 0.0; p_des = p_goal.copy(); a_des = a_tgt.copy()
            elif ph == "settle":
                p_des = p_goal.copy()
                if np.linalg.norm(p_des - p_meas) < 0.005: c_int = np.clip(c_int + par["k_int"]*(p_des - p_meas)*CTRL_DT, -0.03, 0.03)   # fine correction only
                if t_ph >= T_SETTLE and (np.linalg.norm(p_des - p_meas) < 0.003 or t_ph >= 1.0):
                    ph = "fast"; t_ph = 0.0; cur["t_app0"] = t; cur["t_transit"] = t - cur["t0"]; cur["settle_err"] = float(np.linalg.norm(p_des - p_meas))
                    # spec quantities at this pose: normal stiffness, compliance-shaped push direction, approach speed, admittance gain
                    qq = q_cmd.copy(); k_n, k_t, J_, kp_, slip = tip_servo_stiffness(S, K, qq, n_, 1.0 if par.get("s_press_only") else s_arm); k_np = tip_servo_stiffness(S, K, qq, n_, s_arm)[0]
                    if par.get("tdl_q"):    # REJECTED variant (F1 diag/B1), off by default; force resolution: contact-phase arm impedance from the encoder quantum (see contact_impedance())
                        s_c, q_info = contact_impedance(S, K, qq, n_, s_arm); k_n, k_t, J_, kp_, slip = tip_servo_stiffness(S, K, qq, n_, s_c); k_np = k_n; cur["tdl_q"] = q_info
                    K.fwd(qq); pp, _ = K.support(u); mujoco.mj_jac(m, K.d, K.jp, K.jr, pp, K.tb)
                    dofs = list(K.dof) + [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ("right_hand_index_0_joint", "right_hand_index_1_joint")]
                    Jx = K.jp[:, dofs]; C = Jx @ np.diag(1/kp_) @ Jx.T; dvec = C @ n_; dvec = dvec/(dvec @ n_)
                    if par.get("naive_push"): dvec = n_.copy()
                    # touchdown budget (amended after the first dynamic runs): servo term k_n v T_LOOP PLUS the impact of the tip's apparent
                    # mass along n stopped by the pad over its time constant, m_n v / tau_c (m_n = 1/(n^T J M^-1 J^T n), whole floating model)
                    mujoco.mj_forward(m, K.d); Jn = np.zeros((3, m.nv)); mujoco.mj_jac(m, K.d, Jn, None, pp, K.tb); MiJ = np.zeros((3, m.nv)); mujoco.mj_solveM(m, K.d, MiJ, Jn)
                    m_n = 1.0/float(n_ @ (Jn @ MiJ.T) @ n_)
                    v_app = par["v_scale"]*0.5*(F_BAND[1] - 0.5 - par["f_det"])/(k_n*(F_TAU + LAG + CTRL_DT) + (m_n/CONTACT["solref"][0] if par.get("impact", 1) else 0.0)); k_adm = par["g_adm"]/k_np     # admittance on the press-phase stiffness
                    cur["m_n"] = round(m_n, 3)
                    if par.get("tdl"):      # F1 TOUCHDOWN FORCE LAW (2026-10-21): see touchdown_speed()
                        v_app, cur["tdl"] = touchdown_speed(Jn @ MiJ.T, n_, k_n)
                    cur.update(k_n=round(k_n), v_app=round(v_app, 4), slip_naive=round(slip, 3), T_to=STANDOFF/V_FAST + (2*U_SURF + 0.003)/v_app + T_PRESS); p_hold = p_goal.copy()     # T_to: timeout from the declared surface uncertainty (a surface U_SURF beyond nominal is still reached)
            elif ph == "fast":
                s_ = max(U_SURF + 0.003, STANDOFF - V_FAST*t_ph); p_des = tgt + n_*s_ + (p_hold - (tgt + n_*STANDOFF))
                if s_ <= U_SURF + 0.003 + 1e-9: ph = "slow"; t_ph = 0.0; s_slow0 = s_
            elif ph == "slow":
                s_ = s_slow0 - v_app*t_ph; p_des = tgt + n_*s_ + (p_hold - (tgt + n_*STANDOFF))
                if F_f >= par["f_det"]:
                    ph = "press"; t_ph = 0.0; cur["t_contact"] = t; p_c = p_des.copy(); s_adm = 0.0; dwell = 0.0; acc = []
                elif s_ < -2*U_SURF - 0.01: fail = f"no contact at target {i_t}"; done = True; break
            elif ph == "press":
                if par.get("diag_press"): cur.setdefault("press_tr", []).append((round(t - cur["t_contact"], 3), round(F_f, 3), round(F_raw, 3), round(s_adm*1e3, 4)))
                s_adm += k_adm*(F_REF - F_f)*CTRL_DT; s_adm = float(np.clip(s_adm, -0.01, 0.01)); p_des = p_c - dvec*s_adm
                if F_BAND[0] <= F_f <= F_BAND[1] and F_raw > 0:
                    dwell += CTRL_DT; acc.append((F_raw, cp/max(F_raw, 1e-9), F_f))
                else: dwell = 0.0; acc = []
                if dwell >= DWELL - 1e-9:
                    W_ = np.array([a_[0] for a_ in acc]); P_ = np.array([a_[1] for a_ in acc]); pc = (W_[:, None]*P_).sum(0)/W_.sum()
                    def inplane(x): e_ = x - tgt; return float(np.linalg.norm(e_ - (e_ @ n_)*n_))
                    errs = [inplane(x) for x in P_]
                    cur.update(ok=True, err=inplane(pc), err_max=max(errs), F_dwell_mean=float(np.mean([a_[2] for a_ in acc])), F_dwell_min=float(min(a_[2] for a_ in acc)), F_dwell_max=float(max(a_[2] for a_ in acc)),
                               t_touch=t - cur["t0"], t_approach=cur["t_contact"] - cur["t0"], q_touch=qm[7:].tolist(), base=qm[:7].tolist(), pen=float(-min([d.contact.dist[r_] for r_ in rows] + [0.0])),
                               contact_pt=pc.tolist())
                    touches.append(cur); ph = "retract"; t_ph = 0.0; p_r0 = p_des.copy(); a_des = a_des.copy()
                if t - cur["t_app0"] > cur["T_to"]: fail = f"dwell not achieved at target {i_t}"; done = True; break
            elif ph == "retract":
                p_des = p_r0 + n_*RETRACT*_minjerk(t_ph/0.5)
                if t_ph >= 0.5:
                    nx = start_next()
                    if nx is None: done = True; break
                    P = nx; surf, tgt, n_, u, a_tgt, p_goal, T_ph = P["surf"], P["tgt"], P["n"], P["u"], P["a_tgt"], P["p_goal"], P["T"]
                    ph = "transit"; t_ph = 0.0; i_t = st["i"]; cur = begin(P, t)
                    if P["Q"] is None: fail = f"no collision-free transit to target {i_t}"; done = True; break
            if ph in ("slow", "fast") and t - cur["t_app0"] > cur["T_to"]: fail = f"timeout target {i_t}"; done = True; break
            if ph in ("fast", "slow"):          # outer loop on the approach: tangential integral only
                e_ = p_des - p_meas; e_ = e_ - (e_ @ n_)*n_; c_int = np.clip(c_int + par["k_int"]*e_*CTRL_DT, -0.03, 0.03)
            if cart: q_cmd = ik_step(K, q_cmd, p_des + c_int, u, a_des, w_a=0.3, q_nom=None if par.get("no_post") else st.get("q_nom_t", q_nom), k_post=par.get("k_post", 0.01), dq_max=QD_MAX*CTRL_DT)
            # targets: balance controller for legs + waist roll/pitch, IK for waist yaw + right arm, stance for the left arm
            tg = ctl.targets(t, d, True); tgt_body = tg.copy()
            ia = [list(qad).index(K.qad[j]) for j in range(len(K.qad))]; tgt_body[ia] = q_cmd[K.qad]
            for a_ in range(nu):
                if names[a_].startswith("left_shoulder") or names[a_].startswith("left_elbow") or names[a_].startswith("left_wrist"): tgt_body[a_] = q_st[qad[a_]]
            # finger pre-shape, ramped in once the hand has left the hip (the thumb flexing beside the hip struck the hip-roll link)
            wf = float(np.clip((t - 0.6*T_via)/0.4, 0.0, 1.0)); q_hand_cmd = (1 - wf)*q_st[qad] + wf*hand_tgt
            # gates on the fly
            R = d.xmat[tb].reshape(3, 3); tilt_max = max(tilt_max, float(np.arccos(np.clip(R[2, 2], -1, 1))))
            foot_trav = max(foot_trav, max(float(np.linalg.norm(d.xpos[b][:2] - f0[:2])) for b, f0 in zip(fb, feet0)))
            if tilt_max > 0.5 or d.qpos[2] < 0.5: fail = "fell"; done = True; break
            if record and k_step % (5*tick) == 0: rec.append((t, d.qpos.copy(), F_f, ph))
            if verbose and k_step % (int(os.environ.get("FP_VEVERY", "250"))*tick) == 0: print(f"t {t:.3f} ph {ph} i {i_t} F {F_f:.2f} Fr {F_raw:.2f} ft {foot_trav*1e3:.1f} wy {qm[K.qad[0]]:.2f} pel {np.round(d.qpos[:2]*1e3,0)} tilt {tilt_max:.3f} e {np.round(((p_des if p_des is not None else p_meas) - p_meas)*1e3, 1)} c {np.round(c_int*1e3, 1)}", flush=True)
        c_ = servo(tgt_body); fing_lag += alpha*(q_hand_cmd - fing_lag)
        d.ctrl[body] = c_[body]; d.ctrl[hand] = fing_lag[hand]
        over = np.where(has_om, np.clip((np.abs(d.qvel[dof]) - np.where(has_om, om, 1))/(0.1*np.where(has_om, om, 1)), 0.0, 1.0), 0.0)
        d.qfrc_applied[:] = 0; d.qfrc_applied[dof[body]] = (-tq*np.sign(d.qvel[dof])*over)[body]
        mujoco.mj_step(m, d); k_step += 1
    reasons = []
    if fail: reasons.append(fail)
    if not start_rest: reasons.append("start not at rest")
    if forb: reasons.append(f"forbidden contact x{len(forb)} first {forb[0][:5]}")
    if stray["n"]: reasons.append(f"stray tip contact x{stray['n']} steps, peak {stray['F_max']:.1f} N, first {stray['first']}")
    if stray["F_ret_max"] > F_BAND[1]: reasons.append(f"retract tip force {stray['F_ret_max']:.2f} N > {F_BAND[1]}")
    if foot_trav > 0.02: reasons.append(f"foot travel {foot_trav:.3f}")
    if tilt_max > 0.2: reasons.append(f"torso tilt {tilt_max:.2f}")
    bad = [c for c in touches if not (c["ok"] and c["err"] <= R_TGT and c["F_f_max"] <= F_BAND[1])]
    if len(touches) < len(seq): reasons.append(f"only {len(touches)}/{len(seq)} touches")
    for c in bad: reasons.append(f"touch {c['i']} err {c.get('err', -1)*1e3:.1f} mm Fpk {c['F_f_max']:.2f}")
    out = dict(valid=not reasons, reasons=reasons, touches=touches, last=cur, forbidden=forb, stray=stray, plan_fail=cur_fail, foot_travel=foot_trav, tilt_max=tilt_max, T=t, dt=dt, par=par, pelvis_drift=float(np.linalg.norm(d.qpos[:2] - pel0[:2])))
    if record: out["rec"] = rec
    return out


# ------------------------------------------------------------------ spec prediction (no dynamics)


# ---- F1 TOUCHDOWN FORCE LAW (shared by every hand task that makes fingertip contact; results/hands/F1_touchdown_force_law/) ----
# Diagnosis (F1 diag runs): under the unified contract (solref 0.004, solimp dmax 0.999, pyramidal cone) the contact is near-hard:
# MuJoCo drives the constrained tip to the reference acceleration a_ref = -b_c v (b_c = 2/(dmax tau_c), 500 1/s), so the impact
# force is set by the tip's OPERATIONAL-SPACE inertia (Lambda = (J M^-1 J^T)^-1, 3x3, whole floating model), not by the scalar
# 1/(n^T J M^-1 J^T n) of the old law (Lambda_nn is 1.4-3.4x larger), and the pyramidal cone makes the normal force also carry the
# tangential arrest (<= |F_t|/mu, so a factor up to 1 + 1/mu). Touchdown law: F_imp = kappa Lambda_nn b_c v + k_n v T_LOOP,
# kappa = 1 + 1/mu, solved for v at the same budget as before (F_hi - 0.5 N - F_det). No scale factor, no per-target constant.
# Second component: the contact-phase arm impedance is kept through the retract (stiffness restored only off the surface): restoring
# kp/s_arm while the tip still holds the press offset multiplied the held force by 1/s_arm (2.0 N -> 2.9-3.6 N at retract start).
def touchdown_speed(Ainv, n, k_n):
    Lam = np.linalg.inv(Ainv); L_nn = float(n @ Lam @ n); mu = CONTACT["friction"][0]; b_c = 2.0/(CONTACT["solimp"][1]*CONTACT["solref"][0])
    kappa = 1.0 + 1.0/mu; v = (F_BAND[1] - 0.5 - F_DET)/(kappa*L_nn*b_c + k_n*T_LOOP)
    return v, dict(L_nn=round(L_nn, 3), b_c=round(b_c, 1), kappa=round(kappa, 3), v=round(v, 5), F_pred_per_mmps=round((kappa*L_nn*b_c + k_n*T_LOOP)*1e-3, 3))


# Force resolution (F1 diag: dwell force noise +-0.7 N vanished with the encoder quantum set to 0): with the tip held by a near-hard
# contact, a one-count error on joint j is a command offset ENC_RES that the chain turns into a tip force k_n |n.J_j| ENC_RES
# (0.5-1.3 N per count at s_arm 0.7). Contact-phase arm impedance: the largest s <= s_arm whose worst-case all-joints-one-count force
# k_n(s) ENC_RES sum_j |n.J_j| stays within F_Q = (F_BAND[1] - F_REF)/2 (half the margin above the reference; the other half is the
# impact/regulation transient). Fixed-point on s (the finger servos in series make k_n(s) sub-linear in s).
F_Q = 0.5*(F_BAND[1] - F_REF)
def contact_impedance(S, K, q, n, s_arm):
    s = s_arm
    for _ in range(6):
        k_n, _, J, kp, _ = tip_servo_stiffness(S, K, q, n, s); dq = ENC_RES*float(np.sum(np.abs(n @ J))); F_wc = k_n*dq
        if F_wc <= F_Q*1.001: break
        s = s*F_Q/F_wc
    return s, dict(s_c=round(s, 4), k_n=round(k_n), dx_q_um=round(dq*1e6, 2), F_wc=round(F_wc, 3))


def tip_servo_stiffness(S, K, q, n, s_arm=1.0):
    """Normal / lateral stiffness at the tip support point of the position-servoed chain (body PD at w = 2/LAG on the
    free-floating I_eff, the stock finger servos kp 500) with the joints in series: C = J K^-1 J^T."""
    m = S["m"]; K.fwd(q); p, _ = K.support(-n); w = 2.0/LAG
    dofs = list(K.dof) + [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in ("right_hand_index_0_joint", "right_hand_index_1_joint")]
    kp = np.array([w*w/float(S["Minv_key"][k, k])*(1.0 if i == 0 else s_arm) for i, k in enumerate(K.dof)] + [500.0, 500.0])     # i 0 = waist yaw
    mujoco.mj_jac(m, K.d, K.jp, K.jr, p, K.tb); J = K.jp[:, dofs]; C = J @ np.diag(1/kp) @ J.T
    t1 = np.cross(n, [0, 1.0, 0]) if abs(n[1]) < 0.9 else np.cross(n, [1.0, 0, 0]); t1 /= np.linalg.norm(t1)
    Kc = np.linalg.inv(C + 1e-12*np.eye(3)); f = Kc @ n; slip = float(np.linalg.norm(f - (f @ n)*n)/abs(f @ n))     # tangential/normal force of a pure normal push
    return 1.0/float(n @ C @ n), 1.0/float(t1 @ C @ t1), J, kp, slip


def predict():
    """Per target, from the spec and the kinematic scaffold: (a) encoder-quantisation tip error, (b) index-joint torques and force
    capacity through the fingertip Jacobian, (c) wrist load, (d) servo stiffness along the normal -> touchdown force overshoot ->
    the largest approach speed that keeps the peak in the band (=> v_app), (e) slip margin, (f) time per target."""
    sc = json.load(open(f"{OUT}/reach_scan.json")); T = json.load(open(f"{OUT}/targets.json"))
    S = make_plant(core.DT_OPT); m = S["m"]; K = Kin(m); q0 = start_pose(S, K); rows = []
    i0 = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "right_hand_index_0_joint")]); i1 = i0 + 1
    for surf in ("table", "panel"):
        n, _ = surfaces()[surf]
        for tgt in T[surf]:
            r = [r for r in sc[surf] if np.allclose(r["p"], tgt, atol=1e-6)][0]; q = q0.copy(); q[K.qad] = r["q"]
            k_n, k_t, J, kp, slip = tip_servo_stiffness(S, K, q, n)
            colnorm = np.linalg.norm(J, axis=0)
            enc_sd = ENC_RES/np.sqrt(12)*float(np.sqrt(np.sum(colnorm**2))); enc_worst = 0.5*ENC_RES*float(np.sum(colnorm))
            # torques for a 3 N push (force ON the finger = +n F): tau = J^T f; index joints vs 1.4 N m
            K.fwd(q); p, _ = K.support(-n); mujoco.mj_jac(m, K.d, K.jp, K.jr, p, K.tb); Jf = K.jp[:, [i0, i1]]; Jw = K.jp[:, K.dof]
            tau_f = Jf.T @ (3.0*n); cap_f = float(np.min(1.4/np.maximum(np.abs(Jf.T @ n), 1e-9)))
            d_ = mujoco.MjData(m); d_.qpos[:] = q; mujoco.mj_forward(m, d_); g_w = d_.qfrc_bias[K.dof]       # gravity (+ zero velocity) at the pose
            tau_w = Jw.T @ (3.0*n); lim = np.array([S["ratings"][j] for j in IKJ]); util = float(np.max(np.abs(g_w - tau_w)/lim))
            K.fwd(q); a = K.axis(); tilt = float(np.degrees(np.arccos(np.clip(-a @ n, -1, 1))))
            # touchdown: pad + servo in series; pad ~ stiff (sub-mm), servo dominates -> F_peak = F_DET + k_n v T_LOOP <= F_BAND[1] - 0.5
            v_max = (F_BAND[1] - 0.5 - F_DET)/(k_n*T_LOOP)
            rows.append(dict(surf=surf, tgt=tgt, tilt_deg=round(tilt, 1), enc_sd_mm=round(enc_sd*1e3, 3), enc_worst_mm=round(enc_worst*1e3, 3), k_n=round(k_n), k_t=round(k_t),
                             tau_index_3N=np.round(tau_f, 3).tolist(), index_cap_N=round(cap_f, 1), arm_util_3N=round(util, 2), v_max=round(v_max, 4), v_app=round(0.5*v_max, 4), slip_ratio=round(slip, 3), slip_margin=round(CONTACT['friction'][0] - slip, 3), clear_mm=round(r["clear"]*1e3, 1), waist_yaw=round(r["q"][0], 2)))
    P = dict(rows=rows, T_LOOP=T_LOOP, F_DET=F_DET, ENC_RES=ENC_RES)
    json.dump(P, open(f"{OUT}/prediction.json", "w"), indent=1); return P


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "scan"
    if cmd == "scan":
        sc = reach_scan(); T = choose_targets(sc); print(json.dumps(T)); json.dump(T, open(f"{OUT}/targets.json", "w"), indent=1)
    if cmd == "smoke":
        dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.001; T = json.load(open(f"{OUT}/targets.json"))
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 2; T = dict(table=T["table"][:n], panel=T["panel"][:n])
        t0 = time.time(); o = rollout(make_plant(dt), T, verbose=True)
        print(o["valid"], o["reasons"], "wall %.0f s sim %.1f s" % (time.time() - t0, o["T"]))
        for c in o["touches"]: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k not in ("q_touch", "base")})
    if cmd == "predict":
        P = predict()
        for r in P["rows"]: print(r)

