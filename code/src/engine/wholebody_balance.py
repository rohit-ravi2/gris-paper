"""S1b WHOLE-BODY BALANCE (laundry program, 2026-10-27). Extends the frozen S1 controller (engine.wholebody, commit 21eb058,
"v1") with a balance layer; wholebody.py is imported, never edited. No task names, no object names: one controller for all
hand targets.

WHY. S1's sealed results: floor targets 5/10, every floor-pair target refused, the 20 N per palm wall push fell. v1's body
loop is the phase-14 stand controller: capture point (CP) fed back to the two ankle-pitch servos only, trunk tilt to the hip
pitches, and (smoke change 4) the held roll joints (hip roll, ankle roll, waist roll) track the reference open loop, so v1 has
NO lateral CP feedback at all. Its solver therefore kept the static centre of pressure (CoP) 4 cm inside the foot polygon,
laterally within +-4 cm, and the torso roll within 0.30 rad. The hand wrench of a plan enters the solve's CoP, but execution
has no model of it (the force ramps in after the posture is reached, and the posture was planned as if the force were on all
along the path).

WHAT v2 CHANGES (execution; the reference timing and gates are v1's; the hand loop is v1's except along a desired wrench):
 (1) Whole-body CoM task at the position level (the plant's joints are stiff implicit position servos with a 10 ms lag, so the
     controller sets servo targets). Every BAL_EVERY control ticks a QP over the floating base (6), legs (12), waist (3) and the
     targeted arms (7 each), linearised at the REFERENCE posture:
        min  W_COM |J_com,xy dq - dc|^2 + W_TILT |J_tilt dq - 0|^2 + sum_j lam_j dq_j^2
        s.t. J_feet dq = 0 (both feet, 6D: every correction is consistent with the closed chain; v1 smoke change 4 was two hip-roll
             servos fighting an inconsistent roll correction), J_hand dq = 0 for each targeted hand (6D: the hand loop holds the
             hand in the world, so the arm's compensation is part of the correction), joint limits, |dq_j| <= DQ_MAX.
     dc = -(K_CP e + K_I int e) per axis: e = low-passed measured CP - (feet centre + planned CoM offset + planned CoM velocity /
     omega). The torso keeps its planned orientation (tilt row, zero target; tilt FEEDBACK destabilised the deep crouch).
     lam_j: yaw joints and the waist x100 (not balance joints; the waist saturated), x (1 + (LIM_SOFT / room to the limit)^2), so
     the CoM moves with hips, knees, ankles and hip/ankle roll together (whole-leg coordination; hip strategy where the ankles sit
     at their dorsiflexion stop). The posture task is the regulariser. Corrections are low-passed (TAU_DQ) onto the servo targets.
 (2) Feed-forward: static joint torques of the reference posture with the reference hand wrench (minimum-norm foot split, the
     wholebody.static_torques convention), added to every body servo as tau/kp (gravity + hand-wrench feed-forward).
 (3) Hand wrenches are planned in two phases (solve): the approach without force (free space has no contact), then a loading
     phase from the contact posture with the desired force; execution ramps the force reference over the loading phase
     (>= F_RAMP_MIN), and the CoM reference (the plan), the leg feed-forward and the arm J'F feed-forward use the same ramped
     DESIRED force (force the hand applies to the world; the world pushes back with -f; static CoP shift = moment / (Mg - f_z),
     wholebody.cop_and_jac). Along the wrench direction the hand target carries an admittance offset (integral of the force
     error, K_ADM) instead of v1's projection, and the pushing arm's servo frequency blends from OMEGA_ARM to OMEGA_CONTACT with
     the ramp. (Measured force in the CP reference was tried and reverted: the thumb contact bounces 0-30 N within 40 ms.)
 (4) Solver envelope: V2_ENVELOPE (CoP margin 0.03, lateral +-0.08, trunk roll 0.45) was to be adopted only through the rule
     pre-declared in results/wholebody_balance/prediction.json. On dev it FAILED (envelope_decision.json: floor_5 falls under it),
     so the sealed PRIMARY arm is the v2 loop with the v1 envelope; v2 + V2_ENVELOPE runs as a labelled secondary arm.

Monitors added to v1's: measured CoP (foot-floor contact forces, 20 ms filter) vs the planned static CoP with the reference
wrench (peak deviation in motion and hold), and the measured CoP's margin to the foot polygon.

usage: python -m engine.wholebody_balance predict | smoke [n] | measure | dev | wall | sealed | report
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, hashlib, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import wholebody as WB

OUT = f"{_REPO}/results/wholebody_balance"
G = WB.G; SIDES = WB.SIDES

# ---- solver envelopes
V1_ENVELOPE = dict(COM_MARGIN=0.04, COM_Y_MAX=0.04, TRUNK_ROLL_MAX=0.30)      # wholebody.py as frozen
V2_ENVELOPE = dict(COM_MARGIN=0.03, COM_Y_MAX=0.08, TRUNK_ROLL_MAX=0.45)      # see MEASURE.md (decided after the measurement)

# ---- balance layer constants (declared once; nothing per target)
BAL_EVERY = 5          # control ticks per balance QP (10 ms at the 2 ms control rate)
K_CP = (0.6, 0.2)      # CoM shift per unit CP error (sagittal, lateral). v1's ankle loop: 0.534 sagittal, none lateral. Lateral 0.6
                       # rang at ~1.25 Hz when standing (CoP +-70 mm foot to foot, feet creeping; dev r1 table_3/table_5), 0.2 does not
K_I = (1.0, 0.5)       # 1/s, integral of the CP error (removes quasi-static drift), (sagittal, lateral)
I_MAX = 0.03           # m, cap on K_I * integral
K_TILT = 0.0           # torso tilt FEEDBACK gain: 0 (v1's 0.758 through the whole-body QP destabilised the deep crouch, smoke 2026-10-27);
                       # the tilt row stays in the QP with target 0: corrections move the CoM without rotating the torso
W_COM = 1e4; W_TILT = 1e2
LAM_JOINT = 1e-2       # regulariser per hinge dof (posture task); x (1 + (LIM_SOFT / distance-to-limit)^2)
LIM_SOFT = 0.08
DQ_MAX = 0.25          # rad, cap on any balance correction
HAND_HOLD = True       # targeted hands held fixed in the world inside the balance QP (arm dofs as variables)
ARM_W = 1.0
WAIST_W = 100.0        # waist pitch/roll regulariser factor: balance corrections go to the legs (hip strategy), not the waist; with
                       # the waist cheap, dev r1 far_3 (torso pitched 62 deg, rolled 0.28) saturated waist roll/pitch and fell
YAW_W = 100.0          # yaw joints (hip yaw, waist yaw) are not balance joints: their regulariser x YAW_W
FF_RAMP = 0.3          # s, gravity feed-forward ramped in from the settled stance
F_RAMP_MIN = 1.5       # s, minimum duration of the loading phase (force ramp)
TAU_F = 0.02           # s, low-pass on the measured hand forces (balance reference)
WRENCH_MEAS = False    # CP reference uses the MEASURED hand force: c_ref = c_plan + shift(F_planned) - shift(F_measured)
COP_FILT = 0.02        # s, filter on the measured CoP
FF_ON = True
K_ADM = 1e-3           # m/(N s): admittance of the hand target along a desired wrench's direction (force regulation)
ADM_MAX = 0.02         # m, cap on the admittance offset
OMEGA_CONTACT = 30.0   # rad/s: a pushing arm's servo natural frequency blends from OMEGA_ARM to this with the force ramp (contact
                       # compliance: with the J'F and gravity feed-forward the stiffness only corrects errors; a stiff arm against a
                       # rigid wall turns millimetre lag errors into 50-100 N spikes, smoke 2026-10-27)
TAU_E = 0.02           # s, low-pass on the CP error (the CoM-velocity term carries contact chatter)
TAU_DQ = 0.02          # s, low-pass on the commanded corrections between QP updates (no 10 ms steps on stiff servos)
AXES = (1.0, 1.0)      # (sagittal, lateral) CP feedback switches (attribution)


class envelope:
    """Temporarily set wholebody's solver envelope constants (restored on exit)."""
    def __init__(self, env): self.env = dict(env or {})
    def __enter__(self):
        self.old = {k: getattr(WB, k) for k in self.env}
        for k, v in self.env.items(): setattr(WB, k, v)
    def __exit__(self, *a):
        for k, v in self.old.items(): setattr(WB, k, v)


def _strip(targets):
    return [{k: v for k, v in t.items() if k != "wrench"} for t in targets]


def solve(model, data, targets, kin=None, env=None):
    """Whole-body plan under the v2 envelope. Without a hand wrench: wholebody.solve. With one: phase A (approach, no force)
    then phase B (loading: from A's posture, the same hand targets with the desired wrench). Returns wholebody's solve dict of
    the last phase plus `segments` = [dict(path, s, f0, f1)] (f = fraction of the desired force at the segment's start/end)
    and flattened path/s for reporting."""
    env = V2_ENVELOPE if env is None else env
    kin = kin or WB.Kin(model, data.qpos)
    with envelope(env):
        has_w = any(t.get("wrench") is not None for t in targets)
        if not has_w:
            a = WB.solve(model, data, targets, kin=kin); a["segments"] = [dict(path=a["path"], s=a["s"], f0=0.0, f1=0.0)]
            return a
        a = WB.solve(model, data, _strip(targets), kin=kin)
        dB = mujoco.MjData(model); dB.qpos[:] = a["q"]; mujoco.mj_forward(model, dB)
        b = WB.solve(model, dB, targets, kin=kin)
    out = dict(b); out["phaseA"] = {k: a[k] for k in ("feasible", "cons_ok", "torque_ok", "residual_pos", "residual_rot", "binding", "com_margin")}
    out["feasible"] = bool(a["feasible"] and b["feasible"]); out["cons_ok"] = bool(a["cons_ok"] and b["cons_ok"])
    out["torque_ok"] = bool(a["torque_ok"] and b["torque_ok"])
    out["residual_pos"] = [max(x, y) for x, y in zip(a["residual_pos"], b["residual_pos"])]
    out["residual_rot"] = [max(x, y) for x, y in zip(a["residual_rot"], b["residual_rot"])]
    out["binding"] = sorted(set(a["binding"]) | set(b["binding"]))
    out["segments"] = [dict(path=a["path"], s=a["s"], f0=0.0, f1=0.0), dict(path=b["path"], s=b["s"], f0=0.0, f1=1.0)]
    out["path"] = list(a["path"]) + list(b["path"][1:]); out["s"] = list(np.linspace(0, 1, len(out["path"])))
    out["solve_s"] = round(a["solve_s"] + b["solve_s"], 3)
    return out


# ------------------------------------------------------------------------------------------------ balance layer
class WholeBodyBalance:
    """Position-level whole-body CoM / trunk-tilt controller with gravity + hand-wrench feed-forward (see module doc)."""
    def __init__(self, m, kin, body_act, mass):
        self.m = m; self.kin = kin; self.mass = mass
        self.dofs = np.array(list(range(6)) + kin.leg_dof + kin.waist_dof)
        self.act = list(body_act)                                   # actuator ids of the leg + waist joints
        self.act_dof = [int(m.jnt_dofadr[int(m.actuator_trnid[a][0])]) for a in self.act]
        self.act_q = [int(m.jnt_qposadr[int(m.actuator_trnid[a][0])]) for a in self.act]
        self.pos = {dof: i for i, dof in enumerate(self.dofs)}
        self.wdof = np.array([YAW_W if (dof >= 6 and "yaw" in kin.dof_name[dof]) else (WAIST_W if (dof >= 6 and kin.dof_name[dof].startswith("waist")) else 1.0) for dof in self.dofs])
        self.dr = mujoco.MjData(m); self.integ = np.zeros(2); self.last = dict(dq=np.zeros(len(self.act)), ok=True)

    def _ref(self, q_ref):
        m = self.m; dr = self.dr; dr.qpos[:] = q_ref; dr.qvel[:] = 0
        mujoco.mj_kinematics(m, dr); mujoco.mj_comPos(m, dr)
        return dr

    def feedforward(self, q_ref, wrenches):
        """Static torques at the reference posture with the reference hand forces -> servo target offsets (per body actuator)."""
        m = self.m; dr = self._ref(q_ref); kin = self.kin
        g = np.zeros(m.nv); mujoco.mj_rne(m, dr, 0, g); ext = np.zeros(m.nv)
        for side, p, fa in wrenches:
            jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, dr, jp, None, p, kin.hand_body[side]); ext += jp.T @ (-np.asarray(fa, float))
        Jc = []
        for sid in kin.foot_sites:
            a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dr, a, r, sid); Jc += [a, r]
        Jc = np.vstack(Jc); lam = np.linalg.lstsq(Jc[:, :6].T, (g - ext)[:6], rcond=None)[0]
        tau = g - ext - Jc.T @ lam
        return np.array([tau[dof]/m.actuator_gainprm[a][0] for a, dof in zip(self.act, self.act_dof)]), tau

    def correction(self, q_ref, dc, dth, base_off, hands=()):
        """QP: body joint corrections (per body actuator) realising CoM shift dc (xy) and torso tilt change dth (pitch, roll)
        with both feet fixed and each targeted hand fixed in the world (6D; its arm joints are QP variables, because the hand
        loop will hold the hand: a body correction that ignored the arm's compensation would misjudge the CoM shift).
        base_off: the targets' feed-forward offsets (joint-limit room is computed after them). Returns the body-actuator part."""
        m = self.m; kin = self.kin; dr = self._ref(q_ref)
        arm = sum((kin.arm_dof[sd] for sd, _ in hands), []) if HAND_HOLD else []
        D = np.concatenate([self.dofs, np.array(arm, int)]).astype(int); n = len(D)
        wd = np.concatenate([self.wdof, np.full(len(arm), ARM_W)])
        Jcom = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, dr, Jcom, kin.pelvis)
        jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, dr, None, jr, kin.torso)
        Jt = np.vstack([jr[1], jr[0]])[:, D]                         # pitch about world y, roll about world x (balance.py)
        Jc = Jcom[:2, D]
        Je = []
        for sid in kin.foot_sites:
            a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, dr, a, r, sid); Je += [a[:, D], r[:, D]]
        if HAND_HOLD:
            for sd, pt in hands:
                p, _ = WB.hand_pose(kin, dr, sd, pt); a = np.zeros((3, m.nv)); r = np.zeros((3, m.nv))
                mujoco.mj_jac(m, dr, a, r, p, kin.hand_body[sd]); Je += [a[:, D], r[:, D]]
        Je = np.vstack(Je)
        lam = np.full(n, 1e-6); lo = np.full(n, -0.2); hi = np.full(n, 0.2)
        for i, dof in enumerate(D):
            if dof < 6: continue
            jq = int(m.jnt_qposadr[int(m.dof_jntid[dof])]); off = 0.0
            if dof in self.act_dof: off = base_off[self.act_dof.index(dof)]
            room_lo = (kin.lo[dof] - 0.01) - (q_ref[jq] + off); room_hi = (kin.hi[dof] + 0.01) - (q_ref[jq] + off)
            room_lo = min(room_lo, 0.0); room_hi = max(room_hi, 0.0)
            dist = max(min(-room_lo, room_hi), 0.0)
            lam[i] = LAM_JOINT*wd[i]*(1.0 + (LIM_SOFT/max(dist, 0.01))**2)
            lo[i] = max(-DQ_MAX, room_lo); hi[i] = min(DQ_MAX, room_hi)
        H = W_COM*Jc.T @ Jc + W_TILT*Jt.T @ Jt + np.diag(lam); gvec = -(W_COM*Jc.T @ dc + W_TILT*Jt.T @ dth)
        x, ok = WB.qp_solve(H, gvec, Je, np.zeros(len(Je)), None, None, lo, hi, iters=40, tol=1e-9)
        full = np.zeros(m.nv); full[D] = x
        dq = np.array([full[dof] for dof in self.act_dof])
        self.last = dict(dq=dq, ok=ok, x_full=full.copy(), com_achieved=(Jc @ x).tolist(), tilt_achieved=(Jt @ x).tolist(), arm=full[arm].tolist() if arm else [])
        return dq


# ------------------------------------------------------------------------------------------------ execution
def _cop_measured(m, d, kin):
    """Centre of pressure of the foot-floor contacts (xy) and the total normal force."""
    fl = kin.floor; fv = np.zeros(6); num = np.zeros(2); fz = 0.0; feet = set(kin.foot_geoms)
    for ci in range(d.ncon):
        c = d.contact[ci]; g1, g2 = int(c.geom1), int(c.geom2)
        if fl in (g1, g2) and ((g2 if g1 == fl else g1) in feet):
            mujoco.mj_contactForce(m, d, ci, fv); f = float(fv[0]); num += f*c.pos[:2]; fz += f
    return (num/fz if fz > 1.0 else None), fz


def run_target(target, dt, seed=0, record=False, verbose=False, sol=None, body="wb", env=None):
    """One target on a fresh plant at dt with the v2 controller. body='wb': the whole-body balance layer (v2);
    body='stand': v1's body loop (stand controller, held roll joints open loop) with v2's monitors and planner, for attribution.
    env: solver envelope (default V2_ENVELOPE). Returns a flat dict (v1's fields plus CoP monitors)."""
    import branch_i as BI, balance as B_, plant as P_
    from engine import core
    from scipy.interpolate import PchipInterpolator
    tw = time.time()
    S = WB._plant(dt, target.get("scene")); m = S["m"]; dt = m.opt.timestep
    d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.qpos[0] += 1e-9*(1 + int(seed)); mujoco.mj_forward(m, d)
    kin = WB.Kin(m, S["q_settled"]); tasks = WB._norm_tasks(target["hands"]); sides = [t["side"] for t in tasks]
    mass = float(sum(m.body_mass[b] for b in kin.robot_bodies))
    t_s = time.time()
    if sol is None: sol = solve(m, d, target["hands"], kin=kin, env=env)
    t_solve = time.time() - t_s
    ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; ctl._kc = None
    ctl.p["k_cp"] = WB.K_CP; ctl.p["k_trunk"] = WB.K_TRUNK
    q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy()
    arm_a = WB._servo_setup(S, ctl, kin)
    refused = bool(not sol["feasible"] and (not sol["cons_ok"] or not sol["torque_ok"] or max(sol["residual_pos"]) > WB.REFUSE_POS
                                            or max(sol["residual_rot"]) > WB.REFUSE_ROT))
    segs = sol["segments"] if not refused else [dict(path=[sol["path"][0]], s=[0.0], f0=0.0, f1=0.0)]
    # ---- reference: segments in sequence, each PCHIP in its path parameter with a minimum-jerk s(t)
    t0 = WB.T_PRE; seg_rt = []; tcur = t0
    for sg in segs:
        path = np.array(sg["path"]); sv = np.array(sg["s"]); infos = [WB._ref_info(m, kin, ctl.feet, q) for q in path]
        T = WB.plan_times(m, kin, dict(path=path)) if len(path) > 1 else 0.0
        if sg["f1"] != sg["f0"]: T = max(T, F_RAMP_MIN)
        fq = PchipInterpolator(sv, path, axis=0) if len(sv) > 1 else None
        fi = PchipInterpolator(sv, np.array([np.concatenate([x["cp_off"], x["tilt"], [x["com_z"]]]) for x in infos]), axis=0) if len(sv) > 1 else None
        seg_rt.append(dict(ts=tcur, T=T, fq=fq, fi=fi, path=path, info0=infos[0], infoN=infos[-1], f0=sg["f0"], f1=sg["f1"]))
        tcur += T
    T_move = max(tcur - t0, 1.0) if not refused else 1.0; t1 = t0 + T_move; t2 = t1 + WB.T_SETTLE; t3 = t2 + WB.T_HOLD
    final_info = seg_rt[-1]["infoN"]

    def ref_at(t):
        """(q_ref, info, s_total in [0,1], force fraction)"""
        for k, sr in enumerate(seg_rt):
            last = k == len(seg_rt) - 1
            if t < sr["ts"] + sr["T"] or last:
                if sr["fq"] is None or sr["T"] <= 0:
                    i0 = sr["info0"]; return sr["path"][0], dict(cp_off=i0["cp_off"], tilt=i0["tilt"], com_z=i0["com_z"]), (1.0 if t >= t1 else 0.0), sr["f1"] if t >= sr["ts"] else sr["f0"]
                tau = np.clip((t - sr["ts"])/sr["T"], 0, 1); s = tau**3*(10 - 15*tau + 6*tau*tau)
                q = sr["fq"](s); q[3:7] /= np.linalg.norm(q[3:7]); v = sr["fi"](s)
                stot = float(np.clip((t - t0)/T_move, 0, 1)) if not last else (1.0 if tau >= 1 else min(0.999, float(np.clip((t - t0)/T_move, 0, 1))))
                return q, dict(cp_off=v[:2], tilt=v[2:4], com_z=float(v[4])), stot, sr["f0"] + s*(sr["f1"] - sr["f0"])
        raise RuntimeError

    J = S["jarr"]
    fing = [a for a in range(m.nu) if "hand" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a][0])) or "")]
    arm_d = {s: kin.arm_dof[s] for s in SIDES}
    arm_all_a = set(arm_a["right"]) | set(arm_a["left"])
    held_body = [h[0] for h in S["held"] if h[0] not in fing and h[0] not in arm_all_a]
    body_act = [a for a in range(m.nu) if a not in fing and a not in arm_all_a]
    wbb = WholeBodyBalance(m, kin, body_act, mass) if body == "wb" else None
    arm_ie = {a: float(m.actuator_gainprm[a][0])/WB.OMEGA_ARM**2 for a in arm_all_a}; om_last = None
    corr = {s: np.zeros(7) for s in SIDES}; alpha = dt/(WB.LAG + dt); tgt_f = None; tg = None
    path0 = seg_rt[0]["path"][0]
    qk = {t_["side"]: path0[kin.arm_q[t_["side"]]].copy() for t_ in tasks}; qref_prev = {sd: v.copy() for sd, v in qk.items()}
    sag = {s: np.zeros(7) for s in SIDES}; dc_ = mujoco.MjData(m)
    lo_arm = {s: np.array([kin.lo[i] for i in kin.arm_dof[s]]) for s in SIDES}; hi_arm = {s: np.array([kin.hi[i] for i in kin.arm_dof[s]]) for s in SIDES}
    dk = mujoco.MjData(m); fz_prev = 1e3; fl = kin.floor
    feet0 = [d.site_xpos[s].copy() for s in kin.foot_sites]; pel0 = d.xpos[kin.pelvis].copy()
    st = dict(self_contact=None, nonfoot_floor=None, hand_floor=False, foot_travel=0.0, tilt_dev=0.0, comz_dev=0.0, overspeed=0.0)
    hold = dict(pos=0.0, rot=0.0, n=0, sat=np.zeros(m.nu)); motion = dict(pos=0.0, rot=0.0)
    wr_side = {t["side"]: t["wrench"] for t in tasks if t.get("wrench") is not None}; force_meas = {s: [] for s in wr_side}
    regain_t = -1.0; trace = []; diag = []
    om = J["om"] if len(J["om"]) == len(J["dof"]) else np.asarray(J["om"])[J["ti"]]
    nsteps = int(round(t3/dt)); k_last = None
    ref_off_last = np.zeros(2); integ = np.zeros(2); ff_off = np.zeros(len(body_act)); dq_bal = np.zeros(len(body_act)); dq_cmd = np.zeros(len(body_act)); e_f = None
    adm_n = {sd: 0.0 for sd in SIDES}; f_meas = {sd: None for sd in SIDES}; cop_f = None; copm = dict(dev_motion=np.zeros(2), dev_hold=np.zeros(2), margin_min=1.0, hold_dev_sum=np.zeros(2), n_hold=0, qp_fail=0, n_qp=0, cp_err_max=np.zeros(2))
    wr_ref = lambda frac, dsrc: [(sd, WB.hand_pose(kin, dsrc, sd, [x for x in tasks if x["side"] == sd][0]["point"])[0], frac*np.asarray(f, float)) for sd, f in wr_side.items()]
    for step in range(nsteps):
        t = step*dt; k_c = int(round(t/WB.CTRL_DT, 6))
        if k_c != k_last:
            k_last = k_c; tc = k_c*WB.CTRL_DT
            q_ref, inf, s, frac = ref_at(tc)
            h_ = WB.CTRL_DT; vref = (ref_at(tc + h_)[1]["cp_off"] - ref_at(tc - h_)[1]["cp_off"])/(2*h_)
            w0_ = np.sqrt(G/max(inf["com_z"], 0.2))
            if body == "stand":           # v1's body loop, verbatim
                ctl.q_stand = q_ref.copy(); ctl.cp_offset = inf["cp_off"] + vref/w0_; ctl.tilt_ref = inf["tilt"]
                if t0 <= tc <= t1 + 0.1 and tc - regain_t >= 0.1: WB._regain(ctl, q_ref); regain_t = tc
                tg = ctl.targets(tc, d, fz_prev > 1.0)
                for a in fing: tg[a] = q_st[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
                for a in held_body: tg[a] = q_ref[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
            else:
                tg = np.zeros(m.nu) if tg is None else tg
                for a in fing: tg[a] = q_st[int(m.jnt_qposadr[int(m.actuator_trnid[a][0])])]
                if k_c % BAL_EVERY == 0:
                    dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
                    ff, _ = wbb.feedforward(q_ref, wr_ref(frac, dk))
                    ff_off = ff*float(np.clip(tc/FF_RAMP, 0, 1))*float(FF_ON)
                    com = d.subtree_com[kin.pelvis]; vcom = P_.com_velocity(m, d); w0m = np.sqrt(G/max(inf["com_z"], 0.2))
                    cp = com[:2] + vcom[:2]/w0m; fc = 0.5*(B_.foot_xy(d, ctl.feet[0]) + B_.foot_xy(d, ctl.feet[1]))
                    ref_off = inf["cp_off"] + vref/w0_
                    if wr_side:
                        for sd in wr_side:
                            fa = -WB._contact_force_hand(m, d, kin, sd)          # force the hand applies to the world
                            f_meas[sd] = fa.copy() if f_meas[sd] is None else f_meas[sd] + min(1.0, BAL_EVERY*WB.CTRL_DT/TAU_F)*(fa - f_meas[sd])
                        if WRENCH_MEAS:
                            wp = wr_ref(frac, dk); com_r = dk.subtree_com[kin.pelvis][:2]
                            sh_plan = WB.cop_and_jac(kin, dk, wp, mass)[0] - com_r
                            sh_meas = WB.cop_and_jac(kin, dk, [(sd, p, f_meas[sd]) for sd, p, _ in wp], mass)[0] - com_r
                            ref_off = ref_off + (sh_plan - sh_meas)
                    e_raw = cp - fc - ref_off; ref_off_last = ref_off
                    e_f = e_raw.copy() if e_f is None else e_f + min(1.0, BAL_EVERY*WB.CTRL_DT/TAU_E)*(e_raw - e_f); e = e_f
                    copm["cp_err_max"] = np.maximum(copm["cp_err_max"], np.abs(e))
                    integ = integ + e*BAL_EVERY*WB.CTRL_DT
                    kcp = np.broadcast_to(np.asarray(K_CP, float), (2,)); ki = np.broadcast_to(np.asarray(K_I, float), (2,))
                    integ = np.clip(integ, -I_MAX/np.maximum(ki, 1e-9), I_MAX/np.maximum(ki, 1e-9))
                    dcom = -(kcp*e + ki*integ)*np.asarray(AXES)
                    dth = -K_TILT*(WB._tilt(d, kin.torso) - inf["tilt"])
                    dq_bal = wbb.correction(q_ref, dcom, dth, ff_off, hands=[(t_['side'], t_['point']) for t_ in tasks]); copm["n_qp"] += 1; copm["qp_fail"] += (not wbb.last["ok"])
                dq_cmd += min(1.0, WB.CTRL_DT/TAU_DQ)*(dq_bal - dq_cmd)
                for i, a in enumerate(body_act):
                    jid = int(m.actuator_trnid[a][0])
                    tg[a] = np.clip(q_ref[int(m.jnt_qposadr[jid])] + ff_off[i] + dq_cmd[i], *m.actuator_ctrlrange[a])
            # ---- world-frame hand loop (v1 verbatim)
            if k_c % WB.LOOP_EVERY == 0 and tc >= t0:
                dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, dk)
                for t_ in tasks:
                    sd = t_["side"]; qa = kin.arm_q[sd]; ad = arm_d[sd]
                    if s >= 1.0 and sol["feasible"]: pr, Rr = t_["pos"], t_["R"]
                    else: pr, Rr = WB.hand_pose(kin, dk, sd, t_["point"])
                    proj = None
                    if sd in wr_side:   # admittance along the wrench direction: the target's offset integrates the force error
                        fh = WB._contact_force_hand(m, d, kin, sd); fw = np.asarray(wr_side[sd], float); nrm = fw/max(np.linalg.norm(fw), 1e-9)
                        f_err = frac*float(np.linalg.norm(fw)) - float(-fh @ nrm); adm_n[sd] = float(np.clip(adm_n[sd] + K_ADM*f_err*WB.LOOP_EVERY*WB.CTRL_DT, -ADM_MAX, ADM_MAX))
                        pr = pr + nrm*adm_n[sd]
                    qk[sd] = qk[sd] + (q_ref[qa] - qref_prev[sd]); qref_prev[sd] = q_ref[qa].copy()
                    dc_.qpos[:] = d.qpos
                    for _ in range(2):
                        dc_.qpos[qa] = qk[sd]; mujoco.mj_kinematics(m, dc_); mujoco.mj_comPos(m, dc_)
                        p, R = WB.hand_pose(kin, dc_, sd, t_["point"]); ep = pr - p; er = WB.rotvec(Rr @ R.T)
                        if proj is not None: ep = ep - proj*(proj @ ep)
                        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, dc_, jp, jr, p, kin.hand_body[sd])
                        Ja = np.vstack([jp[:, ad], WB.W_ROT*jr[:, ad]]); e_ = np.concatenate([ep, WB.W_ROT*er])
                        dqk = np.linalg.solve(Ja.T @ Ja + WB.LOOP_DAMP**2*np.eye(7), Ja.T @ e_ + WB.LOOP_DAMP**2*(q_ref[qa] - qk[sd]))
                        qk[sd] = np.clip(qk[sd] + dqk, lo_arm[sd], hi_arm[sd])
                    if s >= 1.0:
                        p, R = WB.hand_pose(kin, d, sd, t_["point"]); ep = pr - p; er = WB.rotvec(Rr @ R.T)
                        if proj is not None: ep = ep - proj*(proj @ ep)
                        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, p, kin.hand_body[sd])
                        Ja = np.vstack([jp[:, ad], WB.W_ROT*jr[:, ad]]); e_ = np.concatenate([ep, WB.W_ROT*er])
                        sag[sd] = np.clip(sag[sd] + WB.K_I*(Ja.T @ np.linalg.solve(Ja @ Ja.T + WB.LOOP_DAMP**2*np.eye(6), e_)), -WB.CORR_MAX, WB.CORR_MAX)
                    corr[sd] = qk[sd] + sag[sd] - q_ref[qa]
            for sd in SIDES:
                cmd = q_ref[kin.arm_q[sd]] + corr[sd]
                tg[arm_a[sd]] = np.clip(cmd, m.actuator_ctrlrange[arm_a[sd], 0], m.actuator_ctrlrange[arm_a[sd], 1])
            tgt_f = tg.copy() if tgt_f is None else tgt_f
            frac_now = frac
        if wr_side and k_c != om_last:
            om_last = k_c; w_ = WB.OMEGA_ARM + frac_now*(OMEGA_CONTACT - WB.OMEGA_ARM)
            for sd in wr_side:
                for a in arm_a[sd]:
                    kp_ = w_*w_*arm_ie[a]; m.actuator_gainprm[a][0] = kp_; m.actuator_biasprm[a][1] = -kp_; m.actuator_biasprm[a][2] = -2.0*np.sqrt(kp_*arm_ie[a])
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        # gravity (+ wrench) feed-forward on the arm servos; the wrench follows the force reference (v1: ramp after t1)
        ff = d.qfrc_bias.copy()
        for sd, f in wr_side.items():
            t_ = [x for x in tasks if x["side"] == sd][0]; p, _ = WB.hand_pose(kin, d, sd, t_["point"])
            jp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, None, p, kin.hand_body[sd])
            ff += frac_now*(jp.T @ np.asarray(f, float))
        for sd in SIDES:
            for a, dof in zip(arm_a[sd], arm_d[sd]):
                d.ctrl[a] = np.clip(tgt_f[a] + ff[dof]/m.actuator_gainprm[a][0], *m.actuator_ctrlrange[a])
        BI.backemf_brake(m, d, S); mujoco.mj_step(m, d)
        # ---- monitors (v1's, plus CoP)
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
        if step % max(1, int(round(0.002/dt))) == 0 and t >= t0:
            cm_, fzc = _cop_measured(m, d, kin)
            if cm_ is not None:
                a_f = min(1.0, 0.002/COP_FILT); cop_f = cm_.copy() if cop_f is None else cop_f + a_f*(cm_ - cop_f)
        if step % max(1, int(round(0.01/dt))) == 0:
            q_ref, inf, s, frac = ref_at(t)
            dk.qpos[:] = q_ref; mujoco.mj_kinematics(m, dk); mujoco.mj_comPos(m, dk)
            st["tilt_dev"] = max(st["tilt_dev"], float(np.arccos(np.clip(d.xmat[kin.torso].reshape(3, 3)[:, 2] @ dk.xmat[kin.torso].reshape(3, 3)[:, 2], -1, 1))))
            st["comz_dev"] = max(st["comz_dev"], float(abs(d.subtree_com[kin.pelvis][2] - dk.subtree_com[kin.pelvis][2])))
            if cop_f is not None and t >= t0 + 0.05:
                cop_plan, _, _ = WB.cop_and_jac(kin, dk, wr_ref(frac, dk), mass)
                fc_m = 0.5*(d.site_xpos[kin.foot_sites[0]][:2] + d.site_xpos[kin.foot_sites[1]][:2]); fc_r = 0.5*(dk.site_xpos[kin.foot_sites[0]][:2] + dk.site_xpos[kin.foot_sites[1]][:2])
                dev = np.abs((cop_f - fc_m) - (cop_plan - fc_r))
                if t < t2: copm["dev_motion"] = np.maximum(copm["dev_motion"], dev)
                else: copm["dev_hold"] = np.maximum(copm["dev_hold"], dev); copm["hold_dev_sum"] += (cop_f - fc_m) - (cop_plan - fc_r); copm["n_hold"] += 1
                A_, b_, _ = WB.support_polygon(kin, d); copm["margin_min"] = min(copm["margin_min"], float(np.min(b_ - A_ @ cop_f)))
            for t_ in tasks:
                p, R = WB.hand_pose(kin, d, t_["side"], t_["point"])
                if t >= t2:
                    ep = float(np.linalg.norm(t_["pos"] - p)); er = WB.rot_angle(t_["R"], R)
                    hold["pos"] = max(hold["pos"], ep); hold["rot"] = max(hold["rot"], er)
                elif t0 + 0.3*T_move <= t <= t1:
                    pr, Rr = WB.hand_pose(kin, dk, t_["side"], t_["point"])
                    motion["pos"] = max(motion["pos"], float(np.linalg.norm(pr - p))); motion["rot"] = max(motion["rot"], WB.rot_angle(Rr, R))
            if t >= t2:
                hold["n"] += 1; lim = m.actuator_forcerange[:, 1]
                hold["sat"] += (np.abs(d.actuator_force) >= 0.99*lim) & (m.actuator_forcelimited > 0)
                for sd in wr_side: force_meas[sd].append(WB._contact_force_hand(m, d, kin, sd).tolist())
            if record and step % max(1, int(round(0.02/dt))) == 0:
                trace.append(d.qpos.copy())
                fc_m = 0.5*(d.site_xpos[kin.foot_sites[0]][:2] + d.site_xpos[kin.foot_sites[1]][:2]); fc_r = 0.5*(dk.site_xpos[kin.foot_sites[0]][:2] + dk.site_xpos[kin.foot_sites[1]][:2])
                cpl = WB.cop_and_jac(kin, dk, wr_ref(frac, dk), mass)[0]
                vcm = P_.com_velocity(m, d); cpm = d.subtree_com[kin.pelvis][:2] + vcm[:2]/np.sqrt(G/max(inf["com_z"], 0.2))
                diag.append(dict(t=round(t, 3), s=round(float(s), 3), frac=round(float(frac), 3), cop_rel=None if cop_f is None else np.round(1000*(cop_f - fc_m), 1).tolist(),
                                 cop_plan_rel=np.round(1000*(cpl - fc_r), 1).tolist(), cp_rel=np.round(1000*(cpm - fc_m), 1).tolist(), com_ref_rel=np.round(1000*inf["cp_off"], 1).tolist(),
                                 com=np.round(d.subtree_com[kin.pelvis], 4).tolist(), tilt=np.round(WB._tilt(d, kin.torso), 3).tolist(), tilt_ref=np.round(inf["tilt"], 3).tolist(),
                                 dq_bal=np.round(dq_bal, 3).tolist(), integ=np.round(integ, 4).tolist(), foot_mm=round(1000*st['foot_travel'], 1), ref_off=np.round(1000*ref_off_last, 1).tolist(), adm={k: round(1000*v, 1) for k, v in adm_n.items()},
                                 sat=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(m.nu) if m.actuator_forcelimited[a] and abs(d.actuator_force[a]) >= 0.99*m.actuator_forcerange[a, 1]],
                                 force={sd: np.round(WB._contact_force_hand(m, d, kin, sd), 1).tolist() for sd in wr_side}))
    fin = []
    for t_ in tasks:
        p, R = WB.hand_pose(kin, d, t_["side"], t_["point"]); fin.append((float(np.linalg.norm(t_["pos"] - p)), WB.rot_angle(t_["R"], R), (t_["pos"] - p).tolist()))
    pel_plan = final_info["pelvis"]
    pelvis_drift = float(np.linalg.norm(d.xpos[kin.pelvis][:2] - pel_plan[:2])); pelvis_raw = float(np.linalg.norm(d.xpos[kin.pelvis][:2] - pel0[:2]))
    sat_frac = float(np.max(hold["sat"]/max(hold["n"], 1)))
    fall = st["nonfoot_floor"] is not None or st["tilt_dev"] > WB.FALL_TILT or st["comz_dev"] > WB.FALL_COMZ
    g = dict(g_pose=hold["pos"] < WB.GATE_POS and hold["rot"] < WB.GATE_ROT, g_self=st["self_contact"] is None, g_fall=not fall,
             g_foot=st["foot_travel"] < WB.GATE_FOOT, g_pelvis=pelvis_drift < WB.GATE_PELVIS, g_env=st["overspeed"] <= WB.OVERSPEED_TOL and sat_frac < WB.SAT_FRAC)
    fmeas = {}
    for sd in wr_side:
        F = np.array(force_meas[sd]) if force_meas[sd] else np.zeros((1, 3)); nrm = np.asarray(wr_side[sd], float)/np.linalg.norm(wr_side[sd])
        fmeas[sd] = (float(np.mean(-F @ nrm)), float(np.linalg.norm(wr_side[sd])))
    if wr_side: g["g_force"] = all(abs(a_ - b_) <= 0.15*b_ for a_, b_ in fmeas.values())
    ok = all(g.values()); reasons = [k[2:] for k, v in g.items() if not v]
    if refused: reasons = ["refused_infeasible"] + reasons
    hold_mean = copm["hold_dev_sum"]/max(copm["n_hold"], 1)
    out = dict(id=target.get("id"), cls=target.get("cls"), sides="+".join(sides), dt=dt, seed=int(seed), mode=f"v2_{body}", ok=bool(ok), reasons=reasons, refused=refused,
               pred_feasible=bool(sol["feasible"]), pred_binding=sol["binding"], pred_res_pos_mm=round(1000*max(sol["residual_pos"]), 3),
               pred_res_rot_deg=round(float(np.degrees(max(sol["residual_rot"]))), 3), pred_com_margin_mm=round(1000*sol["com_margin"], 1),
               pred_com_y_off_mm=round(1000*sol["com_y_off"], 1), pred_trunk_roll=round(sol["trunk_roll"], 3),
               pred_torque_util=round(sol["torque_util_max"], 3), pred_torque_joint=sol["torque_util_joint"],
               hold_pos_mm=round(1000*hold["pos"], 3), hold_rot_deg=round(float(np.degrees(hold["rot"])), 3),
               final_pos_mm=round(1000*max(f[0] for f in fin), 3), final_rot_deg=round(float(np.degrees(max(f[1] for f in fin))), 3),
               final_err_xyz_mm=[[round(1000*v, 2) for v in f[2]] for f in fin],
               motion_pos_mm=round(1000*motion["pos"], 2), motion_rot_deg=round(float(np.degrees(motion["rot"])), 2),
               self_contact=st["self_contact"], nonfoot_floor=st["nonfoot_floor"], hand_floor=st["hand_floor"],
               foot_travel_mm=round(1000*st["foot_travel"], 2), pelvis_drift_mm=round(1000*pelvis_drift, 1), pelvis_raw_mm=round(1000*pelvis_raw, 1),
               tilt_dev=round(st["tilt_dev"], 4), comz_dev_mm=round(1000*st["comz_dev"], 1), overspeed=round(st["overspeed"], 3), sat_frac=round(sat_frac, 3),
               sat_actuator=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(np.argmax(hold["sat"]))) if sat_frac > 0 else None,
               cop_dev_motion_mm=np.round(1000*copm["dev_motion"], 1).tolist(), cop_dev_hold_mm=np.round(1000*copm["dev_hold"], 1).tolist(),
               cop_hold_mean_mm=np.round(1000*hold_mean, 1).tolist(), cop_margin_min_mm=round(1000*copm["margin_min"], 1),
               cp_err_max_mm=np.round(1000*copm["cp_err_max"], 1).tolist(), qp_fail=int(copm["qp_fail"]), n_qp=int(copm["n_qp"]),
               adm_offset_mm={sd: round(1000*adm_n[sd], 2) for sd in wr_side}, corr_max_rad=round(float(max(np.max(np.abs(corr[s_])) for s_ in SIDES)), 4), T_move=round(T_move, 3),
               pelvis_z_plan=round(float(final_info["pelvis"][2]), 3), com_z_plan=round(float(final_info["com_z"]), 3),
               solve_s=round(t_solve, 2), wall_s=round(time.time() - tw, 1), sim_s=round(t3, 2), **{k: bool(v) for k, v in g.items()})
    for sd, (a_, b_) in fmeas.items(): out[f"force_{sd}_mean_N"] = round(a_, 2); out[f"force_{sd}_des_N"] = round(b_, 2)
    if record: out["trace"] = np.array(trace); out["diag"] = diag
    if verbose: print({k: v for k, v in out.items() if k not in ("trace", "diag")}, flush=True)
    return out


# ------------------------------------------------------------------------------------------------ wall push cases
_XFACE = {}
def wall_x_face():
    """The wall face of S1's compare_wall, computed by the same code path (v1 envelope, v1 solve on the throw.setup stance): the
    hands' most protruding collision vertex at the solved free-space pose, + 1 mm (S1: 0.45272 m)."""
    if "x" in _XFACE: return _XFACE["x"]
    import throw as T
    S = T.setup("G1H", ball=False); m = S["m"]; d = mujoco.MjData(m); d.qpos[:] = S["q_settled"]; mujoco.mj_forward(m, d)
    kin = WB.Kin(m, S["q_settled"])
    with envelope(V1_ENVELOPE):
        hands = WB.wall_targets(force=0.0); sol = WB.solve(m, d, hands, kin=kin)
    dd = mujoco.MjData(m); dd.qpos[:] = sol["q"]; mujoco.mj_forward(m, dd)
    prot = max(WB.hand_protrusion(m, dd, kin, h["side"], WB.PALM_C[h["side"]], [1, 0, 0]) for h in hands)
    _XFACE["x"] = 0.40 + prot + 0.001; return _XFACE["x"]


def wall_case(force):
    """Flat palms on a wall at x = 0.40 m (palm normal +x, fingers up, y = +-0.20, z = 0.95), `force` N per palm (S1 compare_wall)."""
    return dict(id=f"wall_{int(round(force))}N", cls="wall", hands=WB.wall_targets(force=float(force)), scene=dict(wall_x=wall_x_face()))


# ------------------------------------------------------------------------------------------------ batteries
DEV_SEED, N_DEV = 101, 6          # S1's dev seed stream (its 20 dev targets are the first 4 per class) extended to 6 per class
SEALED_SEED, N_SEALED = 303, 20   # NEW seed (S1 sealed was 202): 20 per class -> 20 floor, 10 floor-pair, 10 carry, 20 table/low/far
ENVS = dict(v1env=V1_ENVELOPE, v2env=V2_ENVELOPE)


def code_sha():
    h = hashlib.sha256()
    for f in (os.path.abspath(__file__), os.path.abspath(WB.__file__)): h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def subclass(t):
    """bimanual draws alternate carry (even index) / floor pair (odd index), as wholebody.draw_targets declares."""
    if t.get("cls") == "bimanual": return "floor_pair" if int(t["id"].split("_")[-1]) % 2 == 1 else "carry"
    return t.get("cls")


def _job(args):
    target, dt, ver, envn = args
    try:
        if ver == "v1": r = WB.run_target(target, dt, 0, mode="wholebody")
        else: r = run_target(target, dt, 0, env=ENVS[envn])
        r.pop("trace", None); r.pop("diag", None)
    except Exception as ex:
        import traceback
        r = dict(id=target.get("id"), cls=target.get("cls"), dt=dt, ok=False, reasons=["error"], error=repr(ex)[:300], tb=traceback.format_exc()[-800:])
    r.update(ver=ver, env=envn if ver != "v1" else "v1env", subcls=subclass(target))
    return r


def run_battery(tag, targets, arms, workers=4, dts=(0.001, 0.0005)):
    """arms: list of (ver, envn). Writes OUT/<tag>_runs.jsonl incrementally; returns the rows."""
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    if WB._free_gb() < 8.0: raise SystemExit(f"only {WB._free_gb():.1f} GB available; need > 8")
    jobs = [(t, dt, v, e) for t in targets for (v, e) in arms for dt in dts]; t0 = time.time(); rows = []
    with Pool(workers, maxtasksperchild=8) as P, open(f"{OUT}/{tag}_runs.jsonl", "w") as fh:
        for r in P.imap_unordered(_job, jobs, chunksize=1):
            rows.append(r); fh.write(json.dumps(r, default=float) + "\n"); fh.flush()
            print(f"[{len(rows)}/{len(jobs)}] {r.get('ver')}/{r.get('env')} {r.get('id')} dt={r.get('dt')} ok={r.get('ok')} {r.get('reasons')} "
                  f"pos={r.get('hold_pos_mm')} wall={r.get('wall_s')} t={time.time() - t0:.0f}s", flush=True)
    return rows


def summarize(rows, targets):
    """Per arm (ver/env): pass at both dt per target, by class (floor_pair and carry split), Wilson 95%, failures by mechanism;
    plus the paired table of v2 vs v1 on identical targets."""
    arms = sorted(set((r["ver"], r["env"]) for r in rows)); out = dict(arms={}, n_targets=len(targets))
    by = {}
    for r in rows: by.setdefault((r["ver"], r["env"], r["id"]), []).append(r)
    per = {}
    for (v, e) in arms:
        key = f"{v}/{e}"; cls = {}; mech = {}; okmap = {}
        for t in targets:
            rr = by.get((v, e, t["id"]), []); ok = len(rr) == 2 and all(x["ok"] for x in rr); okmap[t["id"]] = ok
            c = cls.setdefault(subclass(t), [0, 0, 0, 0]); c[0] += ok; c[1] += 1
            c[2] += any(x["ok"] for x in rr if abs(x["dt"] - 0.001) < 1e-9); c[3] += any(x["ok"] for x in rr if abs(x["dt"] - 0.0005) < 1e-9)
            for x in rr:
                for y in x.get("reasons", []): mech[y] = mech.get(y, 0) + 1
        k = sum(okmap.values()); n = len(targets)
        out["arms"][key] = dict(pass_both=k, n=n, rate=round(k/max(n, 1), 3), wilson95=WB.wilson(k, n),
                                by_class={c: dict(pass_both=a, n=b, pass_1ms=p1, pass_05ms=p2, wilson95=WB.wilson(a, b)) for c, (a, b, p1, p2) in cls.items()},
                                failures_by_mechanism=mech)
        per[key] = okmap
    keys = list(per)
    if len(keys) >= 2:
        pairs = {}
        for a in keys:
            for b in keys:
                if a >= b: continue
                both = sum(per[a][i] and per[b][i] for i in per[a]); only_a = sum(per[a][i] and not per[b][i] for i in per[a])
                only_b = sum(per[b][i] and not per[a][i] for i in per[a]); neither = sum((not per[a][i]) and (not per[b][i]) for i in per[a])
                pairs[f"{a} vs {b}"] = dict(both=both, only_first=only_a, only_second=only_b, neither=neither)
        out["paired"] = pairs
    out["per_target"] = {k: v for k, v in per.items()}
    return out


def measure_summary(rows):
    """CoP / CP tracking of each arm on the targets it EXECUTED (not refused): the measurement behind the envelope decision."""
    out = {}
    for key in sorted(set((r["ver"], r["env"]) for r in rows)):
        rr = [r for r in rows if (r["ver"], r["env"]) == key and not r.get("refused") and "cop_dev_hold_mm" in r]
        if not rr: continue
        f = lambda k, i: [r[k][i] for r in rr]
        out[f"{key[0]}/{key[1]}"] = dict(
            n_executed=len(rr), falls=sum(not r.get("g_fall", True) for r in rr),
            cop_hold_dev_mm_max=[max(f("cop_dev_hold_mm", 0)), max(f("cop_dev_hold_mm", 1))],
            cop_hold_dev_mm_p90=[float(np.percentile(f("cop_dev_hold_mm", 0), 90)), float(np.percentile(f("cop_dev_hold_mm", 1), 90))],
            cop_hold_mean_abs_mm_max=[max(abs(x) for x in f("cop_hold_mean_mm", 0)), max(abs(x) for x in f("cop_hold_mean_mm", 1))],
            cop_motion_dev_mm_p90=[float(np.percentile(f("cop_dev_motion_mm", 0), 90)), float(np.percentile(f("cop_dev_motion_mm", 1), 90))],
            cop_margin_min_mm_p10=float(np.percentile([r["cop_margin_min_mm"] for r in rr], 10)),
            cop_margin_min_mm_min=float(min(r["cop_margin_min_mm"] for r in rr)),
            tilt_dev_max=float(max(r["tilt_dev"] for r in rr)), foot_travel_mm_max=float(max(r["foot_travel_mm"] for r in rr)),
            deep=[dict(id=r["id"], dt=r["dt"], ok=r["ok"], pelvis_z_plan=r["pelvis_z_plan"], cop_hold=r["cop_dev_hold_mm"], margin=r["cop_margin_min_mm"],
                       tilt_dev=r["tilt_dev"], roll=r.get("pred_trunk_roll"), y_off=r.get("pred_com_y_off_mm")) for r in rr if r["pelvis_z_plan"] < 0.45])
    return out


def _stamp(): return datetime.datetime.now().isoformat(timespec="seconds")


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "smoke"
    os.makedirs(OUT, exist_ok=True)
    if cmd == "smoke":
        for t in WB.draw_targets(DEV_SEED, 1)[:int(argv[2]) if len(argv) > 2 else 3]:
            r = run_target(t, 0.001); print(json.dumps({k: v for k, v in r.items() if k not in ("trace", "diag")}, default=float))
    elif cmd == "dev":
        # development: S1's dev draws (seed 101, 6 per class) + the 20 N wall hold; v2 loop with the v1 envelope (the measurement),
        # with the v2 envelope (the probe), and frozen v1 (paired baseline)
        tg = WB.draw_targets(DEV_SEED, N_DEV) + [wall_case(20.0)]
        tag = argv[2] if len(argv) > 2 else "dev"
        rows = run_battery(tag, tg, [("v2", "v1env"), ("v2", "v2env")])
        old_v1 = f"{OUT}/dev_r1_runs.jsonl"     # frozen v1 (wholebody.py unchanged since r1): its dev rows are reused, not re-run
        if os.path.exists(old_v1): rows += [r for r in (json.loads(l) for l in open(old_v1)) if r["ver"] == "v1"]
        s = summarize(rows, tg); s.update(measure=measure_summary(rows), created=_stamp(), code_sha=code_sha(), envelopes=ENVS, targets=tg)
        json.dump(s, open(f"{OUT}/{tag}_summary.json", "w"), indent=1, default=float)
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets")}, indent=1, default=float))
    elif cmd == "sealed":
        lock = f"{OUT}/sealed.lock"
        if os.path.exists(lock): raise SystemExit(f"sealed set already run ({open(lock).read().strip()}); refusing to run twice")
        # arms: PRIMARY v2 loop / v1 envelope (the pre-declared envelope rule failed on dev, envelope_decision.json); SECONDARY
        # v2 loop / v2 envelope (labelled as not sanctioned by the rule); frozen v1 on the same draw (paired baseline)
        open(lock, "w").write(f"{_stamp()} code {code_sha()} primary v2/v1env secondary v2/v2env baseline v1\n")
        tg = WB.draw_targets(SEALED_SEED, N_SEALED) + [wall_case(20.0), wall_case(40.0)]
        rows = run_battery("sealed", tg, [("v2", "v1env"), ("v2", "v2env"), ("v1", "v1env")])
        s = summarize(rows, tg); s.update(measure=measure_summary(rows), created=_stamp(), code_sha=code_sha(), envelopes=ENVS, targets=tg)
        json.dump(s, open(f"{OUT}/sealed_summary.json", "w"), indent=1, default=float)
        print(json.dumps({k: v for k, v in s.items() if k not in ("per_target", "targets")}, indent=1, default=float))
    else: raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
