"""H3 PEG-IN-HOLE (2026-10-21): stock G1 + Dex3 hand (G1H, standing, balance controller on the legs) picks a peg (1.0 cm
diameter x 6 cm, standing on the table) with the H2 PINCH construction and inserts it 3 cm into a hole in a fixed block on
the table, at 1.0 mm and 0.5 mm radial clearance. Held by contact friction only (no weld anywhere in the scene).

Construction (one for both clearances, nothing tuned per clearance):
  hand spec + peg  ->  H2 grasp rule (pinch: the peg is narrower than the index-middle gap) + pad points + finger apertures
  (precision_pinch.synth, contact height = peg top - 4 mm, the H2 box rule's upper bound; feasible only if the fingertips
  clear the block top by >= 3 mm at full insertion)  ->  force / slip / jamming prediction from the fingertip Jacobians and
  the declared joint ratings (predict)  ->  scaffold: H2 pick (arm IK pre-shape / descend / close / lift), transport to the
  hole with the peg axis set vertical from the perceived peg pose, integral visual servo of the peg tip over the hole,
  then CARTESIAN ADMITTANCE insertion about the peg tip: the hand reference moves with
      v_xy = k_v (hole_xy - tip_xy) + A_f F_xy        (lateral: yield to the wall force, vision pulls to the centre)
      v_z  = clip(A_z (F_z - F_des), -v0, v0)          (push down until the block's reaction reaches F_des)
      w_xy = k_t (a x z)_xy + A_r M_xy                 (tilt: vision rights the axis, the tip moment is yielded to)
  (no scripted spiral or tilt search), where (F, M) is the wrench of the environment on the hand at the peg tip, from the
  arm joints' external torque (an ideal momentum observer: tau_ext = qfrc_constraint on the 7 arm dofs, 10 ms filter;
  G1's arm drives report joint torque), mapped through the 6x7 arm Jacobian; the peg weight is tared before contact.
  -> release (open fingers, retract) -> hard gates at 1 ms AND 0.5 ms on fresh plants, nominal + P1-P4.
CONTACT CONTRACT: precision_pinch.CONTACT on the peg geom with priority 2 (governs hand, table and block contacts alike),
the same noslip 10 and native+multi CCD; block = table solref/solimp.
usage: peg_in_hole.py predict | smoke <clr> [dt] | validate <clr> <z json|zero> | rep <clr> <z json|zero> <seeds>"""
import sys, os, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import branch_i as BI, throw as T, balance as B_
from engine import core, world as W, precision_pinch as PP

OUT = f"{core.RES}/hands/H3_peg_in_hole"
TOP = PP.TOP
PEG = dict(kind="cylinder", size=(0.005, 0.030, 0), mass=0.020, h=0.060, width=0.010)
PP.OBJECTS.setdefault("peg", PEG)               # so the H2 grasp-type rule sees it
PEG_XY = PP.OBJ_XY                              # (0.30, -0.24): the H2 object spot
HOLE_XY = (0.30, -0.10)
BLOCK_H = 0.040; HOLE_DEPTH = 0.035; WALL = 0.015; NSTAVE = 24
CLEARANCE = {"c10": 0.0010, "c05": 0.0005}
DEPTH_GOAL = 0.030; DEPTH_OK = 0.029
LAG = PP.LAG; OMEGA_ARM = PP.OMEGA_ARM; FINGER_KP = PP.FINGER_KP; ARM = PP.ARM; FJ = PP.FJ; G = PP.G; LIFT = 0.10
# admittance / servo gains (spec-derived, PREDICTION.md): F_des well under the axial slip limit of the pinch
F_DES = 4.0; A_Z = 0.004; V0 = 0.010; A_F = 0.002; K_V = 3.0; K_T = 3.0; A_R = 2.0; W_MAX = 0.2; V_LAT_MAX = 0.005
T_INS_MAX = 6.0
# contact height rule. "top" (PREDICTION.md, 56 mm) put the pads 3-8 mm above plan = on the peg's top edge in the first
# smoke (arm tracking error 3-4 mm up, 6 mm lateral); "mid" (amendment after that smoke, before any search) = band centre.
PAD_RULE = os.environ.get("H3_PAD", "first")   # 'first' = H2 (shallowest feasible pad depth), 'deep' = deepest feasible, 'e=0.005' = forced
PLAN_TAG = ("" if PAD_RULE == "first" else "_" + PAD_RULE.replace("=", "")) + ("_skew" if os.environ.get("H3_DOWN", "skew") == "skew" else "")
DOWN_RULE = os.environ.get("H3_DOWN", "skew")   # 'clear' = H2 top-down approach (best link clearance), 'skew' = approach along the pinch skew
# wrench source for the admittance: 'contact' = hand-peg contact forces (default since the first c05 smoke: the arm-dof
# qfrc_constraint also carries joint frictionloss, read 3.6 N with the peg touching nothing); 'observer' = the original
WRENCH = os.environ.get("H3_WRENCH", "contact")
BODYCLEAR = os.environ.get("H3_BODYCLEAR", "1") == "1"
HC_RULE = os.environ.get("H3_HC", "mid")
# proprioceptive correction of the arm before the close (joint encoders -> FK of the grasp centre vs plan, re-IK), N rounds
PCORR = int(os.environ.get("H3_PCORR", "3"))
DBG = [float(x) for x in os.environ.get("H3_DBG", "").split(",") if x]


# ------------------------------------------------------------------------------------------------ scene
def scene(clr, pert=None):
    pert = pert or {}; c = CLEARANCE[clr]; R = PEG["size"][0] + c
    dx, dy, yaw = pert.get("dx", 0.0), pert.get("dy", 0.0), pert.get("yaw", 0.0); hx, hy = pert.get("hx", 0.0), pert.get("hy", 0.0)
    desc = json.dumps(dict(v=1, p=PEG, c=PP.CONTACT, t=PP.TABLE_CONTACT, top=TOP, xy=PEG_XY, hole=HOLE_XY, R=R, bh=BLOCK_H, hd=HOLE_DEPTH, w=WALL, n=NSTAVE, d=[dx, dy, yaw, hx, hy]), sort_keys=True)
    path = f"{W.SCENE_DIRS['G1H']}/scene_h3peg_{hashlib.sha256(desc.encode()).hexdigest()[:10]}.xml"
    if os.path.exists(path): return path
    spec = mujoco.MjSpec.from_file(W.BASE["G1H"])
    b = spec.worldbody.add_body(name="table", pos=[0.45, -0.15, TOP - 0.02])
    g = b.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.20, 0.30, 0.02], mass=0.0, rgba=[0.6, 0.45, 0.3, 1])
    g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
    # block: a ring of NSTAVE box staves whose inner faces are the tangent planes of radius R (a 24-gon hole, sharp edge,
    # no chamfer) + a floor, fixed (no joint) on the table
    bk = spec.worldbody.add_body(name="block", pos=[HOLE_XY[0] + hx, HOLE_XY[1] + hy, TOP])
    zc = BLOCK_H - HOLE_DEPTH/2; ht = R*np.tan(np.pi/NSTAVE) + 1e-4
    for k in range(NSTAVE):
        a = 2*np.pi*k/NSTAVE; q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, [0, 0, 1], a)
        g = bk.add_geom(name=f"stave{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[WALL/2, ht + WALL*np.tan(np.pi/NSTAVE), HOLE_DEPTH/2],
                        pos=[(R + WALL/2)*np.cos(a), (R + WALL/2)*np.sin(a), zc], quat=q.tolist(), mass=0.0, rgba=[0.35, 0.4, 0.5, 1])
        g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
    fh = (BLOCK_H - HOLE_DEPTH)/2
    g = bk.add_geom(name="block_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[R + WALL, R + WALL, fh], pos=[0, 0, fh], mass=0.5, rgba=[0.35, 0.4, 0.5, 1])
    g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, [0, 0, 1], yaw)
    pos = [PEG_XY[0] + dx, PEG_XY[1] + dy, TOP + PEG["h"]/2 + 1e-4]
    ob = spec.worldbody.add_body(name="obj", pos=pos, quat=q.tolist()); ob.add_freejoint(name="obj_free")
    g = ob.add_geom(name="obj_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=list(PEG["size"]), mass=PEG["mass"], rgba=[0.9, 0.3, 0.2, 1])
    C = PP.CONTACT; g.condim = C["condim"]; g.friction = list(C["friction"]); g.solref = list(C["solref"]); g.solimp = list(C["solimp"]); g.priority = C["priority"]
    for k in spec.keys:
        k.qpos = list(k.qpos) + pos + q.tolist()
        if len(k.qvel): k.qvel = list(k.qvel) + [0.0]*6
    assert len(spec.equalities) == 0, "no welds"
    spec.compile(); open(path, "w").write(spec.to_xml()); return path


# ------------------------------------------------------------------------------------------------ grasp plan (spec)
def peg_plan(hand, verbose=False):
    """H2 synthesis for a vertical cylinder: pinch (rule), opposition across the peg, phi = 0 (vertical face), contact
    height h_c = H - 4 mm; pad depth e scanned {1.5, 3, 5, 8} mm; feasible = exact opposition + table/link clearance (H2)
    + the contacting fingertips >= 3 mm above the block top at full insertion (h_c - depth - tip_below >= 3 mm)."""
    H = PEG["h"]; w = PEG["width"]; gt = PP.grasp_type("peg"); cands = []
    for e in (0.0015, 0.003, 0.005, 0.008):
        h_c = H - 0.004; q, fr = PP.synth(hand, gt, w, e, h_c, H, phi=0.0)
        if HC_RULE == "mid":     # centre of the feasible band [depth + tip_below + 3 mm, H - 4 mm]: equal margin to the peg top and the block top
            h_c = 0.5*((DEPTH_GOAL + fr["tip_below_c"] + 0.003) + (H - 0.004)); q, fr = PP.synth(hand, gt, w, e, h_c, H, phi=0.0)
        if DOWN_RULE == "skew":
            # SKEW-ALIGNED APPROACH (amendment after the first validation, before any search): the stock Dex3 thumb-index pinch
            # cannot be made antipodal (kinematic floor ~10 deg, 13 deg here, both pad normals tilted to the SAME side). With
            # the H2 top-down approach that skew lies across the peg axis: a V-wedge that ejects the cylinder sideways (seen:
            # wedge 13 -> 27 deg, peg squeezed out at mu 0.72). Turning the hand about u so the approach axis 'down' (= the peg
            # axis) is the skew direction puts the skew ALONG the cylinder, where it is absorbed by the pad's lengthwise
            # curvature and carried by axial friction; the residual third-axis components cancel (a harmless spin couple).
            sk = fr["nF"] + fr["nT"]; sk = sk - (sk @ fr["u"])*fr["u"]; sk /= np.linalg.norm(sk); V = hand.verts_hand(); best_ = None
            for sg in (1.0, -1.0):
                dn = sg*sk; ext = max(float((V[k] @ dn).max()) for k in V) - float(fr["c"] @ dn)   # deepest hand point below the contact
                if best_ is None or ext < best_[0]: best_ = (ext, dn)
            fr = dict(fr, down_clear=fr["down"], down=best_[1], tip_below_c=best_[0], skew_deg=float(np.degrees(np.arccos(min(1.0, fr["nF"] @ fr["u"])))),
                      third_nF=float(fr["nF"] @ np.cross(best_[1], fr["u"])), third_nT=float(fr["nT"] @ np.cross(best_[1], fr["u"])))
            if HC_RULE == "mid": h_c = 0.5*((DEPTH_GOAL + best_[0] + 0.003) + (H - 0.004))
            fr["clear_score"] = 0.0 if h_c - best_[0] >= 0.003 else -1.0
        ins = h_c - DEPTH_GOAL - fr["tip_below_c"]
        feas = fr["cost"] < 1e-3 and fr["clear_score"] > -1e-4 and ins >= 0.003
        cands.append((feas, fr["clear_score"], dict(gtype=gt, e=e, h_c=h_c, H=H, w=w, phi=0.0, q=q, frame=fr, insert_clear=float(ins))))
        if verbose: print("e", e, "h_c", round(1000*h_c, 1), "cost", round(fr["cost"], 6), "tip_below", round(1000*fr["tip_below_c"], 1), "ins_clear", round(1000*ins, 1), feas, flush=True)
        if feas and PAD_RULE == "first": break
        if PAD_RULE.startswith("e=") and abs(e - float(PAD_RULE[2:])) < 1e-9: cands = [cands[-1]]; break
    best = max(cands, key=lambda c: (c[0], c[2]["e"] if PAD_RULE == "deep" else c[1])); P = best[2]; P["feasible"] = bool(best[0]); return P


def save_plan(P):
    ser = dict({k: v for k, v in P.items() if k not in ("frame", "q")}, q=P["q"], frame={k: (np.asarray(v).tolist() if hasattr(v, "__len__") else v) for k, v in P["frame"].items()})
    os.makedirs(OUT, exist_ok=True); json.dump(ser, open(f"{OUT}/plan{PLAN_TAG}.json", "w"), indent=1, default=float)


def load_plan():
    P = json.load(open(f"{OUT}/plan{PLAN_TAG}.json")); P["frame"] = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in P["frame"].items()}; return P


def predict(write=True):
    m = mujoco.MjModel.from_xml_path(W.BASE["G1H"]); hand = PP.Hand(m); jid, _ = PP._ids(m)
    rating = {n: float(m.jnt_actfrcrange[jid(n)][1]) for n in FJ}
    P = peg_plan(hand, verbose=True); save_plan(P); fr = P["frame"]; hand.set(P["q"]); u = fr["u"]
    def nmax(fn, sign):
        Jh = hand.jac(fn, P["e"]); lim = []
        for n in [n for n in FJ if n.split("_")[2] == fn]:
            k = abs(float(Jh[:, hand.dof[n]] @ (sign*u)))
            if k > 1e-6: lim.append((rating[n]/k, n))
        return min(lim) if lim else (0.0, None)
    NT = nmax("thumb", 1.0); NI = nmax("index", -1.0); Nmax = min(NT[0], NI[0])
    mu, mu_t = PP.CONTACT["friction"][0], PP.CONTACT["friction"][1]; frac0 = PP.grip_frac(0.0)   # z = 0: the H2 default 0.6
    N0 = frac0*Nmax                                # thumb_0 runs at its full rating; the limiting joints scale with frac
    mg = PEG["mass"]*G; r = PEG["size"][0]; L_tip = P["h_c"]
    F_ax_slip = 2*mu*N0                            # axial force that slides the peg through the pads
    tau_piv_u = 2*mu_t*N0                          # torsional friction: pivot about the pinch axis u
    tau_piv_a = 2*mu*N0*r                          # pivot about the third axis (pads slide opposite ways along the peg)
    rows = {}
    for clr, c in CLEARANCE.items():
        D = 2*(r + c); dd = 2*r; cr = (D - dd)/D
        rows[clr] = dict(radial_clearance_mm=1000*c, hole_D_mm=round(1000*D, 2), clearance_ratio_c=round(cr, 4),
                         wedge_tilt_deg=round(float(np.degrees(cr/mu)), 2),               # Whitney: wedging possible iff theta0 > c/mu
                         two_point_tilt_deg_within_30mm=round(float(np.degrees((D - dd)/DEPTH_GOAL)), 2),   # two-point contact before full depth iff theta > (D-d)/l
                         lateral_entry_tol_mm=1000*c,                                    # flat end, sharp edge, no chamfer
                         wedge_depth_mm=round(1000*mu*D, 2))                             # two-point contact shallower than mu D can wedge
    out = dict(rating_Nm=rating, plan=dict(gtype=P["gtype"], e_mm=1000*P["e"], h_c_mm=1000*P["h_c"], feasible=P["feasible"], synth_cost=round(fr["cost"], 6),
               tip_below_contact_mm=round(1000*fr["tip_below_c"], 1), tips_above_block_at_full_insert_mm=round(1000*P["insert_clear"], 1),
               others_above_contact_mm=round(1000*fr["others_above_c"], 1), q={k: round(float(v), 3) for k, v in P["q"].items()}),
               N_thumb_max=round(NT[0], 2), thumb_limiting=NT[1], N_index_max=round(NI[0], 2), index_limiting=NI[1], N_grip_max=round(Nmax, 2),
               grip_frac_z0=frac0, N_grip_z0=round(N0, 2), weight_N=round(mg, 3), mu=mu, mu_torsion_m=mu_t,
               lift_margin=round(2*mu*N0/mg, 1), F_axial_slip_N=round(F_ax_slip, 2), F_des_N=F_DES, F_des_over_slip=round(F_DES/F_ax_slip, 3),
               tau_pivot_u_Nm=round(tau_piv_u, 4), F_tip_to_pivot_u_N=round(tau_piv_u/L_tip, 3), tau_pivot_a_Nm=round(tau_piv_a, 4), F_tip_to_pivot_a_N=round(tau_piv_a/L_tip, 3),
               compliance_centre_above_tip_mm=round(1000*L_tip, 1), clearances=rows)
    if write: json.dump(out, open(f"{OUT}/prediction{PLAN_TAG}.json", "w"), indent=1, default=float)
    return out


# ------------------------------------------------------------------------------------------------ plant
def plant(clr, dt, pert=None, seed=None):
    path = scene(clr, pert); S0 = T.setup("G1H", mjcf=path, ball=False)
    seed = 0 if seed is None else int(seed)    # determinism fix 2026-10-21: no unseeded draw; default seed 0
    cb = float(np.random.default_rng(seed).random())
    S = T.setup("G1H", mjcf=path, ball=False, start=np.array(S0["q0"]) + 1e-9*cb, tag=("h3", dt)); S["start_seed"] = seed
    if BI.ROBOTS["G1H"].get("settle_feedforward"):
        Sb = T.setup("G1H", ball=False)
        if Sb.get("settle_cert_tau") is not None: S["settle_tau_ff"] = np.asarray(Sb["settle_cert_tau"])
    S["m"].opt.noslip_iterations = PP.NOSLIP
    S["m"].opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    assert S["m"].neq == 0, "no welds"
    BI.apply_dt(S, dt); BI.settle(S); return S


NZ = 7   # H2 pick parameters (grasp centre offset 3, pre-shape margin, grip fraction, hand yaw, tilt about u); z = 0: spec scaffold


def rollout(S, clr, z, plan, pert=None, record=False, verbose=False):
    pert = pert or {}; m = S["m"]; d = mujoco.MjData(m); dt = m.opt.timestep; BI.settle(S); BI._set_capacity_limits(m, S, None)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; mujoco.mj_forward(m, d)
    z = np.asarray(z, float); off = np.array(z[0:3])*0.01; margin = 0.010 + 0.01*z[3]; frac = PP.grip_frac(z[4]); yaw = 0.3*z[5]; tilt = 0.3*z[6]
    jid, bid = PP._ids(m); hb = bid("right_wrist_yaw_link"); ob = bid("obj"); oa = int(m.jnt_qposadr[jid("obj_free")])
    J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = [aid_of[jid(n)] for n in ARM]; arm_q = [int(m.jnt_qposadr[jid(n)]) for n in ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in ARM]
    fa = [aid_of[jid(n)] for n in FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in FJ]
    ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(S); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(S["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(arm_a)
    for i, a in enumerate(J["aid"]):
        om = OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    hand = PP.Hand(m); Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, FINGER_KP, 2*np.sqrt(FINGER_KP*I), tau*(frac if n != "right_hand_thumb_0_joint" else 1.0))
    from engine import grip_reflex as GR; RX = GR.GripReflex(m, [ob], PEG['mass'], frac, fa, FJ)     # grip-load reflex (GRIP_REFLEX=1 active, else monitor only)
    q_g = plan["q"]; fr = plan["frame"]; u_h = fr["u"]; c_h = fr["c"]
    q_open, _ = PP.synth(hand, plan["gtype"], plan["w"] + 2*margin, plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=0.0)
    q_close, _ = PP.synth(hand, plan["gtype"], max(plan["w"] - 0.03, 0.002), plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=0.0)
    def rot(axis, ang):
        q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), ang); Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q); return Rm.reshape(3, 3)
    down_h = rot(u_h, tilt) @ np.asarray(fr["down"], float); third_h = np.cross(down_h, u_h)
    def R_of(ux):
        ux = np.array(ux, float); ux[2] = 0; ux /= np.linalg.norm(ux); uw = rot([0, 0, 1], yaw) @ ux; third_w = np.cross([0, 0, -1.0], uw)
        return np.stack([uw, [0, 0, -1.0], third_w], 1) @ np.stack([u_h, down_h, third_h], 1).T
    base = [np.array([np.cos(a_), np.sin(a_), 0.0]) for a_ in np.arange(8)*np.pi/4]     # H2 rule for a round object: 8 yaws
    p_obj = d.xpos[ob].copy(); p_c = np.array([p_obj[0], p_obj[1], TOP + plan["h_c"]]) + off
    lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in ARM])
    def dk_new(fingers=q_open):
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        for n, qa_ in zip(FJ, fq): dk.qpos[qa_] = fingers[n]
        return dk
    def score(dn_h):
        nonlocal down_h, third_h
        down_h = dn_h; third_h = np.cross(down_h, u_h); sc = []
        for ux in base:
            dk = dk_new(); e1 = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0, 0, 0.12]), R_of(ux)); e2 = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c, R_of(ux))
            sc.append((e1[0] + e2[0] + 0.05*(e1[1] + e2[1]), max(e1[0], e2[0]), ux))
        return min(sc, key=lambda c: c[0])
    reach = None
    if "down_clear" in fr:
        # REACH SCAN about u from the skew-aligned approach toward the H2 top-down one: the first rotation that the arm reaches
        # (IK residual < 1 mm) and whose hand clears the block top at full insertion (deepest point <= h_c - depth - 3 mm)
        d0 = down_h.copy(); dc = np.asarray(fr["down_clear"], float); th = float(np.arctan2(np.cross(d0, dc) @ u_h, d0 @ dc)); Vh = hand.verts_hand(); tried = []
        hand.set(q_g)
        for k in range(11):
            dn = rot(u_h, k/10*th) @ d0; Vh = hand.verts_hand(); ext = max(float((Vh[b_] @ dn).max()) for b_ in Vh) - float(c_h @ dn)
            if ext > plan["h_c"] - DEPTH_GOAL - 0.003: tried.append((k, round(1000*ext, 1), None)); continue
            b_ = score(dn); tried.append((k, round(1000*ext, 1), round(1000*b_[1], 1)))
            if b_[1] < 0.001: break
        ok_ = [t_ for t_ in tried if t_[2] is not None]; kk = min(ok_, key=lambda t_: (t_[2] >= 1.0, t_[0] if t_[2] < 1.0 else t_[2]))[0] if ok_ else 10
        down_h = rot(u_h, kk/10*th) @ d0; third_h = np.cross(down_h, u_h)
        sk_ = fr["nF"] + fr["nT"]; reach = dict(rot_deg=round(float(np.degrees(kk/10*th)), 1), of_deg=round(float(np.degrees(th)), 1), across_axis_skew=round(float(abs(sk_ @ third_h)/2), 3), tried=tried)
    best = score(down_h); R_star = R_of(best[2]); dk = dk_new(); ik_e = []
    for dz in (0.12, 0.0, LIFT):
        ik_e.append(PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0, 0, dz]), R_star))
        if dz == 0.12: q_pre = dk.qpos[arm_q].copy()
        elif dz == 0.0: q_grasp = dk.qpos[arm_q].copy()
        else: q_lift = dk.qpos[arm_q].copy()
    dk.qpos[arm_q] = q_pre; PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, np.array([0.12, p_c[1], TOP + 0.22]), R_star); q_via = dk.qpos[arm_q].copy()
    # PRE-SHAPE CLEARANCE CERTIFICATE (the H2 repair rule, on for H3): at the grasp pose with the open pre-shape every hand
    # geom must clear the peg by >= 3 mm (a 6:1 peg topples at 0.03 N); the opening widens in 3 mm steps (<= 5) until it does
    hg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand")} and (m.geom_contype[g] or m.geom_conaffinity[g])]
    ogid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); ft = np.zeros(6); pre_clear = []
    for k_ in range(6):
        dc = mujoco.MjData(m); dc.qpos[:] = d.qpos; dc.qpos[arm_q] = q_grasp
        for n, qa_ in zip(FJ, fq): dc.qpos[qa_] = q_open[n]
        mujoco.mj_forward(m, dc); cl = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])): float(mujoco.mj_geomDistance(m, dc, g, ogid, 0.05, ft)) for g in hg}
        worst = min(cl, key=cl.get); pre_clear.append((round(1000*margin, 1), worst.replace("right_hand_", ""), round(1000*cl[worst], 1)))
        if cl[worst] >= 0.003 or k_ == 5: break
        margin += 0.003; q_open, _ = PP.synth(hand, plan["gtype"], plan["w"] + 2*margin, plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=0.0)
    q_arm0 = d.qpos[arm_q].copy(); qf0 = d.qpos[fq].copy(); qo = np.array([q_open[n] for n in FJ]); vc = np.array([q_close[n] for n in FJ])
    # perception (true pose + declared bias on the hole position)
    hole = np.array([HOLE_XY[0] + pert.get("hx", 0.0) + pert.get("bx", 0.0), HOLE_XY[1] + pert.get("hy", 0.0) + pert.get("by", 0.0)])
    hole_true = np.array([HOLE_XY[0] + pert.get("hx", 0.0), HOLE_XY[1] + pert.get("hy", 0.0)]); z_top = TOP + BLOCK_H; Rh_ = CLEARANCE[clr] + PEG["size"][0]
    def peg_pose():
        Rp = d.xmat[ob].reshape(3, 3); a = Rp[:, 2].copy()
        if a[2] < 0: a = -a
        return d.xpos[ob] - 0.5*PEG["h"]*a, a                     # tip (lower end centre), axis pointing up
    Rtb = rot([1.0, 0, 0], pert.get("tb", 0.0))
    def peg_seen():                                                # perceived pose: true tip, axis with the declared tilt bias
        tp_, a_ = peg_pose(); return tp_, Rtb @ a_
    # schedule (pick = H2; then transport, servo, insert, release)
    t_pre, t_desc = 2.0, 3.2; t_cs = t_desc + 0.3 + 0.25*PCORR; t_close = t_cs + 0.6; t_lift = t_close + 0.4; PC = dict(q=q_grasp, k=-1, err=[]); t_lift_end = t_lift + 1.5; t_tr = t_lift_end + 0.5; t_srv = t_tr + 1.5; t_srv_end = t_srv + 1.5
    def smooth(x): x = float(np.clip(x, 0, 1)); return x*x*(3 - 2*x)
    st = dict(nonfoot=False, upright_min=1.0, peg_table_after_lift=False); fl = S["floor"]; feet = S["foot_geoms"]
    robot_geoms = {g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == int(m.body_rootid[bid("pelvis")])}; tb = bid("torso_link")
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == hb}
    arm_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(("right_shoulder", "right_elbow", "right_wrist", "right_hand"))}
    tbl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
    blk = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == bid("block")}
    alpha = dt/((PP.PLANT_LAG or LAG) + dt); a_tau = 0.002/(0.010 + 0.002); tg = np.array(d.ctrl); tgt_f = None; fz_prev = 1e3
    mode = "pick"; q_cmd = None; tau_f = np.zeros(7); wr_f = np.zeros(6); w0 = None; w_acc = []; t_ins0 = None; t_rel = None; q_rel = None
    z_peg0 = float(d.xpos[ob][2]); lift = 0.0; trace = []; ins = dict(F_true_max=0.0, F_est_max=0.0, F_lat_true_max=0.0, t_ins=None, depth_max=0.0, slip_ins=0.0, F_true_mean=[])
    rel_ins0 = None; srv_err = []; t_end = t_srv_end + T_INS_MAX + 3.0; nsteps = int(t_end/dt); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    arm_g = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in arm_bodies - hand_bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
    body_g = [g for g in robot_geoms if int(m.geom_bodyid[g]) not in arm_bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
    def body_clear(dk_):
        ft_ = np.zeros(6); return min(float(mujoco.mj_geomDistance(m, dk_, ga, gb, 0.05, ft_)) for ga in arm_g + sorted(hand_bodies_g) for gb in body_g)
    hand_bodies_g = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in hand_bodies and (m.geom_contype[g] or m.geom_conaffinity[g])}
    def jac_tip(p):
        mujoco.mj_jac(m, d, jp, jr, p, hb); return np.vstack([jp[:, arm_d], jr[:, arm_d]])
    def dik(Jt, v6, w_rot=0.3):
        Wm = np.diag([1, 1, 1, w_rot, w_rot, w_rot]); Jw = Wm @ Jt
        return Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-6*np.eye(6), Wm @ v6)
    s_end = nsteps
    for s in range(nsteps):
        t = s*dt; k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
            if WRENCH == "observer": tau_f += a_tau*(d.qfrc_constraint[arm_d] - tau_f)
            else:      # wrist wrench at the peg tip from the hand-peg contact forces (the noise-free observer without joint friction)
                tip_, _ = peg_pose(); wr_ = np.zeros(6)
                for ci in range(d.ncon):
                    c = d.contact[ci]
                    if og not in (c.geom1, c.geom2): continue
                    oth = c.geom2 if c.geom1 == og else c.geom1
                    if int(m.geom_bodyid[oth]) not in hand_bodies: continue
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); Fc = c.frame.reshape(3, 3).T @ fv[:3]; Fh = Fc if c.geom2 == oth else -Fc
                    wr_[:3] += Fh; wr_[3:] += np.cross(c.pos - tip_, Fh)
                wr_f += a_tau*(wr_ - wr_f)
            if t < 1.2: qa_t = q_arm0 + smooth((t - 0.3)/0.9)*(q_via - q_arm0); qf_t = qf0 + smooth((t - 0.3)/1.0)*(qo - qf0)
            elif t < t_pre: qa_t = q_via + smooth((t - 1.2)/(t_pre - 1.2))*(q_pre - q_via); qf_t = qo
            elif t < t_desc: qa_t = q_pre + smooth((t - t_pre)/(t_desc - t_pre))*(q_grasp - q_pre); qf_t = qo
            elif t < t_desc + 0.3: qa_t = q_grasp; qf_t = qo          # dwell: let the arm servo settle before measuring
            elif t < t_cs:
                k_ = int((t - t_desc - 0.3)/0.25)
                if k_ != PC["k"]:
                    PC["k"] = k_; Rh = d.xmat[hb].reshape(3, 3); err = p_c - (d.xpos[hb] + Rh @ c_h); PC["err"].append(np.round(1000*err, 1).tolist())
                    err = err*min(1.0, 0.008/max(np.linalg.norm(err), 1e-9)); PC["corr"] = PC.get("corr", np.zeros(3)) + err
                    dk2 = dk_new(); dk2.qpos[arm_q] = PC["q"]; PP.arm_ik(m, dk2, arm_q, arm_d, lo, hi, hb, c_h, p_c + PC["corr"], R_star); PC["q0"] = PC["q"]; PC["q"] = dk2.qpos[arm_q].copy()
                    PP.arm_ik(m, dk2, arm_q, arm_d, lo, hi, hb, c_h, p_c + PC["corr"] + np.array([0, 0, LIFT]), R_star); q_lift = dk2.qpos[arm_q].copy()
                qa_t = PC["q0"] + smooth((t - t_desc - 0.3 - 0.25*k_)/0.15)*(PC["q"] - PC["q0"]); qf_t = qo
            elif t < t_close: qa_t = PC["q"]; qf_t = qo + smooth((t - t_cs)/(t_close - t_cs))*(vc - qo)
            elif t < t_lift: qa_t = PC["q"]; qf_t = vc
            elif t < t_tr: qa_t = PC["q"] + smooth((t - t_lift)/(t_lift_end - t_lift))*(q_lift - PC["q"]); qf_t = vc
            elif mode == "pick":       # TRANSPORT: hand pose that puts the perceived tip 3 cm over the hole with the peg axis vertical
                lift = float(d.xpos[ob][2]) - z_peg0; tip, a = peg_seen(); Rh = d.xmat[hb].reshape(3, 3); tip_l = Rh.T @ (tip - d.xpos[hb])
                ax = np.cross(a, [0, 0, 1.0]); sa = np.linalg.norm(ax); Rc = rot(ax/sa, float(np.arcsin(min(sa, 1.0)))) if sa > 1e-6 else np.eye(3)
                # BODY-CLEARANCE YAW (amendment after the v2 validation): the peg is axisymmetric, so the hand may turn freely about
                # the peg axis; take the first yaw (0, +-15, +-30, +-45 deg) whose arm clears the torso/legs by >= 15 mm at the
                # transport pose AND at full insertion depth (v2: P2/P4 shoulder_yaw struck the torso at 25 mm depth -> 1 mm tip
                # jump -> wall wedge at 75-150 N)
                yaw_try = []
                for psi in ((0.0,) if not BODYCLEAR else (0.0, 0.26, -0.26, 0.52, -0.52, 0.79, -0.79)):
                    Rt = rot([0, 0, 1.0], psi) @ Rc @ Rh; dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = q_lift
                    e_tr = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, tip_l, np.array([hole[0], hole[1], z_top + 0.03]), Rt); q_try = dk.qpos[arm_q].copy(); mujoco.mj_kinematics(m, dk); cl1 = body_clear(dk)
                    e_en = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, tip_l, np.array([hole[0], hole[1], z_top - DEPTH_GOAL - 0.001]), Rt); mujoco.mj_kinematics(m, dk); cl2 = body_clear(dk)
                    yaw_try.append((round(float(np.degrees(psi))), round(1000*min(cl1, cl2), 1), round(1000*max(e_tr[0], e_en[0]), 2), q_try, e_tr))
                    if min(cl1, cl2) >= 0.015 and max(e_tr[0], e_en[0]) < 0.001: break
                ok_y = [y for y in yaw_try if y[2] < 1.0]; ysel = max(ok_y or yaw_try, key=lambda y: (y[1] >= 15.0, -abs(y[0]) if y[1] >= 15.0 else y[1]))
                q_tr = ysel[3]; ik_e.append(ysel[4]); st["yaw_try"] = [y[:3] for y in yaw_try]; st["yaw_sel"] = ysel[:3]
                mode = "transport"; qa_t = q_lift; qf_t = vc
            elif mode == "transport":
                qa_t = q_lift + smooth((t - t_tr)/(t_srv - t_tr))*(q_tr - q_lift); qf_t = vc
                if t >= t_srv: mode = "servo"; q_cmd = q_tr.copy()
            elif mode in ("servo", "insert"):
                tip, a = peg_seen(); Jt = jac_tip(tip); wr = np.linalg.solve(Jt @ Jt.T + 1e-6*np.eye(6), Jt @ tau_f) if WRENCH == "observer" else wr_f.copy()    # (F, M) of the environment on the hand at the tip
                e_xy = hole - tip[:2]; w_t = K_T*np.cross(a, [0, 0, 1.0]); w_t[2] = 0.0
                if mode == "servo":
                    z_t = z_top + 0.004; v = np.array([K_V*e_xy[0], K_V*e_xy[1], K_V*(z_t - tip[2])]); w_acc.append(wr)
                    if len(w_acc) > 100: w_acc.pop(0)
                    if t >= t_srv_end or (t >= t_srv + 0.8 and np.linalg.norm(e_xy) < 2e-4 and abs(z_t - tip[2]) < 5e-4 and np.linalg.norm(w_t) < K_T*0.01):
                        mode = "insert"; t_ins0 = t; w0 = np.mean(w_acc, 0); srv_err = [round(1000*float(np.linalg.norm(hole_true - tip[:2])), 3), round(float(np.degrees(np.arccos(min(1.0, a[2])))), 3)]
                        Rh = d.xmat[hb].reshape(3, 3); rel_ins0 = Rh.T @ (d.xpos[ob] - d.xpos[hb])
                    wv = w_t
                else:
                    wd = wr - w0; F, M = wd[:3], wd[3:]
                    vxy = np.clip(K_V*e_xy + A_F*F[:2], -V_LAT_MAX, V_LAT_MAX); vz = float(np.clip(A_Z*(F[2] - F_DES), -V0, V0))
                    depth = z_top - tip[2]
                    if depth >= DEPTH_GOAL + 0.001: vz = 0.0
                    v = np.array([vxy[0], vxy[1], vz]); wv = w_t + A_R*np.array([M[0], M[1], 0.0]); wv = np.clip(wv, -W_MAX, W_MAX)
                    ins["F_est_max"] = max(ins["F_est_max"], float(F[2])); ins["depth_max"] = max(ins["depth_max"], float(depth))
                    Rh = d.xmat[hb].reshape(3, 3); ins["slip_ins"] = max(ins["slip_ins"], float(np.linalg.norm(Rh.T @ (d.xpos[ob] - d.xpos[hb]) - rel_ins0)))
                    if depth >= DEPTH_GOAL + 0.0005 or t - t_ins0 > T_INS_MAX:
                        mode = "release"; t_rel = t; ins["t_ins"] = round(t - t_ins0, 3); q_rel = q_cmd.copy()
                        ins["held_at_release"] = any(int(m.geom_bodyid[c.geom2 if c.geom1 == og else c.geom1]) in hand_bodies for c in d.contact[:d.ncon] if og in (c.geom1, c.geom2))
                        ins["depth_at_release"] = float(depth)
                if mode in ("servo", "insert"):
                    q_cmd = np.clip(q_cmd + dik(Jt, np.concatenate([v, wv]))*0.002, lo, hi)
                qa_t = q_cmd; qf_t = vc
            if mode == "release":      # open the fingers (0.5 s), then raise the hand 6 cm (1 s), then hold
                qf_t = vc + smooth((t - t_rel)/0.5)*(qo - vc)
                if t - t_rel > 0.6:
                    if q_cmd is q_rel:
                        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = q_rel; mujoco.mj_kinematics(m, dk); Rh = dk.xmat[hb].reshape(3, 3)
                        PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, np.zeros(3), dk.xpos[hb] + np.array([0, 0, 0.06]), Rh.copy()); q_cmd = dk.qpos[arm_q].copy()
                    qa_t = q_rel + smooth((t - t_rel - 0.6)/1.0)*(q_cmd - q_rel)
                else: qa_t = q_rel
                if t - t_rel > 2.6: s_end = s
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for (a_, dof, qad, tau, kp, kd) in S["held"]:
                if a_ not in fa: tg[a_] = S["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
            RX.tick(m, d, t, (t >= t_close and mode != 'release'))
        if s >= s_end: break
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        RX.step(m); BI.backemf_brake(m, d, S); mujoco.mj_step(m, d)
        if s % 5 == 0:
            fz = 0.0; fb = np.zeros(3); peg_tbl = False; hl = set()
            for ci in range(d.ncon):
                c = d.contact[ci]
                if fl in (c.geom1, c.geom2):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]; oth = c.geom2 if c.geom1 == fl else c.geom1
                    if oth not in feet and oth in robot_geoms: st["nonfoot"] = True
                if og in (c.geom1, c.geom2):
                    oth = c.geom2 if c.geom1 == og else c.geom1
                    if oth == tbl: peg_tbl = True
                    if int(m.geom_bodyid[oth]) in hand_bodies: hl.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])).replace("right_hand_", ""))
                if c.geom1 in robot_geoms and c.geom2 in robot_geoms and "self" not in st:
                    b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                    if (b1 in arm_bodies) != (b2 in arm_bodies):
                            st["self"] = (round(t, 3), mode, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2))
                for env_, key_ in ((blk, "robot_block"), ({tbl}, "robot_table")):
                    if (c.geom1 in env_ or c.geom2 in env_) and (c.geom2 if c.geom1 in env_ else c.geom1) in robot_geoms and key_ not in st:
                        st[key_] = (round(t, 3), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2 if c.geom1 in env_ else c.geom1])))
                if og in (c.geom1, c.geom2):
                    oth = c.geom2 if c.geom1 == og else c.geom1
                    if oth in blk:
                        if "first_block" not in st:
                            tp_, ax_ = peg_pose(); st["first_block"] = dict(t=round(t, 3), mode=mode, geom=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, oth), pos_tip_mm=np.round(1000*(c.pos - tp_), 2).tolist(),
                                                                            tip_off_mm=np.round(1000*(tp_[:2] - hole_true), 3).tolist(), tilt_deg=round(float(np.degrees(np.arccos(min(1.0, ax_[2])))), 3), depth_mm=round(1000*(z_top - tp_[2]), 2))
                        fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); Fc = c.frame.reshape(3, 3).T @ fv[:3]
                        fb += Fc if c.geom2 == og else -Fc        # force on the peg
            fz_prev = fz; st["upright_min"] = min(st["upright_min"], float(d.xmat[tb][8]))
            if t >= t_lift_end and peg_tbl: st["peg_table_after_lift"] = True
            if abs(t - t_lift) < 2.5*dt:
                st["contacts_close"] = sorted(hl); Rh = d.xmat[hb].reshape(3, 3); cw = d.xpos[hb] + Rh @ c_h
                st["c_err_mm"] = np.round(1000*(cw - np.array([d.xpos[ob][0], d.xpos[ob][1], TOP + plan["h_c"]])), 1).tolist()
            if mode == "insert":
                ins["F_true_max"] = max(ins["F_true_max"], float(fb[2])); ins["F_lat_true_max"] = max(ins["F_lat_true_max"], float(np.linalg.norm(fb[:2]))); ins["F_true_mean"].append(float(fb[2]))
            if DBG and any(abs(t - td) < 2.5*dt for td in DBG):
                Rh = d.xmat[hb].reshape(3, 3); cw = d.xpos[hb] + Rh @ c_h
                print(f"t {t:.2f} mode {mode} c {np.round(cw, 4)} p_c {np.round(p_c, 4)} peg {np.round(d.xpos[ob], 4)} tip/axis {np.round(peg_pose()[0], 4)} {np.round(peg_pose()[1], 3)} hand-peg {sorted(hl)} fq {np.round(d.qpos[fq], 2)}", flush=True)
                if mode == "insert": print("    v", np.round(1000*v, 2), "w", np.round(wv, 3), "wr-w0", np.round(wr - w0, 3), "depth", round(1000*(z_top - peg_pose()[0][2]), 2), flush=True)
                if q_cmd is not None and False: print("    qcmd-lo", np.round(q_cmd - lo, 3), "hi-qcmd", np.round(hi - q_cmd, 3), "q-qcmd", np.round(d.qpos[arm_q] - q_cmd, 3), flush=True)
                for ci, c in enumerate(d.contact[:d.ncon]):
                    if og in (c.geom1, c.geom2) and (c.geom2 if c.geom1 == og else c.geom1) in blk:
                        fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); print("    BLOCK", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2 if c.geom1 == og else c.geom1), "pos-tip mm", np.round(1000*(c.pos - peg_pose()[0]), 1), "fn", round(fv[0], 2), "dist mm", round(1000*c.dist, 2), flush=True)
                    if og in (c.geom1, c.geom2) and int(m.geom_bodyid[c.geom2 if c.geom1 == og else c.geom1]) in hand_bodies:
                        fv = np.zeros(6); mujoco.mj_contactForce(m, d, list(d.contact).index(c) if False else 0, fv) if False else None
                        nrm = c.frame[:3]*(1 if c.geom1 == og else -1)     # normal pointing from the peg to the hand
                        print("   ", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2 if c.geom1 == og else c.geom1])), "pos-peg mm", np.round(1000*(c.pos - d.xpos[ob]), 1), "n", np.round(nrm, 3), "u_w", np.round(d.xmat[hb].reshape(3, 3) @ u_h, 3), flush=True)
            if record and s % PP.REC_EVERY == 0: trace.append(d.qpos.copy())
    tip, a = peg_pose(); depth_end = float(z_top - tip[2]); off_end = float(np.linalg.norm(tip[:2] - hole_true)); tilt_end = float(np.degrees(np.arccos(min(1.0, a[2]))))
    balanced = (not st["nonfoot"]) and st["upright_min"] > 0.85; picked = lift >= LIFT - 0.02
    in_hole = depth_end >= DEPTH_OK and off_end < Rh_
    hand_touch = any(int(m.geom_bodyid[c.geom1 if c.geom2 == og else c.geom2]) in hand_bodies for c in d.contact[:d.ncon] if og in (c.geom1, c.geom2))
    held = bool(ins.get("held_at_release")) and ins.get("depth_at_release", 0.0) >= DEPTH_GOAL
    ok = bool(picked and in_hole and held and balanced and not st["peg_table_after_lift"] and t_rel is not None)
    reasons = [r for r, bad in (("not_picked", not picked), ("not_inserted", not in_hole), ("not_held_to_depth", not held), ("balance", not balanced), ("peg_on_table_after_lift", st["peg_table_after_lift"]), ("no_release", t_rel is None)) if bad]
    cost = (0 if picked else 3.0) + max(0.0, DEPTH_GOAL - depth_end)*30 + (0 if balanced else 2.0) + (1.0 if st["peg_table_after_lift"] else 0)
    Fm = ins.pop("F_true_mean")
    res = dict(ok=ok, reasons=reasons, cost=round(float(cost), 4), clr=clr, dt=dt, lift=round(lift, 4), depth_end_mm=round(1000*depth_end, 2), depth_max_mm=round(1000*ins["depth_max"], 2),
               off_end_mm=round(1000*off_end, 3), tilt_end_deg=round(tilt_end, 2), servo_err=dict(lat_mm=srv_err[0] if srv_err else None, tilt_deg=srv_err[1] if srv_err else None),
               t_insert_s=ins["t_ins"], F_ins_true_max_N=round(ins["F_true_max"], 3), F_ins_true_mean_N=round(float(np.mean(Fm)), 3) if Fm else None, F_lat_true_max_N=round(ins["F_lat_true_max"], 3),
               F_ins_est_max_N=round(ins["F_est_max"], 3), held_at_release=ins.get("held_at_release"), depth_at_release_mm=round(1000*ins.get("depth_at_release", 0.0), 2), first_block=st.get("first_block"), yaw_sel=st.get("yaw_sel"), yaw_try=st.get("yaw_try"), self_contact=st.get("self"), robot_block=st.get("robot_block"), robot_table=st.get("robot_table"), slip_in_hand_ins_mm=round(1000*ins["slip_ins"], 2), hand_touch_end=bool(hand_touch), balanced=balanced, upright_min=round(st["upright_min"], 3),
               contacts_close=st.get("contacts_close"), pcorr_err_mm=PC["err"], pre_clear=pre_clear, h_c_mm=round(1000*plan["h_c"], 1), c_err_mm=st.get("c_err_mm"), ik_err_mm=[round(1000*e[0], 1) for e in ik_e], grip_frac=round(frac, 3), reach=reach)
    res["reflex"] = RX.summary()
    if record: res["trace"] = np.array(trace)
    if record: res["reflex_trace"] = RX.trace
    if verbose: print({k: v for k, v in res.items() if k != "trace"}, flush=True)
    return res


# perturbations (declared in PREDICTION.md before any run): peg pose (perceived), block pose (perceived), hole-perception
# bias (b, NOT perceived: the vision target is off by b), peg mass and friction scale
PERTS = {
    "P1": dict(dx=0.006, dy=-0.005, yaw=0.20, hx=0.005, hy=-0.004, bx=0.0, by=0.0, mass=1.15, mu=0.9),
    "P2": dict(dx=-0.005, dy=0.006, yaw=-0.25, hx=-0.004, hy=0.005, bx=0.0003, by=-0.0002, mass=0.85, mu=0.85),
    "P3": dict(dx=0.004, dy=0.007, yaw=0.10, hx=0.003, hy=-0.005, bx=-0.00025, by=0.0003, mass=1.25, mu=0.8),
    "P4": dict(dx=-0.007, dy=-0.004, yaw=-0.12, hx=-0.005, hy=-0.003, bx=0.0, by=0.0004, mass=1.1, mu=0.9),
}
# compliance stress tests (declared in RESULTS.md before they ran; not part of the robustness count): hole-perception bias
# 0.8 mm (inside the 1.0 mm clearance, beyond the 0.5 mm one) and a 2 deg axis-perception bias (the servo then tilts the peg 2 deg)
STRESS = {"S1_bias0.8": dict(bx=0.0008), "S2_tilt2deg": dict(tb=np.radians(2.0))}


def run_one(clr, z, dt, pert=None, seed=None, record=False):
    pert = pert or {}; S = plant(clr, dt, {k: pert[k] for k in ("dx", "dy", "yaw", "hx", "hy") if k in pert}, seed=seed); m = S["m"]
    og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    m.body_mass[ob] = PEG["mass"]*pert.get("mass", 1.0); m.body_inertia[ob] = m.body_inertia[ob]*pert.get("mass", 1.0)
    m.geom_friction[og][0] = PP.CONTACT["friction"][0]*pert.get("mu", 1.0)
    return rollout(S, clr, z, load_plan(), pert=pert, record=record)


def _eval(args):
    clr, z, dt, pert, seed = args
    try: return run_one(clr, z, dt, pert, seed)
    except Exception as ex:
        import traceback; return dict(ok=False, reasons=[f"error {ex!r} {traceback.format_exc()[-400:]}"], cost=10.0)


def validate(clr, z, seeds=(None,), workers=6, tag=""):
    from multiprocessing import Pool
    keys = ["nominal"] + list(PERTS); jobs = [(clr, z, dt, None if k == "nominal" else PERTS[k], sd) for sd in seeds for dt in (0.001, 0.0005) for k in keys]
    with Pool(workers, maxtasksperchild=1) as pool: R = pool.map(_eval, jobs, chunksize=1)
    rows = {f"{k}@{j[2]*1000:g}ms@s{j[4]}": r for j, k, r in zip(jobs, [k for sd in seeds for dt in (0.001, 0.0005) for k in keys], R)}
    summ = {}
    for sd in seeds:
        nom = rows[f"nominal@1ms@s{sd}"]["ok"] and rows[f"nominal@0.5ms@s{sd}"]["ok"]
        rob = sum(rows[f"{k}@1ms@s{sd}"]["ok"] and rows[f"{k}@0.5ms@s{sd}"]["ok"] for k in PERTS)
        summ[f"s{sd}"] = dict(valid_both_dt=bool(nom), robust_pass=int(rob), robust=bool(nom and rob >= 3))
    out = dict(clr=clr, z=list(map(float, z)), summary=summ, rows=rows); os.makedirs(f"{OUT}/{clr}", exist_ok=True)
    json.dump(out, open(f"{OUT}/{clr}/validation{tag}.json", "w"), indent=1, default=float); return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predict"
    zarg = lambda s: np.zeros(NZ) if s == "zero" else np.asarray(json.load(open(s))["z"], float)
    if cmd == "predict": print(json.dumps(predict(), indent=1, default=float))
    elif cmd == "smoke":
        clr = sys.argv[2]; dt = float(sys.argv[3]) if len(sys.argv) > 3 else 0.001; pk = sys.argv[4] if len(sys.argv) > 4 else None; t = time.time()
        S = plant(clr, dt, None if pk is None else {k: PERTS[pk][k] for k in ("dx", "dy", "yaw", "hx", "hy")}, seed=0)
        rr = PP.ratings_report(S); print("ratings runtime==declared:", all(abs(v["runtime"] - v["declared"]) < 1e-9 for v in rr.values()), {k.replace("right_", ""): v["declared"] for k, v in rr.items()}, flush=True)
        rollout(S, clr, np.zeros(NZ), load_plan(), pert=None if pk is None else PERTS[pk], verbose=True); print(f"{time.time() - t:.0f} s")
    elif cmd == "summary":       # summary <validation json>...: pass counts per perturbation (both dt) and the insertion numbers
        for f in sys.argv[2:]:
            v = json.load(open(f)); R = v["rows"]; seeds = sorted({k.split("@")[2] for k in R}); keys = list(dict.fromkeys(k.split("@")[0] for k in R))
            print(f, v["summary"])
            for k in keys:
                both = [R[f"{k}@1ms@{sd}"]["ok"] and R[f"{k}@0.5ms@{sd}"]["ok"] for sd in seeds]
                rows = [R[f"{k}@{dt}@{sd}"] for sd in seeds for dt in ("1ms", "0.5ms")]
                okr = [r for r in rows if r["ok"]]
                fmt = lambda key: (round(min(r[key] for r in okr), 2), round(max(r[key] for r in okr), 2)) if okr else None
                print(f"  {k:8s} both-dt {sum(both)}/{len(both)}  runs ok {len(okr)}/{len(rows)}  fails {[r['reasons'] for r in rows if not r['ok']]}  F_ins_max {fmt('F_ins_true_max_N')}  F_lat_max {fmt('F_lat_true_max_N')}  slip {fmt('slip_in_hand_ins_mm')}  t_ins {fmt('t_insert_s')}  servo_lat {[r['servo_err']['lat_mm'] for r in okr][:2]}")
    elif cmd in ("validate", "rep"):
        clr = sys.argv[2]; z = zarg(sys.argv[3]); seeds = tuple(int(x) for x in sys.argv[4].split(",")) if cmd == "rep" else (0,)
        if os.environ.get("H3_STRESS") == "1": PERTS.clear(); PERTS.update(STRESS)
        v = validate(clr, z, seeds, workers=int(os.environ.get("H3_WORKERS", "6")), tag=os.environ.get("H3_TAG", ""))
        print(json.dumps(v["summary"]), {k: (r["ok"], r["reasons"], r.get("depth_end_mm"), r.get("F_ins_true_max_N")) for k, r in v["rows"].items()})
