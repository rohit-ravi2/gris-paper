"""H5b SECOND HAND, H3 protocol: peg-in-hole (1.0 mm clearance) with the FROZEN H3 construction on the registered hand.

Imported unchanged from peg_in_hole (never re-typed): the peg, the hole block (24-gon staves, no chamfer), clearances,
depth goal/gate, the admittance law and every gain (F_DES, A_Z, V0, A_F, K_V, K_T, A_R, W_MAX, V_LAT_MAX, T_INS_MAX),
the H3 plan rules in force for the H3 result (HC_RULE 'mid', DOWN_RULE 'skew', PAD_RULE 'first'), PCORR 3 proprioceptive
corrections, the pre-shape clearance certificate, the contact-wrench source, the transport / servo / insert / release
schedule, the gates, P1-P4 (+ seeds 0-2), z = 0 (no search, as H3).
ADAPTED (on top of second_hand A1-A8):
  P1a the skew-aligned approach is defined only when the pinch normals are not antipodal (|nF + nT| > 1e-3); for an
      antipodal pinch the H2 top-down approach is kept (the rule's own premise: 'cannot be made antipodal').
  P2a the body-clearance yaw scan has no body to clear (no torso/legs): it takes the first yaw the base reaches (< 1 mm).
  P3a the 'balanced' gate is replaced by A1's: no non-pad hand link on the table or block.
usage: second_hand_peg.py predict <hand> | smoke <hand> [clr] [dt] | validate <hand> <clr> [seeds]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import precision_pinch as PP, peg_in_hole as PH, second_hand as SH

OUT = SH.OUT; TOP = PH.TOP; PEG = PH.PEG; LIFT = PH.LIFT
H_RULES = dict(HC=PH.HC_RULE, DOWN=PH.DOWN_RULE, PAD=PH.PAD_RULE, PCORR=PH.PCORR, WRENCH=PH.WRENCH)
assert H_RULES == dict(HC="mid", DOWN="skew", PAD="first", PCORR=3, WRENCH="contact"), H_RULES


def block_extra(clr, pert):
    c = PH.CLEARANCE[clr]; R = PEG["size"][0] + c; hx, hy = pert.get("hx", 0.0), pert.get("hy", 0.0)
    def build(spec):
        bk = spec.worldbody.add_body(name="block", pos=[PH.HOLE_XY[0] + hx, PH.HOLE_XY[1] + hy, TOP])
        zc = PH.BLOCK_H - PH.HOLE_DEPTH/2; ht = R*np.tan(np.pi/PH.NSTAVE) + 1e-4
        for k in range(PH.NSTAVE):
            a = 2*np.pi*k/PH.NSTAVE; q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, [0, 0, 1], a)
            g = bk.add_geom(name=f"stave{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[PH.WALL/2, ht + PH.WALL*np.tan(np.pi/PH.NSTAVE), PH.HOLE_DEPTH/2],
                            pos=[(R + PH.WALL/2)*np.cos(a), (R + PH.WALL/2)*np.sin(a), zc], quat=q.tolist(), mass=0.0, rgba=[0.35, 0.4, 0.5, 1])
            g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
        fh = (PH.BLOCK_H - PH.HOLE_DEPTH)/2
        g = bk.add_geom(name="block_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[R + PH.WALL, R + PH.WALL, fh], pos=[0, 0, fh], mass=0.5, rgba=[0.35, 0.4, 0.5, 1])
        g.solref = list(PP.TABLE_CONTACT["solref"]); g.solimp = list(PP.TABLE_CONTACT["solimp"])
    return dict(desc=["block", clr, hx, hy, PH.NSTAVE, PH.WALL, PH.BLOCK_H, PH.HOLE_DEPTH, list(PH.HOLE_XY)], build=build)


def peg_plan(hand, verbose=False):
    """PH.peg_plan on the registered hand (mid contact height, skew-aligned approach, first feasible pad depth)."""
    H = PEG["h"]; w = PEG["width"]; span = SH.finger_span(hand); gt = SH.grasp_type("peg", span); cands = []
    for e in (0.0015, 0.003, 0.005, 0.008):
        h_c = H - 0.004; q, fr = SH.synth(hand, gt, w, e, h_c, H, phi=0.0)
        h_c = 0.5*((PH.DEPTH_GOAL + fr["tip_below_c"] + 0.003) + (H - 0.004)); q, fr = SH.synth(hand, gt, w, e, h_c, H, phi=0.0)
        sk = fr["nF"] + fr["nT"]; sk = sk - (sk @ fr["u"])*fr["u"]
        if np.linalg.norm(sk) > 1e-3:          # P1a
            sk /= np.linalg.norm(sk); V = hand.verts_hand(); best_ = None
            for sg in (1.0, -1.0):
                dn = sg*sk; ext = max(float((V[k] @ dn).max()) for k in V) - float(fr["c"] @ dn)
                if best_ is None or ext < best_[0]: best_ = (ext, dn)
            fr = dict(fr, down_clear=fr["down"], down=best_[1], tip_below_c=best_[0], skew_deg=float(np.degrees(np.arccos(min(1.0, fr["nF"] @ fr["u"])))))
            h_c = 0.5*((PH.DEPTH_GOAL + best_[0] + 0.003) + (H - 0.004))
            fr["clear_score"] = 0.0 if h_c - best_[0] >= 0.003 else -1.0
        else: fr = dict(fr, skew_deg=0.0, skew_rule="inactive (antipodal)")
        ins = h_c - PH.DEPTH_GOAL - fr["tip_below_c"]
        feas = fr["cost"] < 1e-3 and fr["clear_score"] > -1e-4 and ins >= 0.003
        cands.append((feas, fr["clear_score"], dict(gtype=gt, e=e, h_c=float(h_c), H=H, w=w, phi=0.0, q=q, frame=fr, insert_clear=float(ins))))
        if verbose: print("e", e, "h_c", round(1000*h_c, 1), "cost", round(fr["cost"], 6), "tip_below", round(1000*fr["tip_below_c"], 1), "ins_clear", round(1000*ins, 1), "skew", round(fr["skew_deg"], 1), feas, flush=True)
        if feas: break
    best = max(cands, key=lambda c: (c[0], c[1])); P = best[2]; P["feasible"] = bool(best[0]); P["name"] = "peg"; return P


def predict(hand):
    m = SH.hand_model(hand); reg = SH.Reg(m, hand); H = SH.Hand(m, reg); P = peg_plan(H, verbose=True)
    SH.save_plans(hand, {"peg": P}, reg)
    mu = PP.CONTACT["friction"][0]; H.set(P["q"]); u = P["frame"]["u"]
    out = dict(gtype=P["gtype"], feasible=P["feasible"], e_mm=1000*P["e"], h_c_mm=round(1000*P["h_c"], 1), insert_clear_mm=round(1000*P["insert_clear"], 1),
               skew_deg=round(P["frame"].get("skew_deg", 0.0), 1), skew_rule=P["frame"].get("skew_rule", "active"),
               slide_through_N_at_servo=None)
    json.dump(out, open(f"{OUT}/{hand}/prediction_peg{'_j2min' if SH.COUPLE == 'j2min' else ''}.json", "w"), indent=1, default=float); print(out); return out


def plant(hand, clr, dt, pert=None, seed=None):
    if seed is not None: os.environ["H2_SEED"] = str(seed)
    pert = pert or {}
    return SH.plant(hand, "peg", dt, {k: pert[k] for k in ("dx", "dy", "yaw") if k in pert}, extra=block_extra(clr, pert))


def rollout(S, clr, z, plan, pert=None, record=False):
    pert = pert or {}; m = S["m"]; reg = S["reg"]; d = mujoco.MjData(m); dt = m.opt.timestep
    z = np.asarray(z, float); off = np.array(z[0:3])*0.01; margin = 0.010 + 0.01*z[3]; frac = PP.grip_frac(z[4]); yaw = 0.3*z[5]; tilt = 0.3*z[6]
    SV = SH.servos(S, frac); hb = reg.palm; d.qpos[:] = S["q0"]; mujoco.mj_forward(m, d)
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    arm_a = SV["arm_a"]; arm_q = [int(m.jnt_qposadr[j]) for j in SV["base_j"]]; arm_d = [int(m.jnt_dofadr[j]) for j in SV["base_j"]]
    hand = SH.Hand(m, reg); hand.d.qpos[:] = d.qpos; fa = reg.finger_acts
    fr = plan["frame"]; u_h = np.asarray(fr["u"]); c_h = np.asarray(fr["c"]); q_g = SH.qids(m, plan["q"])
    q_open, _ = SH.synth(hand, plan["gtype"], plan["w"] + 2*margin, plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=0.0)
    q_close, _ = SH.synth(hand, plan["gtype"], max(plan["w"] - 0.03, 0.002), plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=0.0)
    rot = SH.rot; down_h = rot(u_h, tilt) @ np.asarray(fr["down"], float); third_h = np.cross(down_h, u_h)
    tg = np.zeros(m.nu); qall = {j: d.qpos[m.jnt_qposadr[j]] for j in range(m.njnt) if m.jnt_type[j] in (2, 3)}
    for a in range(m.nu): tg[a] = SH.act_target(m, reg, a, qall)
    d.ctrl[:] = tg
    for _ in range(int(0.3/dt)): mujoco.mj_step(m, d)
    def R_of(ux):
        ux = np.array(ux, float); ux[2] = 0; ux /= np.linalg.norm(ux); uw = rot([0, 0, 1], yaw) @ ux; third_w = np.cross([0, 0, -1.0], uw)
        return np.stack([uw, [0, 0, -1.0], third_w], 1) @ np.stack([u_h, down_h, third_h], 1).T
    base = [np.array([np.cos(a_), np.sin(a_), 0.0]) for a_ in np.arange(8)*np.pi/4]
    p_obj = d.xpos[ob].copy(); p_c = np.array([p_obj[0], p_obj[1], TOP + plan["h_c"]]) + off
    lo = np.array([m.jnt_range[j][0] + 0.01 for j in SV["base_j"]]); hi = np.array([m.jnt_range[j][1] - 0.01 for j in SV["base_j"]])
    def dk_new(fingers=q_open):
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        for j, v in fingers.items(): dk.qpos[m.jnt_qposadr[j]] = v
        return dk
    def score(dn_h):
        nonlocal down_h, third_h
        down_h = dn_h; third_h = np.cross(down_h, u_h); sc = []
        for ux in base:
            dk = dk_new(); e1 = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0, 0, 0.12]), R_of(ux)); e2 = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c, R_of(ux))
            sc.append((e1[0] + e2[0] + 0.05*(e1[1] + e2[1]), max(e1[0], e2[0]), ux))
        return min(sc, key=lambda c: c[0])
    reach = None
    if "down_clear" in fr:      # H3 reach scan about u (skew -> top-down)
        d0 = down_h.copy(); dc = np.asarray(fr["down_clear"], float); th = float(np.arctan2(np.cross(d0, dc) @ u_h, d0 @ dc)); tried = []; hand.set(q_g)
        for k in range(11):
            dn = rot(u_h, k/10*th) @ d0; Vh = hand.verts_hand(); ext = max(float((Vh[b_] @ dn).max()) for b_ in Vh) - float(c_h @ dn)
            if ext > plan["h_c"] - PH.DEPTH_GOAL - 0.003: tried.append((k, round(1000*ext, 1), None)); continue
            b_ = score(dn); tried.append((k, round(1000*ext, 1), round(1000*b_[1], 1)))
            if b_[1] < 0.001: break
        ok_ = [t_ for t_ in tried if t_[2] is not None]; kk = min(ok_, key=lambda t_: (t_[2] >= 1.0, t_[0] if t_[2] < 1.0 else t_[2]))[0] if ok_ else 10
        down_h = rot(u_h, kk/10*th) @ d0; third_h = np.cross(down_h, u_h); reach = dict(rot_deg=round(float(np.degrees(kk/10*th)), 1), tried=tried)
    best = score(down_h); R_star = R_of(best[2]); dk = dk_new(); ik_e = []
    for dz in (0.12, 0.0, LIFT):
        ik_e.append(PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_c + np.array([0, 0, dz]), R_star))
        if dz == 0.12: q_pre = dk.qpos[arm_q].copy()
        elif dz == 0.0: q_grasp = dk.qpos[arm_q].copy()
        else: q_lift = dk.qpos[arm_q].copy()
    dk.qpos[arm_q] = q_pre; PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, np.array([p_c[0], p_c[1], TOP + 0.22]), R_star); q_via = dk.qpos[arm_q].copy()
    hg = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in reg.hand_bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]
    og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); ft = np.zeros(6); pre_clear = []
    for k_ in range(6):      # pre-shape clearance certificate
        dc_ = mujoco.MjData(m); dc_.qpos[:] = d.qpos; dc_.qpos[arm_q] = q_grasp
        for j, v in q_open.items(): dc_.qpos[m.jnt_qposadr[j]] = v
        mujoco.mj_forward(m, dc_); cl = {g: float(mujoco.mj_geomDistance(m, dc_, g, og, 0.05, ft)) for g in hg}
        worst = min(cl, key=cl.get); pre_clear.append((round(1000*margin, 1), mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[worst])), round(1000*cl[worst], 1)))
        if cl[worst] >= 0.003 or k_ == 5: break
        margin += 0.003; q_open, _ = SH.synth(hand, plan["gtype"], plan["w"] + 2*margin, plan["e"], plan["h_c"], plan["H"], x0=fr["x"], phi=0.0)
    q_arm0 = d.qpos[arm_q].copy(); fq_now = {j: d.qpos[m.jnt_qposadr[j]] for j in reg.finger_joints}
    qf0 = np.array([SH.act_target(m, reg, a, fq_now) for a in fa]); qo = np.array([SH.act_target(m, reg, a, q_open) for a in fa]); vc = SH.close_targets(m, reg, fa, q_g, np.array([SH.act_target(m, reg, a, q_close) for a in fa]), plan, hand)
    wq = {a: float(d.qpos[m.jnt_qposadr[int(m.actuator_trnid[a][0])]]) for a in SV["wrist_a"]}
    hole = np.array([PH.HOLE_XY[0] + pert.get("hx", 0.0) + pert.get("bx", 0.0), PH.HOLE_XY[1] + pert.get("hy", 0.0) + pert.get("by", 0.0)])
    hole_true = np.array([PH.HOLE_XY[0] + pert.get("hx", 0.0), PH.HOLE_XY[1] + pert.get("hy", 0.0)]); z_top = TOP + PH.BLOCK_H; Rh_ = PH.CLEARANCE[clr] + PEG["size"][0]
    def peg_pose():
        Rp = d.xmat[ob].reshape(3, 3); a = Rp[:, 2].copy()
        if a[2] < 0: a = -a
        return d.xpos[ob] - 0.5*PEG["h"]*a, a
    Rtb = rot([1.0, 0, 0], pert.get("tb", 0.0))
    def peg_seen(): tp_, a_ = peg_pose(); return tp_, Rtb @ a_
    t_pre, t_desc = 2.0, 3.2; t_cs = t_desc + 0.3 + 0.25*PH.PCORR; t_close = t_cs + 0.6; t_lift = t_close + 0.4; PC = dict(q=q_grasp, k=-1, err=[])
    t_lift_end = t_lift + 1.5; t_tr = t_lift_end + 0.5; t_srv = t_tr + 1.5; t_srv_end = t_srv + 1.5
    def smooth(x): x = float(np.clip(x, 0, 1)); return x*x*(3 - 2*x)
    st = dict(peg_table_after_lift=False, nonpad_env=False); tbl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    blk = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "block")}; pads = set(reg.distal.values())
    alpha = dt/(PP.LAG + dt); a_tau = 0.002/(0.010 + 0.002); tgt_f = None
    mode = "pick"; q_cmd = None; wr_f = np.zeros(6); w0 = None; w_acc = []; t_ins0 = None; t_rel = None; q_rel = None
    z_peg0 = float(d.xpos[ob][2]); lift = 0.0; trace = []; ins = dict(F_true_max=0.0, F_lat_true_max=0.0, t_ins=None, depth_max=0.0, slip_ins=0.0)
    rel_ins0 = None; srv_err = []; t_end = t_srv_end + PH.T_INS_MAX + 3.0; nsteps = int(t_end/dt); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); kc_last = -1
    def jac_tip(p): mujoco.mj_jac(m, d, jp, jr, p, hb); return np.vstack([jp[:, arm_d], jr[:, arm_d]])
    def dik(Jt, v6, w_rot=0.3):
        Wm = np.diag([1, 1, 1, w_rot, w_rot, w_rot]); Jw = Wm @ Jt; return Jw.T @ np.linalg.solve(Jw @ Jw.T + 1e-6*np.eye(6), Wm @ v6)
    s_end = nsteps; tg = d.ctrl.copy(); v = np.zeros(3); wv = np.zeros(3)
    for s in range(nsteps):
        t = s*dt; k_c = int(round(t/0.002, 6))
        if k_c != kc_last:
            kc_last = k_c; tip_, _ = peg_pose(); wr_ = np.zeros(6)
            for ci in range(d.ncon):
                c = d.contact[ci]
                if og not in (c.geom1, c.geom2): continue
                oth = c.geom2 if c.geom1 == og else c.geom1
                if int(m.geom_bodyid[oth]) not in reg.hand_bodies: continue
                fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); Fc = c.frame.reshape(3, 3).T @ fv[:3]; Fh = Fc if c.geom2 == oth else -Fc
                wr_[:3] += Fh; wr_[3:] += np.cross(c.pos - tip_, Fh)
            wr_f += a_tau*(wr_ - wr_f)
            if t < 1.2: qa_t = q_arm0 + smooth((t - 0.3)/0.9)*(q_via - q_arm0); qf_t = qf0 + smooth((t - 0.3)/1.0)*(qo - qf0)
            elif t < t_pre: qa_t = q_via + smooth((t - 1.2)/(t_pre - 1.2))*(q_pre - q_via); qf_t = qo
            elif t < t_desc: qa_t = q_pre + smooth((t - t_pre)/(t_desc - t_pre))*(q_grasp - q_pre); qf_t = qo
            elif t < t_desc + 0.3: qa_t = q_grasp; qf_t = qo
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
            elif mode == "pick":
                lift = float(d.xpos[ob][2]) - z_peg0; tip, a = peg_seen(); Rh = d.xmat[hb].reshape(3, 3); tip_l = Rh.T @ (tip - d.xpos[hb])
                ax = np.cross(a, [0, 0, 1.0]); sa = np.linalg.norm(ax); Rc = rot(ax/sa, float(np.arcsin(min(sa, 1.0)))) if sa > 1e-6 else np.eye(3)
                yaw_try = []
                for psi in (0.0, 0.26, -0.26, 0.52, -0.52, 0.79, -0.79):     # P2a: no body; first reachable yaw
                    Rt = rot([0, 0, 1.0], psi) @ Rc @ Rh; dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = q_lift
                    e_tr = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, tip_l, np.array([hole[0], hole[1], z_top + 0.03]), Rt); q_try = dk.qpos[arm_q].copy()
                    e_en = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, tip_l, np.array([hole[0], hole[1], z_top - PH.DEPTH_GOAL - 0.001]), Rt)
                    yaw_try.append((round(float(np.degrees(psi))), round(1000*max(e_tr[0], e_en[0]), 2), q_try, e_tr))
                    if max(e_tr[0], e_en[0]) < 0.001: break
                ysel = min(yaw_try, key=lambda y: (y[1] >= 1.0, abs(y[0]) if y[1] < 1.0 else y[1])); q_tr = ysel[2]; ik_e.append(ysel[3]); st["yaw_sel"] = ysel[:2]
                mode = "transport"; qa_t = q_lift; qf_t = vc
            elif mode == "transport":
                qa_t = q_lift + smooth((t - t_tr)/(t_srv - t_tr))*(q_tr - q_lift); qf_t = vc
                if t >= t_srv: mode = "servo"; q_cmd = q_tr.copy()
            elif mode in ("servo", "insert"):
                tip, a = peg_seen(); Jt = jac_tip(tip); wr = wr_f.copy()
                e_xy = hole - tip[:2]; w_t = PH.K_T*np.cross(a, [0, 0, 1.0]); w_t[2] = 0.0
                if mode == "servo":
                    z_t = z_top + 0.004; v = np.array([PH.K_V*e_xy[0], PH.K_V*e_xy[1], PH.K_V*(z_t - tip[2])]); w_acc.append(wr)
                    if len(w_acc) > 100: w_acc.pop(0)
                    if t >= t_srv_end or (t >= t_srv + 0.8 and np.linalg.norm(e_xy) < 2e-4 and abs(z_t - tip[2]) < 5e-4 and np.linalg.norm(w_t) < PH.K_T*0.01):
                        mode = "insert"; t_ins0 = t; w0 = np.mean(w_acc, 0); srv_err = [round(1000*float(np.linalg.norm(hole_true - tip[:2])), 3), round(float(np.degrees(np.arccos(min(1.0, a[2])))), 3)]
                        Rh = d.xmat[hb].reshape(3, 3); rel_ins0 = Rh.T @ (d.xpos[ob] - d.xpos[hb])
                    wv = w_t
                else:
                    wd = wr - w0; F, M = wd[:3], wd[3:]
                    vxy = np.clip(PH.K_V*e_xy + PH.A_F*F[:2], -PH.V_LAT_MAX, PH.V_LAT_MAX); vz = float(np.clip(PH.A_Z*(F[2] - PH.F_DES), -PH.V0, PH.V0))
                    depth = z_top - tip[2]
                    if depth >= PH.DEPTH_GOAL + 0.001: vz = 0.0
                    v = np.array([vxy[0], vxy[1], vz]); wv = np.clip(w_t + PH.A_R*np.array([M[0], M[1], 0.0]), -PH.W_MAX, PH.W_MAX)
                    ins["depth_max"] = max(ins["depth_max"], float(depth)); Rh = d.xmat[hb].reshape(3, 3)
                    ins["slip_ins"] = max(ins["slip_ins"], float(np.linalg.norm(Rh.T @ (d.xpos[ob] - d.xpos[hb]) - rel_ins0)))
                    if depth >= PH.DEPTH_GOAL + 0.0005 or t - t_ins0 > PH.T_INS_MAX:
                        mode = "release"; t_rel = t; ins["t_ins"] = round(t - t_ins0, 3); q_rel = q_cmd.copy()
                        ins["held_at_release"] = any(int(m.geom_bodyid[c.geom2 if c.geom1 == og else c.geom1]) in reg.hand_bodies for c in d.contact[:d.ncon] if og in (c.geom1, c.geom2))
                        ins["depth_at_release"] = float(depth)
                if mode in ("servo", "insert"): q_cmd = np.clip(q_cmd + dik(Jt, np.concatenate([v, wv]))*0.002, lo, hi)
                qa_t = q_cmd; qf_t = vc
            if mode == "release":
                qf_t = vc + smooth((t - t_rel)/0.5)*(qo - vc)
                if t - t_rel > 0.6:
                    if q_cmd is q_rel:
                        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = q_rel; mujoco.mj_kinematics(m, dk); Rh = dk.xmat[hb].reshape(3, 3)
                        PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, np.zeros(3), dk.xpos[hb] + np.array([0, 0, 0.06]), Rh.copy()); q_cmd = dk.qpos[arm_q].copy()
                    qa_t = q_rel + smooth((t - t_rel - 0.6)/1.0)*(q_cmd - q_rel)
                else: qa_t = q_rel
                if t - t_rel > 2.6: s_end = s
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for a_, v_ in wq.items(): tg[a_] = v_
            tgt_f = tg.copy() if tgt_f is None else tgt_f
        if s >= s_end: break
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f; mujoco.mj_step(m, d)
        if s % 5 == 0:
            fb = np.zeros(3); peg_tbl = False; hl = set()
            for ci in range(d.ncon):
                c = d.contact[ci]; b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
                if og in (c.geom1, c.geom2):
                    oth = c.geom2 if c.geom1 == og else c.geom1
                    if oth == tbl: peg_tbl = True
                    if int(m.geom_bodyid[oth]) in reg.hand_bodies: hl.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])))
                    if oth in blk:
                        fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); Fc = c.frame.reshape(3, 3).T @ fv[:3]; fb += Fc if c.geom2 == og else -Fc
                        if "first_block" not in st: tp_, _ = peg_pose(); st["first_block"] = dict(t=round(t, 3), mode=mode, depth_mm=round(1000*(z_top - tp_[2]), 2))
                elif (c.geom1 in blk or c.geom2 in blk or tbl in (c.geom1, c.geom2)) and (b1 in reg.hand_bodies or b2 in reg.hand_bodies):
                    hbod = b1 if b1 in reg.hand_bodies else b2
                    if hbod not in pads and not st["nonpad_env"]: st["nonpad_env"] = (round(t, 3), mode, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, hbod))
            if t >= t_lift_end and peg_tbl: st["peg_table_after_lift"] = True
            if abs(t - t_lift) < 2.5*dt: st["contacts_close"] = sorted(hl)
            if mode == "insert": ins["F_true_max"] = max(ins["F_true_max"], float(fb[2])); ins["F_lat_true_max"] = max(ins["F_lat_true_max"], float(np.linalg.norm(fb[:2])))
            if record and s % SH.REC_EVERY == 0: trace.append(d.qpos.copy())
    tip, a = peg_pose(); depth_end = float(z_top - tip[2]); off_end = float(np.linalg.norm(tip[:2] - hole_true))
    picked = lift >= LIFT - 0.02; in_hole = depth_end >= PH.DEPTH_OK and off_end < Rh_
    held = bool(ins.get("held_at_release")) and ins.get("depth_at_release", 0.0) >= PH.DEPTH_GOAL; clean = not st["nonpad_env"]
    ok = bool(picked and in_hole and held and clean and not st["peg_table_after_lift"] and t_rel is not None)
    reasons = [r for r, bad in (("not_picked", not picked), ("not_inserted", not in_hole), ("not_held_to_depth", not held), ("hand_link_env", not clean), ("peg_on_table_after_lift", st["peg_table_after_lift"]), ("no_release", t_rel is None)) if bad]
    res = dict(ok=ok, reasons=reasons, clr=clr, dt=dt, seed=S["seed"], lift=round(lift, 4), depth_end_mm=round(1000*depth_end, 2), depth_max_mm=round(1000*ins["depth_max"], 2), off_end_mm=round(1000*off_end, 3),
               servo_err=srv_err, t_insert_s=ins["t_ins"], F_ins_true_max_N=round(ins["F_true_max"], 3), F_lat_true_max_N=round(ins["F_lat_true_max"], 3), held_at_release=ins.get("held_at_release"),
               depth_at_release_mm=round(1000*ins.get("depth_at_release", 0.0), 2), slip_in_hand_ins_mm=round(1000*ins["slip_ins"], 2), first_block=st.get("first_block"), nonpad_env=st["nonpad_env"],
               contacts_close=st.get("contacts_close"), pcorr_err_mm=PC["err"], pre_clear=pre_clear, yaw_sel=st.get("yaw_sel"), reach=reach, ik_err_mm=[round(1000*e[0], 1) for e in ik_e], grip_frac=round(frac, 3), close_rule=SH.CLOSE)
    if record: res["trace"] = np.array(trace)
    return res


def run_one(hand, clr, z, dt, pert=None, seed=None, record=False):
    pert = pert or {}; S = plant(hand, clr, dt, pert, seed); m = S["m"]
    og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    m.body_mass[ob] = PEG["mass"]*pert.get("mass", 1.0); m.body_inertia[ob] = m.body_inertia[ob]*pert.get("mass", 1.0)
    m.geom_friction[og][0] = PP.CONTACT["friction"][0]*pert.get("mu", 1.0)
    plan = SH.load_plan(hand, "peg")
    return rollout(S, clr, z, plan, pert, record)


def _eval(args):
    hand, clr, z, dt, pert, seed = args
    try: return run_one(hand, clr, z, dt, pert, seed)
    except Exception as ex:
        import traceback; return dict(ok=False, reasons=[f"error {ex!r} {traceback.format_exc()[-300:]}"])


def validate(hand, clr, seeds=(0, 1, 2), workers=4, tag=""):
    from multiprocessing import Pool
    keys = ["nominal"] + list(PH.PERTS); z = np.zeros(SH.NZ).tolist()
    jobs = [(hand, clr, z, dt, PH.PERTS.get(k), sd) for sd in seeds for k in keys for dt in (0.001, 0.0005)]
    with Pool(workers, maxtasksperchild=1) as pool: R = pool.map(_eval, jobs, chunksize=1)
    rows = {f"s{j[5]}/{k}@{j[3]*1000:g}ms": r for j, k, r in zip(jobs, [k for sd in seeds for k in keys for dt in (0, 1)], R)}
    def both(sd, k): return rows[f"s{sd}/{k}@1ms"]["ok"] and rows[f"s{sd}/{k}@0.5ms"]["ok"]
    per = {f"s{sd}": dict(nominal=both(sd, "nominal"), P=sum(both(sd, k) for k in PH.PERTS)) for sd in seeds}
    nom = sum(p["nominal"] for p in per.values()); P = sum(p["P"] for p in per.values())
    summ = dict(valid_nominal=f"{nom}/{len(seeds)}", P_pooled=f"{P}/{4*len(seeds)}", robust=bool(nom == len(seeds) and all(p["P"] >= 3 for p in per.values())), per_seed=per)
    out = dict(hand=hand, clr=clr, z=z, summary=summ, rows=rows); os.makedirs(f"{OUT}/{hand}/peg_{clr}", exist_ok=True)
    json.dump(out, open(f"{OUT}/{hand}/peg_{clr}/validation{tag}.json", "w"), indent=1, default=float); return out


if __name__ == "__main__":
    cmd = sys.argv[1]; hand = sys.argv[2]
    if cmd == "predict": predict(hand)
    elif cmd == "smoke":
        clr = sys.argv[3] if len(sys.argv) > 3 else "c10"; dt = float(sys.argv[4]) if len(sys.argv) > 4 else 0.001; t = time.time()
        r = run_one(hand, clr, np.zeros(SH.NZ), dt, None, 0); print({k: v for k, v in r.items() if k != "trace"}); print(f"{time.time() - t:.1f} s")
    elif cmd == "validate":
        clr = sys.argv[3]; seeds = tuple(int(s) for s in sys.argv[4].split(",")) if len(sys.argv) > 4 else (0, 1, 2)
        v = validate(hand, clr, seeds, workers=int(os.environ.get("H5_WORKERS", "4")), tag=os.environ.get("H5_TAG", "")); print(json.dumps(v["summary"]))
