"""H2 precision pinch, disc lying flat: SLIDE-TO-EDGE then EDGE PINCH (stock G1H, Dex3, no weld, contact friction only).

The direct pinch is predicted infeasible (precision_pinch.predict: the tips would go 1.5 mm or more into the table).
Construction from the spec (same contact contract, same finger servo, same lag, same gates as precision_pinch):
  1. Dragging the disc by pressing on its top is IMPOSSIBLE with one friction coefficient: it needs
     mu_f N > mu_t (N + m g), and mu_f = mu_t (object priority sets mu for every contact of the disc).
  2. RIM PUSH: the open pinch hand straddles the disc (opposition axis along world x), is lowered until its lowest tip is
     ~1 mm over the table, and is moved toward the robot; the trailing pad meets the rim (3 mm tall) and pushes the disc.
     Needed push force mu m g = 0.06 N.
  3. EDGE PINCH: with the overhang over the table's near edge, the thumb pad goes UNDER the disc and the index pad ON it
     (opposition axis vertical). The scan over the approach directions perpendicular to the opposition axis gives the
     smallest thumb reach past the contact (d_min): the contact must sit d_min from the edge, the overhang must be
     d_min + 3 mm (pad engagement), and the disc must not tip: overhang < r - 1 mm.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import precision_pinch as PP
from engine import core
import branch_i as BI, balance as B_

OUT = PP.OUT
X_EDGE = 0.45 - 0.20          # the table's near edge (table centre x 0.45, half-length 0.20)
NAME = "disc"


def edge_plan(hand, sgn=1, verbose=False):
    """Vertical-opposition pinch synthesis (sgn +1: thumb below, index above; sgn -1: index below, thumb above;
    aperture = disc thickness) + approach scan."""
    o = PP.OBJECTS[NAME]; r = o["size"][0]; H = o["h"]; best = None; rows = []
    for e in (0.0015, 0.003, 0.005):
        q, fr = PP.synth(hand, "pinch", H, e, h_c=0.05, H=0.06)          # h_c large: the table rule is replaced below
        if fr["cost"] > 1e-3: continue
        hand.set(q); V = hand.verts_hand(stride=3); u = fr["u"]; c = fr["c"]
        a0 = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0, 0]); a0 /= np.linalg.norm(a0); b0 = np.cross(u, a0)
        for th in np.linspace(-np.pi, np.pi, 72, endpoint=False):
            a = np.cos(th)*a0 + np.sin(th)*b0
            # world: x along a (toward the table), z along -u (thumb below), contact at mid-thickness
            zc = H/2; d_min = 0.0; oth_ok = True
            for k, Vk in V.items():
                xw = (Vk - c) @ a; zw = zc - sgn*((Vk - c) @ u)
                low = zw < 0.0005                                   # below the table top: must stay in front of the edge
                if low.any(): d_min = max(d_min, float(xw[low].max()) + 0.0005)
                if k not in (PP.side("right_hand_thumb_2_link"), PP.side("right_hand_index_1_link")):
                    # other links: in the disc footprint band (from the contact to 2 cm past it) they must clear the disc top by 3 mm
                    band = (xw > -0.002) & (xw < 0.02) & (zw > -0.001) & (zw < H + 0.003)
                    if band.any(): oth_ok = False
            ov = d_min + 0.003
            ok = oth_ok and ov < r - 0.001
            rows.append(dict(e_mm=1000*e, th_deg=round(float(np.degrees(th))), d_min_mm=round(1000*d_min, 1), overhang_mm=round(1000*ov, 1), others_clear=oth_ok, feasible=bool(ok)))
            key = (ok, oth_ok, -d_min)
            if best is None or key > best[0]: best = (key, dict(e=e, q=q, frame=fr, a=a, d_min=d_min, overhang=ov, feasible=bool(ok), sgn=sgn))
    P = best[1]; P["scan_best"] = sorted(rows, key=lambda x: (not x["feasible"], x["d_min_mm"]))[:6]
    if verbose: print({k: v for k, v in P.items() if k not in ("q", "frame")}, flush=True)
    return P


def ik_multi(S, R_star, c_loc, q_f, pt, n=24, seed=0, d0=None):
    """Arm IK from n random arm configurations (seeded), best residual: (pos_err, rot_err, q_arm)."""
    m = S["m"]; jid, bid = PP._ids(m); hb = bid(PP.side("right_wrist_yaw_link")); rng = np.random.default_rng(seed)
    arm_q = [int(m.jnt_qposadr[jid(n_)]) for n_ in PP.ARM]; arm_d = [int(m.jnt_dofadr[jid(n_)]) for n_ in PP.ARM]
    lo = np.array([m.jnt_range[jid(n_)][0] + 0.01 for n_ in PP.ARM]); hi = np.array([m.jnt_range[jid(n_)][1] - 0.01 for n_ in PP.ARM])
    best = (9.0, 9.0, None, 99.0)
    for i in range(n):
        dk = mujoco.MjData(m); dk.qpos[:] = S["q_settled"] if d0 is None else d0
        for n_, v in q_f.items(): dk.qpos[int(m.jnt_qposadr[jid(n_)])] = v
        if i: dk.qpos[arm_q] = lo + rng.random(len(lo))*(hi - lo)
        e = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_loc, pt, R_star, iters=600)
        # reject arm branches in collision (e.g. the shoulder-yaw branch that drives the upper arm into the torso)
        mujoco.mj_collision(m, dk); ncol = 0
        for c in dk.contact[:dk.ncon]:
            b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom1])) or ""; b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[c.geom2])) or ""
            arm1 = any(k in b1 for k in tuple(PP.side(x_) for x_ in (PP.side("right_shoulder"), PP.side("right_elbow"), PP.side("right_wrist"), PP.side("right_hand")))); arm2 = any(k in b2 for k in tuple(PP.side(x_) for x_ in (PP.side("right_shoulder"), PP.side("right_elbow"), PP.side("right_wrist"), PP.side("right_hand"))))
            if (arm1 or arm2) and not (arm1 and arm2) and "obj" not in (b1, b2) and c.dist < 0.0: ncol += 1
        sc = e[0] + 0.05*e[1] + 0.05*ncol
        if sc < best[3]: best = (e[0], e[1], dk.qpos[arm_q].copy(), sc)
        if e[0] < 3e-4 and e[1] < 5e-3 and ncol == 0: break
    return best


def slide_pad(hand, q0, fn, e, fr, delta):
    """Finger joints moving pad fn by delta along the opposition axis AWAY from the other pad (delta < 0: toward it),
    keeping its normal; least squares on that finger's joints only."""
    from scipy.optimize import least_squares
    js = [n for n in PP.FJ if n.split("_")[2] == fn]; q = dict(q0); u = fr["u"]
    p0 = fr["pT"] if fn == "thumb" else fr["pF"]; away = u if fn == "thumb" else -u; tgt = p0 + delta*away
    hand.set(q); _, n0 = hand.to_hand(*hand.pad_world(fn, e))
    lo = np.array([hand.rng[n][0] for n in js]); hi = np.array([hand.rng[n][1] for n in js])
    def res(x):
        q.update(dict(zip(js, x))); hand.set(q); p, n = hand.to_hand(*hand.pad_world(fn, e))
        return np.concatenate([1000*(p - tgt), 3*(n - n0)])
    sol = least_squares(res, np.clip([q0[n] for n in js], lo + 1e-4, hi - 1e-4), bounds=(lo, hi)); q.update(dict(zip(js, sol.x))); return q


def R_edge(P, yaw):
    """Hand rotation: approach a -> world +x (turned by yaw), opposition u -> world -z (thumb below)."""
    u = P.get("sgn", 1)*P["frame"]["u"]; a = P["a"]                            # hand-frame triad (a, (-u) x a, -u) right-handed
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0]); zz = np.array([0, 0, 1.0]); y = np.cross(zz, x)
    return np.stack([x, y, zz], 1) @ np.stack([a, np.cross(-u, a) / np.linalg.norm(np.cross(-u, a)), -u], 1).T


def predict(write=True):
    m = mujoco.MjModel.from_xml_path(PP.W.BASE["G1H"]); hand = PP.Hand(m); jid, _ = PP._ids(m)
    rating = {n: float(m.jnt_actfrcrange[jid(n)][1]) for n in PP.FJ}; o = PP.OBJECTS[NAME]; mu = PP.CONTACT["friction"][0]
    # both finger orders, each checked for arm reachability on the standing plant (multi-start IK at the contact pose)
    Sp = PP.plant(NAME, 0.001); reach = {}; cands = {}
    for sgn in (1, -1):
        Pc = edge_plan(hand, sgn, verbose=True); cands[sgn] = Pc
        pc = np.array([X_EDGE - Pc["d_min"] - 0.0005, PP.OBJ_XY[1], PP.TOP + o["h"]/2])
        best = min(((ik_multi(Sp, R_edge(Pc, yw), Pc["frame"]["c"], Pc["q"], pc)[0], yw) for yw in np.linspace(-0.6, 0.9, 6)), key=lambda x: x[0])
        reach[sgn] = dict(ik_res_mm=round(1000*best[0], 1), yaw0=float(best[1]), d_min_mm=round(1000*Pc["d_min"], 1), overhang_mm=round(1000*Pc["overhang"], 1), feasible_geom=Pc["feasible"])
        Pc["yaw0"] = float(best[1]); Pc["ik_res"] = best[0]
    sgn = min((1, -1), key=lambda k: (not cands[k]["feasible"], cands[k]["ik_res"] > 0.002, cands[k]["d_min"]))
    P = cands[sgn]; hand.set(P["q"]); u = P["frame"]["u"]
    def nmax(fn, sign):
        Jh = hand.jac(fn, P["e"]); lim = []
        for n in [n for n in PP.FJ if n.split("_")[2] == fn]:
            k = abs(float(Jh[:, hand.dof[n]] @ (sign*u)))
            if k > 1e-6: lim.append((rating[n]/k, n))
        return min(lim) if lim else (0.0, None)
    NT = nmax("thumb", 1.0); NI = nmax("index", -1.0)
    a_shake = PP.SHAKE["amp"]*(2*np.pi*PP.SHAKE["f"])**2*0.17*(1 + PP.SHAKE["amp"])
    # vertical opposition: gravity is ALONG the normal (thumb carries it), the shake is tangential -> friction 2 mu N
    N_req_shake = o["mass"]*a_shake/(2*mu); N_req_g = o["mass"]*(G := 9.80665)      # thumb must also carry the weight (index pushes down by N)
    pred = dict(order={1: "thumb below / index above", -1: "index below / thumb above"}[P["sgn"]], reach=reach, yaw0=P["yaw0"], drag_on_top_feasible=False, drag_reason="mu_f N > mu_t (N + m g) is impossible with mu_f = mu_t",
                push_force_N=round(mu*o["mass"]*G, 3), edge_e_mm=1000*P["e"], d_min_mm=round(1000*P["d_min"], 1),
                overhang_mm=round(1000*P["overhang"], 1), tip_limit_overhang_mm=1000*(o["size"][0] - 0.001), feasible=P["feasible"],
                N_thumb_max=round(NT[0], 1), thumb_limiting=NT[1], N_index_max=round(NI[0], 1), index_limiting=NI[1],
                N_req_tangential_shake=round(N_req_shake, 3), thumb_extra_for_weight_N=round(N_req_g, 3),
                slip_margin=round(min(NT[0], NI[0])/max(N_req_shake, 1e-9), 1), a_shake=round(a_shake, 1), scan_best=P["scan_best"])
    if write:
        json.dump(pred, open(f"{OUT}/prediction_disc_edge.json", "w"), indent=1, default=float)
        PE = dict(e=P["e"], sgn=P["sgn"], yaw0=P["yaw0"], q=P["q"], a=P["a"].tolist(), d_min=P["d_min"], overhang=P["overhang"], feasible=P["feasible"],
                  frame={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in P["frame"].items()})
        json.dump(PE, open(f"{OUT}/plan_disc_edge.json", "w"), indent=1, default=float)
    return pred


def load_edge_plan():
    P = json.load(open(f"{OUT}/plan_disc_edge.json")); P["a"] = np.asarray(P["a"]); P["frame"] = {k: (np.asarray(v) if isinstance(v, list) else v) for k, v in P["frame"].items()}
    return P


NZE = 7   # search: push height (mm), overhang offset (mm), edge contact x/y/z offsets (mm, mm, mm), grip fraction, approach yaw


def rollout_edge(S, z, record=False, verbose=False, dbg=()):
    """Push the disc toward the near table edge with the open pinch hand, re-plan from the perceived disc pose, edge-pinch
    (thumb under the overhang), lift 10 cm, hold 3 s, shake 0.2 rad / 2 Hz. Same servos, lag and gates as PP.rollout."""
    m = S["m"]; d = mujoco.MjData(m); dt = m.opt.timestep; BI.settle(S); BI._set_capacity_limits(m, S, None)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; mujoco.mj_forward(m, d)
    z = np.asarray(z, float); o = PP.OBJECTS[NAME]; r = o["size"][0]; H = o["h"]; TOP = PP.TOP
    frac = PP.grip_frac(z[5])
    jid, bid = PP._ids(m); hb = bid(PP.side("right_wrist_yaw_link")); ob = bid("obj")
    J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = [aid_of[jid(n)] for n in PP.ARM]; arm_q = [int(m.jnt_qposadr[jid(n)]) for n in PP.ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in PP.ARM]
    fa = [aid_of[jid(n)] for n in PP.FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    ctl = core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(S); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(S["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(arm_a)
    for i, a in enumerate(J["aid"]):
        om = PP.OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    hand = PP.Hand(m); Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); tau = float(m.jnt_actfrcrange[j][1])
        BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), tau*(frac if n != PP.side("right_hand_thumb_0_joint") else 1.0))
    from engine import grip_reflex as GR; RX = GR.GripReflex(m, [ob], o['mass'], frac, fa, PP.FJ)     # grip-load reflex (GRIP_REFLEX=1 active, else monitor only)
    for (a_, dof, qad, tau, kp, kd) in S["held"]:
        if a_ not in fa: d.ctrl[a_] = S["q_settled"][qad]
    lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
    # ---- stage 1: rim push with the open direct-pinch hand (opposition axis along world x)
    Pd = PP.load_plan(NAME); frd = Pd["frame"]; c_h = frd["c"]; u_h = frd["u"]; down_h = np.asarray(frd["down"], float); third_h = np.cross(down_h, u_h)
    q_po, fro = PP.synth(hand, "pinch", Pd["w"] + 0.02, Pd["e"], Pd["h_c"], Pd["H"], x0=frd["x"], phi=0.0)
    hand.set(q_po); V = hand.verts_hand(stride=3)
    tip_open = max(float(((V[k] - c_h) @ down_h).max()) for k in (PP.side("right_hand_thumb_2_link"), PP.side("right_hand_index_1_link")))
    half_ap = 0.5*float(np.linalg.norm(fro["pT"] - fro["pF"]))
    def R_of(ux): ux = np.asarray(ux, float); return np.stack([ux, [0, 0, -1.0], np.cross([0, 0, -1.0], ux)], 1) @ np.stack([u_h, down_h, third_h], 1).T
    PE = load_edge_plan(); yaw = PE["yaw0"] + 0.3*z[6]; ov_t = PE["d_min"] + 0.001 + 0.0035 + 0.001*z[1]      # edge clearance 1 mm + pad engagement 3.5 mm (8.2 -> 9.7 mm, see RESULTS)
    p0 = d.xpos[ob].copy(); x_t = X_EDGE + r - ov_t
    tipf = {k: float(((V[k] - c_h) @ down_h).max()) for k in (PP.side("right_hand_thumb_2_link"), PP.side("right_hand_index_1_link"))}
    c_start = np.array([p0[0], p0[1], TOP + 0.01]); c_end = np.array([x_t - half_ap + r, p0[1], TOP + 0.01])
    def ik_seq(points, R_star, c_loc, q_f):
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos
        for n, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = q_f[n]
        qs, es = [], []
        for pt in points:
            es.append(PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_loc, pt, R_star)); qs.append(dk.qpos[arm_q].copy())
        return qs, es
    up = np.array([0, 0, 0.04]); up2 = np.array([0, 0, 0.08])
    # the push direction is along world x either way round (which pad trails is free): the better-reached one (IK) is used
    R_push = min((R_of([1.0, 0, 0]), R_of([-1.0, 0, 0])), key=lambda Rr: sum(e[0] for e in ik_seq([c_start + up, c_start, c_end], Rr, c_h, q_po)[1]))
    # the TRAILING pad (on the far side of the disc, +x) does the pushing: its lowest point is put 1 mm over the table
    trail = PP.side("right_hand_thumb_2_link") if (R_push @ (fro["pT"] - fro["c"]))[0] > 0 else PP.side("right_hand_index_1_link")
    # control point = the trailing pad's LOWEST vertex (its tip): it starts 15 mm behind the far rim (clear of the rounded nose) and 1 mm over the table,
    # and ends where the disc's far rim must be for the target overhang (x_t + r)
    v_tip = V[trail][int(np.argmax((V[trail] - c_h) @ down_h))]
    # nose: how far the trailing finger's surface (within the 3 mm rim height above its lowest point) reaches ahead of
    # that point in the push direction (world -x): the disc's far rim ends there
    pdir = R_push.T @ np.array([-1.0, 0, 0]); hgt = (V[trail] - v_tip) @ down_h; band = hgt > -H
    nose = float(((V[trail][band] - v_tip) @ pdir).max())
    zt = TOP - 0.004 + 0.001*z[0]          # commanded 4 mm into the table (2-3 mm left the nose riding over the rim): the tip drags ON the table (arm servo preload), so the rim cannot pass under its rounded nose
    c_start = np.array([p0[0] + r + 0.015, p0[1], zt]); c_end = np.array([x_t + r + nose, p0[1], zt])
    (q_pa, q_pd, q_pe, q_pu), ik_push = ik_seq([c_start + up, c_start, c_end, c_end + up2], R_push, v_tip, q_po)
    dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = q_pa
    for n, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = q_po[n]
    PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, v_tip, np.array([0.12, p0[1], TOP + 0.22]), R_push); q_via = dk.qpos[arm_q].copy()
    dkp = mujoco.MjData(m); dkp.qpos[:] = d.qpos; dkp.qpos[arm_q] = q_pd; qa_push = None
    for n, qa_ in zip(PP.FJ, fq): dkp.qpos[qa_] = q_po[n]
    q_arm0 = d.qpos[arm_q].copy(); qf0 = d.qpos[fq].copy(); vpo = np.array([q_po[n] for n in PP.FJ])
    # ---- stage 2 (planned at t_plan from the perceived disc pose): edge pinch
    frE = PE["frame"]; cE = frE["c"]; qE = PE["q"]
    # open / close along the FIXED opposition axis u (a free-u synthesis swung the top pad round behind the rim, so that
    # closing swept it edge-on into the rim and squeezed the disc out): the top pad backs off 10 mm along u, the under pad
    # stays at its grasp pose; closing drives each pad 1.5 mm past its contact (servo torque saturates at frac x rating)
    under = "thumb" if PE["sgn"] > 0 else "index"; top = "index" if under == "thumb" else "thumb"
    q_eo = slide_pad(hand, qE, top, PE["e"], frE, 0.010); q_ec = slide_pad(hand, slide_pad(hand, qE, top, PE["e"], frE, -0.0015), under, PE["e"], frE, -0.0015)
    veo = np.array([q_eo[n] for n in PP.FJ]); vec = np.array([q_ec[n] for n in PP.FJ])
    R_e = R_edge(PE, yaw); E = {}
    def plan_edge():
        pd = d.xpos[ob].copy(); xc = min(X_EDGE - PE["d_min"] - 0.001, pd[0] - r + 0.0035) + 0.001*z[2]      # 1 mm clear of the edge face, >= 3.5 mm onto the disc
        pc = np.array([xc, pd[1] + 0.001*z[3], TOP + H/2 + 0.0005*z[4]])
        pts = [pc + np.array([-0.06, 0, 0.08]), pc + np.array([-0.06, 0, -0.002]), pc + np.array([0, 0, -0.002]), pc, pc + np.array([0, 0, PP.LIFT])]
        e0 = ik_multi(S, R_e, cE, q_eo, pts[2], d0=d.qpos.copy())          # multi-start at the insertion pose, then sequential
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = e0[2]
        for n, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = q_eo[n]
        qs, es = [], []
        for pt in pts: es.append(PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, cE, pt, R_e)); qs.append(dk.qpos[arm_q].copy())
        E.update(q=qs, e=es, pc=pc, disc=pd)
    T_ = dict(via=1.2, pre=2.0, down=2.6, push=4.4, rise=4.9, plan=4.9, e_hi=5.7, e_lo=6.2, e_in=7.0, e_up=7.3, c1=7.6, c2=7.9, close=8.5, t_lift=8.9)
    t_lift = T_["t_lift"]; t_lift_end = t_lift + 1.5; t_shake = t_lift_end + PP.HOLD; t_end = t_shake + PP.SHAKE["T"] + 0.5
    wp = PP.ARM.index(PP.side("right_wrist_pitch_joint"))
    def smooth(x): x = float(np.clip(x, 0, 1)); return x*x*(3 - 2*x)
    def seg(t, t0, t1, qa, qb): return qa + smooth((t - t0)/(t1 - t0))*(qb - qa)
    tgt_f = None; tg = np.array(d.ctrl); stats = dict(nonfoot=False, upright_min=1.0, obj_table_after_lift=False)
    fl = S["floor"]; feet = S["foot_geoms"]; robot_geoms = {g for g in range(m.ngeom) if int(m.body_rootid[int(m.geom_bodyid[g])]) == int(m.body_rootid[bid("pelvis")])}; tb = bid("torso_link")
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(PP.HAND) or b == hb}
    tbl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table_top"); og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
    rel0 = None; slip = 0.0; slip_hold = 0.0; z_obj0 = float(d.xpos[ob][2]); z_lift = None; trace = []; fz_prev = 1e3; contacts_at = {}; rise_max = 0.0; push_res = None
    nsteps = int(t_end/dt); alpha = dt/(PP.LAG + dt)
    for s in range(nsteps):
        t = s*dt; k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc:
            ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
            if t >= T_["plan"] and not E: plan_edge(); push_res = dict(disc_x=round(float(E["disc"][0]), 4), overhang_mm=round(1000*(X_EDGE - (E["disc"][0] - r)), 1), disc_dy_mm=round(1000*(E["disc"][1] - p0[1]), 1))
            if t < T_["via"]: qa_t = seg(t, 0.3, T_["via"], q_arm0, q_via); qf_t = seg(t, 0.3, 1.3, qf0, vpo)
            elif t < T_["pre"]: qa_t = seg(t, T_["via"], T_["pre"], q_via, q_pa); qf_t = vpo
            elif t < T_["down"]: qa_t = seg(t, T_["pre"], T_["down"], q_pa, q_pd); qf_t = vpo
            elif t < T_["push"]:
                # 0.3 s settle on the table, then a constant-speed push in x; the tip's y FOLLOWS the perceived disc centre
                # (a point pusher is laterally unstable open-loop: the disc slides round the rounded nose)
                lam = float(np.clip((t - T_["down"] - 0.3)/(T_["push"] - T_["down"] - 0.3), 0, 1))
                if k_c % 5 == 0 or qa_push is None:
                    pt = np.array([c_start[0] + lam*(c_end[0] - c_start[0]), float(d.xpos[ob][1]) if lam > 0 else c_start[1], zt])
                    PP.arm_ik(m, dkp, arm_q, arm_d, lo, hi, hb, v_tip, pt, R_push, iters=40); qa_push = dkp.qpos[arm_q].copy()
                qa_t = qa_push; qf_t = vpo
            elif t < T_["rise"]: qa_t = seg(t, T_["push"], T_["rise"], q_pe, q_pu); qf_t = vpo
            elif t < T_["e_hi"]: qa_t = seg(t, T_["plan"], T_["e_hi"], q_pu, E["q"][0]); qf_t = seg(t, T_["plan"], T_["e_hi"], vpo, veo)
            elif t < T_["e_lo"]: qa_t = seg(t, T_["e_hi"], T_["e_lo"], E["q"][0], E["q"][1]); qf_t = veo
            elif t < T_["e_in"]: qa_t = seg(t, T_["e_lo"], T_["e_in"], E["q"][1], E["q"][2]); qf_t = veo
            elif t < T_["e_up"]: qa_t = seg(t, T_["e_in"], T_["e_up"], E["q"][2], E["q"][3]); qf_t = veo
            elif t < T_["c2"]:
                # proprioceptive correction (joint encoders -> forward kinematics): the arm servo sags ~2-3 mm under gravity,
                # more than the 1.5 mm half-thickness, so the measured contact-point error is added to the IK target twice
                k_ = "c1" if t < T_["c1"] else "c2"; t0_ = T_["e_up"] if k_ == "c1" else T_["c1"]
                if k_ not in E:
                    Rh = d.xmat[hb].reshape(3, 3); err = E["pc"] - (d.xpos[hb] + Rh @ cE); err = err*min(1.0, 0.004/max(np.linalg.norm(err), 1e-9)); E["corr"] = E.get("corr", np.zeros(3)) + err
                    dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = E["q"][3]
                    for n, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = q_eo[n]
                    eik = PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, cE, E["pc"] + E["corr"], R_e); E.setdefault("ik_corr_mm", []).append(round(1000*eik[0], 1)); qprev = E.get("qc", E["q"][3]); E[k_] = (qprev, dk.qpos[arm_q].copy()); E["qc"] = E[k_][1]
                    PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, cE, E["pc"] + E["corr"] + np.array([0, 0, PP.LIFT]), R_e); E["ql"] = dk.qpos[arm_q].copy()
                    E.setdefault("err_mm", []).append(np.round(1000*err, 1).tolist())
                qa_t = seg(t, t0_, t0_ + 0.2, *E[k_]); qf_t = veo
            elif t < T_["close"]: qa_t = E["qc"]; qf_t = seg(t, T_["c2"], T_["close"], veo, vec)
            elif t < t_lift: qa_t = E["qc"]; qf_t = vec
            else: qa_t = seg(t, t_lift, t_lift_end, E["qc"], E["ql"]); qf_t = vec
            qa_t = np.array(qa_t, float).copy()
            if t_shake <= t < t_shake + PP.SHAKE["T"]: qa_t[wp] += PP.SHAKE["amp"]*np.sin(2*np.pi*PP.SHAKE["f"]*(t - t_shake))
            tg[arm_a] = qa_t; tg[fa] = qf_t
            for (a_, dof, qad, tau, kp, kd) in S["held"]:
                if a_ not in fa: tg[a_] = S["q_settled"][qad]
            tgt_f = tg.copy() if tgt_f is None else tgt_f
            RX.tick(m, d, t, t >= T_['close'])
        tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        RX.step(m); BI.backemf_brake(m, d, S); mujoco.mj_step(m, d)
        if s % 5 == 0:
            fz = 0.0; obj_tbl = False; hl = set(); ht = set()
            for ci in range(d.ncon):
                c = d.contact[ci]
                if fl in (c.geom1, c.geom2):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]; oth = c.geom2 if c.geom1 == fl else c.geom1
                    if oth not in feet and oth in robot_geoms: stats["nonfoot"] = True
                if og in (c.geom1, c.geom2):
                    oth = c.geom2 if c.geom1 == og else c.geom1
                    if oth == tbl: obj_tbl = True
                    elif int(m.geom_bodyid[oth]) in hand_bodies: hl.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])).replace(PP.HAND + "_", ""))
                if tbl in (c.geom1, c.geom2):
                    oth = c.geom2 if c.geom1 == tbl else c.geom1
                    if int(m.geom_bodyid[oth]) in hand_bodies: ht.add(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])).replace(PP.HAND + "_", ""))
            fz_prev = fz; stats["upright_min"] = min(stats["upright_min"], float(d.xmat[tb][8]))
            R = d.xmat[hb].reshape(3, 3); rel = R.T @ (d.xpos[ob] - d.xpos[hb])
            if abs(t - T_["push"]) < 2.5*dt: contacts_at["push"] = sorted(hl)
            if abs(t - t_lift) < 2.5*dt: contacts_at["close"] = sorted(hl); z_obj0 = float(d.xpos[ob][2])
            if t >= t_lift_end and rel0 is None: rel0 = rel.copy(); z_lift = float(d.xpos[ob][2]); contacts_at["lift_end"] = sorted(hl)
            if t >= t_lift: rise_max = max(rise_max, float(d.xpos[ob][2]) - z_obj0)
            if rel0 is not None:
                sl = float(np.linalg.norm(rel - rel0)); slip = max(slip, sl)
                if t < t_shake: slip_hold = max(slip_hold, sl)
                if obj_tbl: stats["obj_table_after_lift"] = True
            if record and s % 20 == 0: trace.append(d.qpos.copy())
            if any(abs(t - td) < 2.5*dt for td in dbg):
                cw = d.xpos[hb] + R @ (cE if t >= T_["plan"] else v_tip)
                bn = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "world")
                arm_c = sorted({bn(c.geom1)[:16] + "~" + bn(c.geom2)[:16] for c in d.contact[:d.ncon] if PP.SIDE in bn(c.geom1) + bn(c.geom2)})
                print(f"t {t:.2f} armq {np.round(d.qpos[arm_q], 2)} tgt {np.round(tgt_f[arm_a], 2)} arm-contacts {arm_c}")
                pads = {fn: np.round(d.xpos[hand.prof[fn]["b"]] + d.xmat[hand.prof[fn]["b"]].reshape(3, 3) @ hand.padf(fn, PE["e"])[0], 4) for fn in ("thumb", "index")}
                print(f"t {t:.2f} pads {pads} pc {np.round(E.get('pc', np.zeros(3)), 4)} c {np.round(cw, 4)} disc {np.round(d.xpos[ob], 4)} tilt {np.round(d.xmat[ob][8], 3)} hand-obj {sorted(hl)} hand-table {sorted(ht)} fq {np.round(d.qpos[fq], 2)}", flush=True)
    z_end = float(d.xpos[ob][2]); lift = (z_lift - z_obj0) if z_lift is not None else 0.0
    in_hand_end = bool(z_end > TOP + H/2 + 0.05); balanced = (not stats["nonfoot"]) and stats["upright_min"] > 0.85
    ok = bool(in_hand_end and lift >= PP.LIFT - 0.01 and slip < PP.SLIP_MAX and balanced and not stats["obj_table_after_lift"])
    reasons = [r_ for r_, bad in (("dropped", not in_hand_end), ("lift<9cm", lift < PP.LIFT - 0.01), ("slip>=5mm", slip >= PP.SLIP_MAX), ("balance", not balanced), ("on_table_after_lift", stats["obj_table_after_lift"])) if bad]
    n_pinch = len({"thumb_2_link", "index_1_link"} & set(contacts_at.get("close") or []))
    ov_err = abs((push_res or {}).get("overhang_mm", 0.0)/1000 - ov_t) if push_res else 0.05
    cost = (0 if in_hand_end else 1.0) + max(0.0, PP.LIFT - 0.01 - max(lift, min(rise_max, PP.LIFT)))*20 + min(slip, 0.02)*50 + (0 if balanced else 2.0) + (0.05*frac if in_hand_end else 20*ov_err + 0.25*(2 - n_pinch))
    res = dict(ok=ok, reasons=reasons, cost=round(float(cost), 4), lift=round(lift, 4), slip=round(slip, 4), slip_hold=round(slip_hold, 4), z_end=round(z_end - TOP, 4),
               push=push_res, overhang_target_mm=round(1000*ov_t, 1), contacts_push=contacts_at.get("push"), contacts_close=contacts_at.get("close"), contacts_lift=contacts_at.get("lift_end"),
               balanced=balanced, upright_min=round(stats["upright_min"], 3), ik_push_mm=[round(1000*e[0], 1) for e in ik_push], ik_edge_mm=[round(1000*e[0], 1) for e in E.get("e", [])],
               nose_mm=round(1000*nose, 1), tips_mm={k[11:16]: round(1000*v, 1) for k, v in tipf.items()}, trail=trail[11:16], corr_err_mm=E.get("err_mm"), ik_corr_mm=E.get("ik_corr_mm"), grip_frac=round(frac, 3), rise_max=round(rise_max, 4), dt=dt)
    res["reflex"] = RX.summary()
    if record: res["trace"] = np.array(trace)
    if record: res["reflex_trace"] = RX.trace
    if verbose: print({k: v for k, v in res.items() if k != "trace"}, flush=True)
    return res


def run_one(z, dt, pert=None, record=False):
    pert = pert or {}; S = PP.plant(NAME, dt, {k: pert[k] for k in ("dx", "dy", "yaw") if k in pert}); m = S["m"]
    og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom"); ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    m.body_mass[ob] = PP.OBJECTS[NAME]["mass"]*pert.get("mass", 1.0); m.body_inertia[ob] = m.body_inertia[ob]*pert.get("mass", 1.0)
    m.geom_friction[og][0] = PP.CONTACT["friction"][0]*pert.get("mu", 1.0)
    return rollout_edge(S, z, record=record)


def _eval(args):
    z, dt, pert = args
    try: return run_one(z, dt, pert)
    except Exception as ex: return dict(ok=False, reasons=[f"error {ex}"], cost=10.0)


def search(iters=20, seed=1, workers=5, pop=12, sigma=0.5, x0=None):
    import cma
    from multiprocessing import Pool
    out_dir = f"{OUT}/disc_edge"; os.makedirs(out_dir, exist_ok=True); log = open(f"{out_dir}/search_s{seed}.log", "a")
    es = cma.CMAEvolutionStrategy(np.zeros(NZE) if x0 is None else np.asarray(x0, float), sigma, dict(seed=seed, popsize=pop, bounds=[-2.0, 2.0], verbose=-9))
    best = (1e9, None, None); t0 = time.time()
    with Pool(workers, maxtasksperchild=1) as pool:
        for it in range(iters):
            X = es.ask(); conds = [None, PP.TRAIN["T1"], PP.TRAIN["T2"]]; RR = pool.map(_eval, [(x, core.DT_OPT, c) for x in X for c in conds], chunksize=1); nc = len(conds); R = []
            for i_ in range(len(X)):
                rs = RR[i_*nc:(i_ + 1)*nc]; r0 = dict(rs[0]); r0["cost"] = float(np.mean([r["cost"] for r in rs]) + 0.5*max(r["cost"] for r in rs))
                r0["ok"] = all(r["ok"] for r in rs); r0["train"] = [(r["ok"], r.get("reasons"), r.get("slip")) for r in rs[1:]]; R.append(r0)
            F = [r["cost"] for r in R]; es.tell(X, F); i = int(np.argmin(F))
            if F[i] < best[0]: best = (F[i], X[i].tolist(), R[i])
            msg = f"it {it} best {best[0]:.4f} gen-best {F[i]:.4f} ok {sum(r['ok'] for r in R)}/{len(R)} | {json.dumps({k: R[i].get(k) for k in ('reasons', 'lift', 'slip', 'push', 'contacts_close', 'contacts_lift', 'train')})} ({time.time() - t0:.0f} s)"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            json.dump(dict(name="disc_edge", seed=seed, it=it, best_cost=best[0], z=best[1], res=best[2]), open(f"{out_dir}/search_s{seed}_best.json", "w"), indent=1, default=float)
            if best[2] is not None and best[2]["ok"] and it >= 3: break
    return best


def validate(z, workers=5):
    from multiprocessing import Pool
    jobs = [(z, dt, p) for dt in (0.001, 0.0005) for p in [None] + list(PP.PERTS.values())]
    with Pool(workers, maxtasksperchild=1) as pool: R = pool.map(_eval, jobs, chunksize=1)
    keys = ["nominal"] + list(PP.PERTS); rows = {f"{k}@{dt*1000:g}ms": r for (dt, k), r in zip([(dt, k) for dt in (0.001, 0.0005) for k in keys], R)}
    nom_ok = rows["nominal@1ms"]["ok"] and rows["nominal@0.5ms"]["ok"]; rob = sum(rows[f"{k}@1ms"]["ok"] and rows[f"{k}@0.5ms"]["ok"] for k in PP.PERTS)
    out = dict(name="disc_edge", z=list(map(float, z)), noslip=PP.NOSLIP, ccd=PP.CCD, valid_both_dt=bool(nom_ok), robust_pass=int(rob), robust=bool(nom_ok and rob >= 3), rows=rows)
    os.makedirs(f"{OUT}/disc_edge", exist_ok=True); json.dump(out, open(f"{OUT}/disc_edge/validation.json", "w"), indent=1, default=float); return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predict"
    if cmd == "predict": print(json.dumps({k: v for k, v in predict().items()}, indent=1, default=float))
    elif cmd == "smoke":
        dt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.001; S = PP.plant(NAME, dt); t = time.time()
        z = json.load(open(sys.argv[3]))["z"] if len(sys.argv) > 3 else np.zeros(NZE)
        rollout_edge(S, z, verbose=True, dbg=(4.4, 7.3, 7.6, 7.9, 8.2, 8.5, 8.9, 9.5, 10.4, 12.0, 14.0, 15.5)); print(f"{time.time() - t:.0f} s")
    elif cmd == "search":
        x0 = json.load(open(os.environ["H2_X0"]))["z"] if os.environ.get("H2_X0") else None
        b = search(int(sys.argv[2]), int(sys.argv[3]), workers=int(os.environ.get("H2_WORKERS", "5")), sigma=float(os.environ.get("H2_SIGMA", "0.5")), x0=x0); print("BEST", b[0], b[1])
    elif cmd == "validate":
        z = json.load(open(sys.argv[2]))["z"]; v = validate(z, workers=int(os.environ.get("H2_WORKERS", "5")))
        print(json.dumps({k: v[k] for k in ("valid_both_dt", "robust_pass", "robust")}), {k: (r["ok"], r["reasons"], r.get("slip")) for k, r in v["rows"].items()})
