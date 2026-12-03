"""CATCH (2026-11-12): the mirror of the release. A 0.145 kg ball comes to the hand (dropped from above, or tossed from 3 m); the
hand waits at the catch point with the palm facing the arrival direction and the fingers open; while the ball flies, its state is
projected (vacuum) to the catch plane every 20 ms and the hand's reference is re-aimed at the predicted point; the fingers close
when the predicted time to arrival drops below the fingers' own closing time (a state gate, not a clock). Pass: the ball is held
by palm and fingers 2 s after arrival, the body still standing. Same G1H plant, servos, lag and finger ratings as the pinch suites.
usage: catch.py run <drop|toss> <dt> [T_CLOSE] [record.npz]"""
import sys, os, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import precision_pinch as PP, world as W, shared_world as SW

OUT = f"{PP.core.RES}/unified/cycle3/catch"; os.makedirs(OUT, exist_ok=True)
G = 9.80665; BALL_R, BALL_M = 0.0365, float(os.environ.get("CATCH_BALL_M", "0.145"))
P_C = np.array([0.30, -0.25, 1.00])                 # the catch point (ball centre), in front of the right shoulder
GIVE = float(os.environ.get("CATCH_GIVE", "0"))
GIVE_AT = os.environ.get("CATCH_GIVE_AT", "close")
SEQ = os.environ.get("CATCH_SEQ", "0") == "1"   # fingers close on the state gate, the thumb waits for first ball contact then closes over SEQ_T s
SEQ_T = float(os.environ.get("CATCH_SEQ_T", "0.05"))
PRE = float(os.environ.get("CATCH_PRE", "1.0"))
FCLOSE = float(os.environ.get("CATCH_FCLOSE", "0.08"))   # s over which the fingers close from the close command (smooth ramp); 0.08 = the stored catches
SOFT = float(os.environ.get("CATCH_SOFT", "1.0"))     # arm stiffness scale from first ball contact (1 = rigid, the stored catches)
SOFT_T = float(os.environ.get("CATCH_SOFT_T", "0.15"))
FSOFT = float(os.environ.get("CATCH_FSOFT", "1.0"))    # FINGER stiffness scale from first contact (fingers are light: their PD, not inertia, sets the impact)
FSOFT_T = float(os.environ.get("CATCH_FSOFT_T", "0.03"))
TILT = float(os.environ.get("CATCH_TILT", "0"))
# GATE_DT (2026-11-17): seconds between ball-prediction / close-gate evaluations, the same at every dt. "legacy" = every 20 sim steps,
# which is 20 ms at dt 1 ms but 10 ms at 0.5 ms (the close fired up to 20 ms late at 1 ms only).
# Default 0.002 since 2026-11-17, together with the release close time CATCH_TCLOSE 0.08 (task_compiler):
# fresh seeds 44+45 paired 45/48 vs 35/48, no losses (dev seeds 37+41: 39/48 vs 28/48).
GATE_DT = os.environ.get("CATCH_GATE_DT", "0.002"); GATE_DT = None if GATE_DT in ("", "legacy") else float(GATE_DT)
THUMB_TRACK = float(os.environ.get("CATCH_THUMB_TRACK", "0"))   # m; >0: the thumb's closure follows the ball's depth (state, not clock)        # palm normal = -v_arr_hat + TILT*z (0 = against the arrival velocity, the stored catches)  # s held soft, then ramp back to full stiffness over the same time   # with SEQ: fraction of finger closure before contact (a cup, not a wall); all close on contact   # "close": give starts at the close command; "contact": at first ball-hand contact     # m of hand travel with the ball after the close command (0 = off, the stored catches)
T_LAUNCH = 2.5                                      # s: the hand has settled at the catch pose by then
LAUNCH = {"drop": dict(p0=P_C + [0, 0, 0.60], T=None), "toss": dict(p0=P_C + [3.0, 0.0, 0.20], T=0.75)}


def launch_v(mode):
    L = LAUNCH[mode]
    if L["T"] is None: return np.zeros(3)
    d = P_C - L["p0"]; T = L["T"]; return np.array([d[0]/T, d[1]/T, (d[2] + 0.5*G*T*T)/T])


def scene(mode):
    L = LAUNCH[mode]; desc = json.dumps(dict(v=1, mode=mode, p0=L["p0"].tolist(), c=PP.CONTACT, m=BALL_M), sort_keys=True)
    path = f"{W.SCENE_DIRS['G1H']}/scene_catch_{hashlib.sha256(desc.encode()).hexdigest()[:10]}{SW.tag()}.xml"
    if os.path.exists(path): return path
    spec = mujoco.MjSpec.from_file(W.BASE["G1H"]); pos = L["p0"].tolist()
    ob = spec.worldbody.add_body(name="obj", pos=pos); ob.add_freejoint(name="obj_free")
    g = ob.add_geom(name="obj_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_M, rgba=[0.95, 0.95, 0.9, 1])
    g.condim = PP.CONTACT["condim"]; g.friction = list(PP.CONTACT["friction"]); g.solref = list(PP.CONTACT["solref"]); g.solimp = list(PP.CONTACT["solimp"]); g.priority = PP.CONTACT["priority"]
    SW.add(spec, PP.TOP); tq, tv = SW.key_tail()
    for k in spec.keys:
        k.qpos = list(k.qpos) + pos + [1, 0, 0, 0] + tq
        if len(k.qvel): k.qvel = list(k.qvel) + [0.0]*6 + tv
    spec.compile(); open(path, "w").write(spec.to_xml()); return path


def plant(mode, dt):
    import branch_i as BI, throw as T
    path = scene(mode); S0 = T.setup("G1H", mjcf=path, ball=False)
    S = T.setup("G1H", mjcf=path, ball=False, start=np.array(S0["q0"]) + 1e-9*PP._cache_buster(), tag=("catch", mode, dt))
    S["m"].opt.noslip_iterations = PP.NOSLIP; S["m"].opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_NATIVECCD) | int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
    BI.apply_dt(S, dt); BI.settle(S); return S


def hand_R(v_arr):
    """Palm normal (hand y) against the arrival velocity; fingers (hand x) as upright as that allows."""
    n = -v_arr/np.linalg.norm(v_arr); z = np.array([0, 0, 1.0])
    if TILT > 0: n = n + TILT*z; n = n/np.linalg.norm(n)   # basket catch: palm tilted up so gravity holds the ball in the cup after impact
    x = z - (z @ n)*n
    if np.linalg.norm(x) < 1e-6: x = np.array([1.0, 0, 0]) - n[0]*n
    x = x/np.linalg.norm(x); return np.stack([x, n, np.cross(x, n)], 1)


def predict_cross(p, v, x_plane):
    """Vacuum flight to the vertical plane x = x_plane: the crossing point and the time to it (None if moving away)."""
    if abs(v[0]) < 1e-6: return None, None
    tf = (x_plane - p[0])/v[0]
    if tf < 0: return None, None
    return np.array([x_plane, p[1] + v[1]*tf, p[2] + v[2]*tf - 0.5*G*tf*tf]), tf


def run(mode, dt=1e-3, T_close=0.10, record=None, seed=0, verbose=True):
    from engine import precision_pinch_edge as PE
    import branch_i as BI, balance as B_
    S = plant(mode, dt); m = S["m"]; d = mujoco.MjData(m); BI.settle(S); BI._set_capacity_limits(m, S, None)
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.qpos[0] += 1e-9*(1 + seed); mujoco.mj_forward(m, d)
    jid, bid = PP._ids(m); hb = bid("right_wrist_yaw_link"); ob = bid("obj"); J = S["jarr"]; aid_of = {int(m.actuator_trnid[a][0]): a for a in range(m.nu)}
    arm_a = [aid_of[jid(n)] for n in PP.ARM]; arm_q = [int(m.jnt_qposadr[jid(n)]) for n in PP.ARM]; arm_d = [int(m.jnt_dofadr[jid(n)]) for n in PP.ARM]
    fa = [aid_of[jid(n)] for n in PP.FJ]; fq = [int(m.jnt_qposadr[jid(n)]) for n in PP.FJ]
    oq = int(m.jnt_qposadr[jid("obj_free")]); od = int(m.jnt_dofadr[jid("obj_free")])
    ctl = PP.core.landing_controller(S, "G1H")[0]; ctl.p["mode"] = "stand"; ctl.t_touch = -1e9; q_st = np.array(S["q_settled"]); ctl.q_stand = q_st.copy(); ctl.q_land = q_st.copy(); ctl._kc = None
    ctl.p["k_cp"] = 0.25; ctl.p["k_trunk"] = 0.5
    fp = B_.foot_points(S); d_st = mujoco.MjData(m); d_st.qpos[:] = q_st; mujoco.mj_forward(m, d_st)
    ctl.cp_offset = d_st.subtree_com[0][:2] - 0.5*(B_.foot_xy(d_st, fp[0]) + B_.foot_xy(d_st, fp[1]))
    ieff = np.array([1.0/float(S["Minv_key"][dof, dof]) for dof in J["dof"]]); arm_set = set(arm_a)
    for i, a in enumerate(J["aid"]):
        om = PP.OMEGA_ARM if int(a) in arm_set else ctl.p["stiff"]; kp = om*om*ieff[i]; BI._as_servo(m, int(a), kp, 2.0*np.sqrt(kp*ieff[i]), float(J["tau"][i]))
    Mf = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, Mf, d.qM)
    for n, a in zip(PP.FJ, fa):
        j = jid(n); dof = int(m.jnt_dofadr[j]); I = float(Mf[dof, dof]); BI._as_servo(m, a, PP.FINGER_KP, 2*np.sqrt(PP.FINGER_KP*I), float(m.jnt_actfrcrange[j][1]))
    for (a_, dof, qad, tau, kp, kd) in S["held"]:
        if a_ not in fa: d.ctrl[a_] = S["q_settled"][qad]
    lo = np.array([m.jnt_range[jid(n)][0] + 0.01 for n in PP.ARM]); hi = np.array([m.jnt_range[jid(n)][1] - 0.01 for n in PP.ARM])
    rng_ = {n: m.jnt_range[jid(n)] for n in PP.FJ}
    q_open = {n: (rng_[n][0] if ("index" in n or "middle" in n) else (0.0 if n.endswith("thumb_2_joint") else (0.3 if n.endswith("thumb_1_joint") else 0.0))) for n in PP.FJ}
    q_closed = {n: (rng_[n][1] if ("index" in n or "middle" in n) else (rng_[n][0] if (n.endswith("thumb_2_joint") or n.endswith("thumb_1_joint")) else 0.0)) for n in PP.FJ}
    vo = np.array([q_open[n] for n in PP.FJ]); vc = np.array([q_closed[n] for n in PP.FJ])
    thumb_mask = np.array(["thumb" in n for n in PP.FJ])
    # the catch pose: ball centre at hand (0.115, 0.024 + r, 0), palm against the planned arrival velocity
    L = dict(LAUNCH[mode]); P_C = globals()["P_C"].copy(); c_h = np.array([0.115, 0.024 + BALL_R, 0.0])
    # the catch pose comes from reach, as the grasp poses do: the palm must face the arrival direction; the roll of the hand about
    # that normal and the catch point (a small box about the default) are scanned, and the launch is defined relative to the chosen point
    def arrival(Pc):
        p0 = Pc + (LAUNCH[mode]["p0"] - globals()["P_C"]); T_fl = L["T"] if L["T"] else np.sqrt(2*(p0[2] - Pc[2])/G)
        v0 = np.zeros(3) if L["T"] is None else np.array([(Pc[0] - p0[0])/T_fl, (Pc[1] - p0[1])/T_fl, ((Pc[2] - p0[2]) + 0.5*G*T_fl*T_fl)/T_fl])
        return p0, v0, T_fl, v0 + np.array([0, 0, -G*T_fl])
    best = None
    grid = [P_C] if mode == "drop" else [P_C + [dx, dy, dz] for dx in (-0.05, 0.0, 0.05) for dy in (-0.05, 0.0, 0.05) for dz in (-0.1, 0.0, 0.1)]
    rolls = [0.0] if mode == "drop" else np.linspace(-np.pi, np.pi, 12, endpoint=False)
    for Pc in grid:
        p0_, v0_, T_fl_, v_arr_ = arrival(Pc); R0 = hand_R(v_arr_); n = R0[:, 1]
        for th in rolls:
            K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]]); Rr = np.eye(3) + np.sin(th)*K + (1 - np.cos(th))*K @ K; R_ = Rr @ R0
            e_p, e_r, qa, _ = PE.ik_multi(S, R_, c_h, q_open, Pc, n=6, seed=seed); sc = e_p + 0.05*e_r
            if best is None or sc < best[0]: best = (sc, Pc, R_, qa, e_p, e_r, p0_, v0_, T_fl_, v_arr_, th)
    _, P_C, R, q_catch, e_p, e_r, p0, v0, T_fl, v_arr, roll = best; L["p0"] = p0
    if verbose: print(f"catch pose: point {np.round(P_C, 3).tolist()} roll {np.degrees(roll):.0f} deg, arrival v {np.round(v_arr, 2).tolist()} ({np.linalg.norm(v_arr):.1f} m/s), reach {1000*e_p:.1f} mm / {e_r:.3f}", flush=True)
    if e_p > 0.01: return dict(ok=False, held=False, fail="catch pose out of reach", reasons=["catch pose out of reach"], reach_mm=1000*e_p, contacts_end={}, events=[], ball_end=None, upright_min=1.0)
    def ik(p_t, R_t, seed_q):
        dk = mujoco.MjData(m); dk.qpos[:] = d.qpos; dk.qpos[arm_q] = seed_q
        for n_, qa_ in zip(PP.FJ, fq): dk.qpos[qa_] = vo[PP.FJ.index(n_)]
        PP.arm_ik(m, dk, arm_q, arm_d, lo, hi, hb, c_h, p_t, R_t, iters=200); return dk.qpos[arm_q].copy()
    smooth = lambda x: (lambda y: y*y*(3 - 2*y))(float(np.clip(x, 0, 1)))
    alpha = dt/(PP.LAG + dt); tgt_f = None; tg = np.array(d.ctrl); fz_prev = 1e3; q_arm0 = d.qpos[arm_q].copy(); q_arm_t = q_catch.copy(); qf0 = d.qpos[fq].copy()
    g0_arm = m.actuator_gainprm[arm_a].copy(); b0_arm = m.actuator_biasprm[arm_a].copy(); g0_f = m.actuator_gainprm[fa].copy(); b0_f = m.actuator_biasprm[fa].copy()
    t = 0.0; s = 0; launched = False; closing = None; t_arrive = None; p_pred = P_C.copy(); pred_log = []; rec = []; fail = None; z_floor_hit = False
    hand_bodies = {b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("right_hand") or b == hb}
    og = {g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == ob}; fl = S["floor"]; tb = bid("torso_link"); upright_min = 1.0
    def contacts():
        hl = {}
        for ci in range(d.ncon):
            c = d.contact[ci]
            if c.geom1 in og or c.geom2 in og:
                oth = c.geom2 if c.geom1 in og else c.geom1
                if int(m.geom_bodyid[oth]) in hand_bodies:
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); lk = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[oth])).replace("right_hand_", ""); hl[lk] = round(hl.get(lk, 0.0) + float(fv[0]), 1)
        return hl
    q_via = None
    if SW.WORLD is not None:     # lift the hand straight up from where it starts (the settled hand is already over the table edge), keeping its orientation
        R_h0 = d.xmat[hb].reshape(3, 3).copy(); p_h0 = d.xpos[hb] + R_h0 @ c_h
        q_via = ik(p_h0 + np.array([-0.03, 0.0, 0.22]), R_h0, q_arm0)
    T_end = T_LAUNCH + T_fl + 2.5; last_ik = -1.0; last_gate = -1.0; events = []; aud = SW.Audit(m); swg = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("sw_")}; on_table = False
    while t < T_end:
        if not launched:                                          # the ball waits at the launch point (held still), then flies
            d.qpos[oq:oq + 3] = L["p0"]; d.qvel[od:od + 6] = 0.0
            if t >= T_LAUNCH: d.qvel[od:od + 3] = v0; launched = True; t_launch = t; events.append(dict(event="launch", t=round(t, 3)))
        bp = d.qpos[oq:oq + 3].copy(); bv = d.qvel[od:od + 3].copy()
        gate_now = (s % 20 == 0) if GATE_DT is None else (t - last_gate >= GATE_DT - 1e-9)
        if launched and closing is None and gate_now:
            last_gate = t
            P, tf = predict_cross(bp, bv, P_C[0]) if mode == "toss" else (np.array([bp[0], bp[1], P_C[2]]), (np.sqrt(max(bv[2]**2 + 2*G*(bp[2] - P_C[2]), 0)) + bv[2])/G)
            if P is not None:
                p_pred = P_C + np.clip(P - P_C, -0.10, 0.10); pred_log.append(dict(t=round(t, 3), tf=round(float(tf), 3), p=np.round(P, 3).tolist()))
                if tf <= T_close: closing = t; events.append(dict(event="close", t=round(t, 3), time_to_arrival=round(float(tf), 3), pred=np.round(P, 3).tolist()))
        # arm: blend to the catch pose over 1.5 s, then hold; re-aim at the predicted point every 20 ms while the ball flies
        if t < 1.5:
            if q_via is None: qa_cmd = q_arm0 + smooth(t/1.5)*(q_catch - q_arm0)
            elif t < 0.6: qa_cmd = q_arm0 + smooth(t/0.6)*(q_via - q_arm0)          # shared world: lift the hand first,
            else: qa_cmd = q_via + smooth((t - 0.6)/0.9)*(q_catch - q_via)         # then to the catch pose (the direct blend swept it through the top)
        else:
            if t - last_ik >= 0.02 and closing is None: q_arm_t = ik(p_pred, R, q_arm_t); last_ik = t
            elif GIVE > 0 and GIVE_AT == "contact" and t_arrive is not None and t - last_ik >= 0.02 and t - t_arrive <= 0.20:
                # give from first contact (2026-11-16): close-command give retreated ~60% before the ball arrived (10/12 -> 6/12, 4/12)
                u_ = v_arr/np.linalg.norm(v_arr); q_arm_t = ik(p_pred + GIVE*smooth((t - t_arrive)/0.10)*u_, R, q_arm_t); last_ik = t
            elif GIVE > 0 and GIVE_AT == "close" and closing is not None and t - last_ik >= 0.02 and t - closing <= 0.25:
                # GIVE (2026-11-16, B2): the hand moves with the ball from the close command, GIVE metres along the arrival direction
                # over 0.15 s (a catcher's give). Palm-first at a late close bounced off the rigid palm at 300-430 N (sweep tc05).
                u_ = v_arr/np.linalg.norm(v_arr); q_arm_t = ik(p_pred + GIVE*smooth((t - closing)/0.15)*u_, R, q_arm_t); last_ik = t
            qa_cmd = q_arm_t
        qf_goal = vo if closing is None else vo + smooth((t - closing)/FCLOSE)*(vc - vo)
        if SEQ and closing is not None:
            # thumb seals over the ball after it lands in the finger cup (T_close sweep: closed thumb in the path rebounds at 220-440 N)
            w_th = 0.0 if t_arrive is None else smooth((t - t_arrive)/SEQ_T)
            qf_goal = np.where(thumb_mask, vo + w_th*(vc - vo), qf_goal)
            if PRE < 1.0:
                # fully closed fingers before contact are a wall (T_close 0.20: index/middle rebounds 110-390 N); hold a PRE cup, close on contact
                w_f = PRE*smooth((t - closing)/FCLOSE) + (1.0 - PRE)*w_th
                qf_goal = np.where(thumb_mask, qf_goal, vo + w_f*(vc - vo))
        if THUMB_TRACK > 0 and closing is not None:
            # B2 targeted fix (2026-11-16, miss classification: 3/3 misses = the closing thumb strikes the ball 38-44 mm short of its seat
            # and knocks it out): the thumb closes as a function of the ball's measured depth along the palm normal, reaching full
            # closure only when the ball is at the seat. Index and middle keep the state-gated schedule (palm-first hits held 14/14).
            Rh = d.xmat[hb].reshape(3, 3); off_n = float((Rh.T @ (d.qpos[oq:oq + 3] - d.xpos[hb]) - c_h)[1])
            w_th = 1.0 if t_arrive is not None else float(np.clip(1.0 - off_n/THUMB_TRACK, 0.0, 1.0))
            qf_goal = np.where(thumb_mask, vo + w_th*(vc - vo), qf_goal)
        k_c = int(round(t/0.002, 6))
        if k_c != ctl._kc: ctl._kc = k_c; tg = ctl.targets(k_c*0.002, d, fz_prev > 1.0)
        if q_via is None: tg[arm_a] = qa_cmd; tg[fa] = qf0 + smooth(t/1.0)*(qf_goal - qf0) if t < 1.0 else qf_goal
        else: tg[arm_a] = qa_cmd; tg[fa] = qf0 + smooth((t - 0.6)/0.8)*(qf_goal - qf0) if t < 1.4 else qf_goal    # shared world: fingers open only once the hand is lifted (opening them on the table drove the index into the top, bench mix5)
        for (a_, dof, qad, tau, kp, kd) in S["held"]:
            if a_ not in fa: tg[a_] = S["q_settled"][qad]
        tgt_f = tg.copy() if tgt_f is None else tgt_f; tgt_f += alpha*(tg - tgt_f); d.ctrl[:] = tgt_f
        if SOFT < 1.0 and t_arrive is not None:
            # impedance give (B2): the closing hand is rigid at 5 m/s and the ball rebounds; the arm yields from contact instead of
            # being moved kinematically (CATCH_GIVE, rejected: it retreated before the ball arrived)
            sc_ = SOFT + (1.0 - SOFT)*smooth((t - t_arrive - SOFT_T)/SOFT_T)
            m.actuator_gainprm[arm_a, 0] = g0_arm[:, 0]*sc_; m.actuator_biasprm[arm_a, 1] = b0_arm[:, 1]*sc_; m.actuator_biasprm[arm_a, 2] = b0_arm[:, 2]*sc_
        if FSOFT < 1.0 and t_arrive is not None:
            fs_ = FSOFT + (1.0 - FSOFT)*smooth((t - t_arrive - FSOFT_T)/FSOFT_T)
            m.actuator_gainprm[fa, 0] = g0_f[:, 0]*fs_; m.actuator_biasprm[fa, 1] = b0_f[:, 1]*fs_; m.actuator_biasprm[fa, 2] = b0_f[:, 2]*fs_
        BI.backemf_brake(m, d, S); mujoco.mj_step(m, d); t += dt; s += 1
        if launched and t_arrive is None and contacts(): t_arrive = t; events.append(dict(event="arrive", t=round(t, 3), contacts=contacts(), ball=np.round(d.qpos[oq:oq + 3], 3).tolist(), v=round(float(np.linalg.norm(d.qvel[od:od + 3])), 2),
                                                                     ball_h=np.round(d.xmat[hb].reshape(3, 3).T @ (d.qpos[oq:oq + 3] - d.xpos[hb]) - c_h, 4).tolist(),
                                                                     v_h=np.round(d.xmat[hb].reshape(3, 3).T @ d.qvel[od:od + 3], 3).tolist(),
                                                                     fing=np.round(d.qpos[fq], 3).tolist()))
        if s % 5 == 0:
            fz = 0.0
            for ci in range(d.ncon):
                c = d.contact[ci]
                if fl in (c.geom1, c.geom2):
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]
                    if (c.geom1 in og or c.geom2 in og): z_floor_hit = True
                elif launched and swg and ((c.geom1 in og and c.geom2 in swg) or (c.geom2 in og and c.geom1 in swg)): on_table = True
            aud.step(m, d)
            fz_prev = fz; upright_min = min(upright_min, float(d.xmat[tb][8]))
        if record is not None and s % 10 == 0: rec.append(d.qpos.copy())
        if z_floor_hit: fail = "ball on the floor"; break
        if on_table:
            fail = "ball on the table"
            if os.environ.get("CATCH_DIAG"): print("CATCH_DIAG on_table t", round(t, 3), "ball", np.round(d.qpos[oq:oq + 3], 3).tolist(), "v", np.round(d.qvel[od:od + 3], 2).tolist(), "hand_c", np.round(d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ c_h, 3).tolist(), "P_C", np.round(P_C, 3).tolist(), "p_pred", np.round(p_pred, 3).tolist(), "events", events, flush=True)
            break
    m.actuator_gainprm[arm_a] = g0_arm; m.actuator_biasprm[arm_a] = b0_arm; m.actuator_gainprm[fa] = g0_f; m.actuator_biasprm[fa] = b0_f    # restore (the model is cached across runs)
    hl = contacts(); held = bool(hl) and fail is None and float(np.linalg.norm(d.qpos[oq:oq + 3] - (d.xpos[hb] + d.xmat[hb].reshape(3, 3) @ c_h))) < 0.08
    wr = aud.report(m, d)
    res = dict(world=wr, mode=mode, dt=dt, T_close=T_close, ok=bool(held and upright_min > 0.85 and not (wr and wr["reasons"])), held=held, fail=fail, contacts_end=hl, events=events, pred=pred_log[-6:], upright_min=round(upright_min, 3), catch_point=np.round(P_C, 3).tolist(), roll_deg=round(float(np.degrees(roll)), 1), reach_mm=round(1000*e_p, 1),
               arrival_speed=round(float(np.linalg.norm(v_arr)), 2), t_close=closing, t_arrive=t_arrive, ball_end=np.round(d.qpos[oq:oq + 3], 3).tolist())
    if wr and wr["reasons"] and res["fail"] is None: res["fail"] = "+".join(wr["reasons"])
    if record is not None: np.savez_compressed(record, qpos=np.array(rec), dt=dt*10, mode=mode); mujoco.mj_saveModel(m, record[:-4] + ".mjb", None); res["record"] = record
    return res


if __name__ == "__main__":
    mode, dt = sys.argv[2], float(sys.argv[3]); T_close = float(sys.argv[4]) if len(sys.argv) > 4 else 0.10; rec = sys.argv[5] if len(sys.argv) > 5 else None
    r = run(mode, dt, T_close, rec); print("CATCH", json.dumps(r, default=float), flush=True); json.dump(r, open(f"{OUT}/{mode}_{dt:g}_T{T_close:g}.json", "w"), default=float)
