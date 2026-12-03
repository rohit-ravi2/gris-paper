"""STATE-TRIGGERED RELEASE for the M2 throw-at-target solutions (2026-11-12).

The stored throws (results/movements/M2_throw_target, 2026-10-18) are open-loop torque knots with a TIME-indexed release: the weld
is switched off at a searched step. Their own report names the strongest next test and leaves it unrun: release when the ballistic
prediction of the held ball's current state crosses the target. Here the same knots, the same plant, the same gates, with the
release decided by the ball's state: at every step inside a window about the stored release time the welded ball's position and
velocity are projected to the floor in vacuum; the weld opens at the first step where the predicted landing has crossed the target
along the bearing (short -> long), or where the predicted error, already inside the circle, starts to grow. Nothing else changes.
Also records the predicted-landing error over the window (the release window the open-loop timing had to hit).
usage: throw_release.py run <ledger.json> [n_draws] | all [n_draws]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
from engine import throw_target as TT
import throw as T, branch_i as BI
from validity import TrajectoryValidityReport

OUT = f"{TT.core.RES}/unified/cycle3/throw"; os.makedirs(OUT, exist_ok=True)
G, BALL_R, FT, SLIP_MAX, SELF_F = TT.G, TT.BALL_R, TT.FT, TT.SLIP_MAX, TT.SELF_F
# REALISM switches (2026-11-13, "why does the throw look too accurate"): sensor noise on the ball state the gate reads, a release lag
# between the decision and the fingers letting go, and air drag in the flight. All off by default (the stored results).
REAL = dict(noise=os.environ.get("REAL_NOISE", "0") == "1", sp=float(os.environ.get("REAL_SP", "0.005")), sv=float(os.environ.get("REAL_SV", "0.10")),
            lag=float(os.environ.get("REAL_LAG", "0")), rho=float(os.environ.get("REAL_RHO", "0")))
WIN = (0.080, 0.080)          # s before / after the stored release time in which the state trigger may fire
NEAR = 1.0                    # m: a predicted-error minimum counts only inside twice the target circle (the wind-up sweeps far minima)
LEDGERS = ["r1_robust/d5_straight_s13", "r1_robust/d5_left20_s11", "r2/d10_straight_soft_error_s26", "r2/d10_straight_plain_error_s24",
           "r2/d10_left20_soft_error_s22", "r2/d15_straight_soft_error_s50", "r2/d15_left20_soft_error_s58"]


def predict_cross(p, v, tgt3, u):
    """Vacuum flight from (p, v) to the vertical plane through tgt3 perpendicular to the bearing u: the crossing point (None if the
    ball never reaches the plane)."""
    s_ = float((tgt3[:2] - p[:2]) @ u); vu = float(v[:2] @ u)
    if vu <= 1e-6 or s_ < 0: return None
    tf = s_/vu; return np.array([p[0] + v[0]*tf, p[1] + v[1]*tf, p[2] + v[2]*tf - 0.5*G*tf*tf])


def predict_land(p, v):
    """Vacuum flight of the ball from (p, v) to z = BALL_R; the landing xy (None if it never comes down to the floor height)."""
    h = p[2] - BALL_R; a = -0.5*G; b = v[2]; c = h; disc = b*b - 4*a*c
    if disc < 0: return None
    tf = (-b - np.sqrt(disc))/(2*a)
    if tf <= 0: return None
    return p[:2] + v[:2]*tf


CMD_SMOOTH = float(os.environ.get("CMD_SMOOTH", "0"))     # rad/s; 0 = off

def rollout(x, S, C, ctrl_fn=None, mode="state", record=False, win=WIN):
    """throw_target.rollout with the release decided by MODE: 'time' = the stored step; 'state' = ballistic prediction of the welded
    ball crosses the target. Everything else (gates, follow-through, twin flight, energy accounting) is the original's."""
    m = S["m"]; d = mujoco.MjData(m); BI._set_capacity_limits(m, S, None); m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; d.eq_active[S["ball_eq"]] = 1; mujoco.mj_forward(m, d)
    E0 = float(d.energy[0] + d.energy[1]); start_qdot = float(np.max(np.abs(d.qvel[6:S["ball_dadr"]])))
    nT = len(S["types"]); kn = np.asarray(x[:-1]).reshape(nT, -1); NKl = kn.shape[1]
    t_rel0 = T.release_time(x[-1], T.HOR); dt = m.opt.timestep; nrel0 = int(round(t_rel0/dt)); nft = int(round(FT/dt))
    s_lo, s_hi = nrel0 - int(round(win[0]/dt)), nrel0 + int(round(win[1]/dt))
    tgt = np.asarray(C.xy, float); u = tgt - np.asarray(C.c, float); u = u/np.linalg.norm(u)
    z_t = getattr(C, "z_t", None); tgt3 = None if z_t is None else np.array([tgt[0], tgt[1], z_t])        # a target in the air: the miss is measured in its vertical plane
    predict = (lambda bp, bv: predict_land(bp, bv)) if z_t is None else (lambda bp, bv: predict_cross(bp, bv, tgt3, u))
    tgt_ref = tgt if z_t is None else tgt3
    J = S["jarr"]; tau_v = J["tau"]; om_v = J["om"]
    for t, (jid, dof, qad, tau, om, sgn, aid) in zip(S["types"], (S["tmap"][t][0] for t in S["types"])):
        m.actuator_ctrlrange[aid][:] = [-tau, tau]; m.actuator_forcerange[aid][:] = [-tau, tau]; m.jnt_actfrcrange[jid][:] = [-tau, tau]
    a_hold = np.array([S["a_hold"][t] for t in S["types"]]); act = a_hold.copy(); _cs = [None]
    alpha = 1.0 - np.exp(-dt/S["lag"]); knot_dt = T.HOR/NKl
    for (a_, dof, qad, tau, kp, kd) in S["held"]: d.ctrl[a_] = S["q_settled"][qad]
    fl = S["floor"]; feet = S["feet"]; vel6 = np.zeros(6); z0 = float(d.subtree_com[0][2])
    fsite = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n) for n in ("left_foot", "right_foot")]; f0 = [d.site_xpos[s][:2].copy() for s in fsite]; slip = 0.0
    W_act = W_con = W_pas = 0.0; work = np.zeros(nT); nonfoot = stance_lost = False; peak_grf = 0.0; run_unl = [0.0, 0.0]; n_unl = 0
    overspeed = 0.0; self_peak = 0.0; over_j = np.zeros(nT); rel = None; qs = []; tqs = []; flb = []; pred = []; nrel = None; prev_L = None; seen_dec = False; trig = None; s_dec = None; rng_r = np.random.default_rng(int(os.environ.get("REAL_SEED", "0")) + (0 if not S.get("pert") else int(S["pert"]["seed"])))
    from engine import shared_world as SW
    aud = SW.Audit(m, S["robot_bodies"]) if SW.WORLD is not None else None
    s = 0
    GR = TT.GRIP; g_fs = float((S.get("pert_draw") or {}).get("friction_scale", 1.0)); G_HOLD, G_MU = TT.GRIP_HOLD*g_fs, TT.GRIP_MU*g_fs    # grip varies with the friction draw
    g_held = True; f_ball = np.zeros(3); n_hand = None; grip = dict(peak_hold=0.0, early=False, t_cmd=None, t_leave=None); gvec = np.array([0, 0, -G])
    hb = int(m.site_bodyid[S["site"]]); bd = S["ball_dadr"]; ext = int(round(0.15/dt)) if GR else 0
    def _leave(tt_):
        d.eq_active[S["ball_eq"]] = 0; grip["t_leave"] = tt_
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, S["site"], vel6, 0)
        return dict(t=tt_, palm_v=vel6[3:6].tolist(), ball_p=d.qpos[S["ball_qadr"]:S["ball_qadr"] + 3].tolist(), ball_v=d.qvel[bd:bd + 3].tolist(), palm_p=d.site_xpos[S["site"]].tolist())
    while True:
        tt = s*dt; k = min(int(tt/knot_dt + 1e-9), NKl - 1); k2 = min(k + 1, NKl - 1)
        f = min(1.0, (tt - k*knot_dt)/knot_dt) if k < NKl - 1 else 0.0
        cmd = a_hold + kn[:, k] + (kn[:, k2] - kn[:, k])*f
        if ctrl_fn is not None: cmd = cmd + ctrl_fn(min(tt, T.HOR), d, S)
        if CMD_SMOOTH > 0:      # command layer (2026-11-13): critically damped second-order filter between planner and actuator (off by default)
            if _cs[0] is None: _cs[0] = [cmd.copy(), np.zeros_like(cmd)]
            _a = CMD_SMOOTH*CMD_SMOOTH*(cmd - _cs[0][0]) - 2.0*CMD_SMOOTH*_cs[0][1]; _cs[0][1] = _cs[0][1] + dt*_a; _cs[0][0] = _cs[0][0] + dt*_cs[0][1]; cmd = _cs[0][0].copy()
        act += alpha*(cmd - act)
        w = d.qvel[J["dof"]]; frac = np.maximum(0.0, 1.0 - np.abs(w)/om_v)
        hi = np.where(w > 0, tau_v*frac, tau_v); lo = np.where(w < 0, tau_v*frac, tau_v)
        tq = np.clip(act*tau_v, -lo, hi); rw = np.abs(w)/om_v; overspeed = max(overspeed, float(np.max(rw))); over_j = np.maximum(over_j, rw)
        d.ctrl[J["aid"]] = tq; BI.backemf_brake(m, d, S)
        if GR and g_held and nrel is None and s > 5:                # holding: palm (unilateral, +y of the hand) + finger grip GRIP_HOLD
            R = d.xmat[hb].reshape(3, 3); nw = R[:, 1]; fn = float(f_ball @ nw); ft = float(np.linalg.norm(f_ball - fn*nw))
            grip["peak_hold"] = max(grip["peak_hold"], max(-fn, ft - G_MU*max(fn, 0.0)))     # what the fingers must supply
            if not (fn >= -G_HOLD and ft <= G_MU*max(fn, 0.0) + G_HOLD):        # the grip cannot hold: the ball leaves now
                grip["early"] = True; grip["t_cmd"] = tt; nrel = s; g_held = False; rel = _leave(tt); rel["trigger"] = "grip_slip"; rel["pred_err"] = None
        if nrel is None:
            bp = d.qpos[S["ball_qadr"]:S["ball_qadr"] + 3].copy(); bv = d.qvel[S["ball_dadr"]:S["ball_dadr"] + 3].copy()
            if REAL["noise"] and mode == "state":        # the ball's state as a sensor sees it, not as the simulator knows it
                bp = bp + REAL["sp"]*rng_r.standard_normal(3); bv = bv + REAL["sv"]*rng_r.standard_normal(3)
            fire = False
            if s_lo <= s <= s_hi:
                L = predict(bp, bv); e = None if L is None else float(np.linalg.norm(L - tgt_ref)); along = None if L is None else float((L[:2] - tgt) @ u)
                pred.append(dict(t=round(tt, 4), err=e, along=along))
                if mode == "time": fire = (s == nrel0)
                elif mode == "state":
                    # release at the minimum of the predicted landing error: E . dE/dt >= 0 (backward difference) once E has been shrinking
                    if L is not None and prev_L is not None:
                        E = L - tgt_ref; dE = L - prev_L
                        if seen_dec and float(E @ dE) >= 0.0 and float(np.linalg.norm(E)) <= NEAR: fire = True; trig = "min"   # a minimum NEAR the target (the wind-up has its own far minima)
                        if float(E @ dE) < 0.0: seen_dec = True
                    if not fire and s == s_hi: fire = True; trig = "window_end"
                    prev_L = L
                elif s == s_hi: fire = True; trig = "trace_end"
            elif mode == "time" and s == nrel0: fire = True
            if REAL["lag"] > 0:                                     # the decision is made once; the fingers let go only after the release lag
                if fire and s_dec is None: s_dec = s
                fire = s_dec is not None and s >= s_dec + int(round(REAL["lag"]/dt))
            if fire and GR:                                         # fingers start opening; the palm/grip contact decides when the ball leaves
                nrel = s; grip["t_cmd"] = tt; trig_cmd = (trig if mode == "state" else "time"); fire = False
            if fire:
                nrel = s; d.eq_active[S["ball_eq"]] = 0
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, S["site"], vel6, 0); vp = vel6[3:6].copy()
                rel = dict(t=tt, palm_v=vp.tolist(), ball_p=bp.tolist(), ball_v=bv.tolist(), palm_p=d.site_xpos[S["site"]].tolist(), trigger=(trig if mode == "state" else "time"),
                           pred_err=(None if not pred else pred[-1]["err"]))
        if GR and g_held and nrel is not None and grip["t_cmd"] is not None:
            R = d.xmat[hb].reshape(3, 3); nw = R[:, 1]; fn = float(f_ball @ nw); ft = float(np.linalg.norm(f_ball - fn*nw))
            cap = G_HOLD*max(0.0, 1.0 - (tt - grip["t_cmd"])/TT.GRIP_OPEN)
            if not (fn >= -cap and ft <= G_MU*max(fn, 0.0) + cap):
                g_held = False; rel = _leave(tt); rel["trigger"] = trig_cmd; rel["pred_err"] = (None if not pred else pred[-1]["err"])
        qv0 = d.qvel.copy(); mujoco.mj_step(m, d); qm = 0.5*(qv0 + d.qvel)
        if GR and g_held: f_ball = TT.BALL_M*((d.qvel[bd:bd + 3] - qv0[bd:bd + 3])/dt - gvec)
        W_act += float(np.dot(d.actuator_force, qm[S["act_dof"]]))*dt
        W_con += float(np.dot(d.qfrc_constraint, qm))*dt; W_pas += float(np.dot(d.qfrc_passive, qm))*dt + float(np.dot(d.qfrc_applied, qm))*dt
        pw = tq*d.qvel[J["dof"]]; work += np.where(pw > 0, pw, 0.0)*dt
        ff = [0.0, 0.0]; fz = 0.0
        for ci in range(d.ncon):
            c = d.contact[ci]
            if fl not in (c.geom1, c.geom2):
                if TT.SELF_GATE and c.geom1 in S["robot_geoms"] and c.geom2 in S["robot_geoms"]:
                    fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv); self_peak = max(self_peak, float(fv[0]))
                continue
            o = c.geom2 if c.geom1 == fl else c.geom1
            fv = np.zeros(6); mujoco.mj_contactForce(m, d, ci, fv)
            if o in feet[0]: ff[0] += fv[0]; fz += fv[0]
            elif o in feet[1]: ff[1] += fv[0]; fz += fv[0]
            elif o in S["robot_geoms"]: nonfoot = True
        for i_f in (0, 1):
            if s > 5 and ff[i_f] < 1.0: run_unl[i_f] += dt
            if run_unl[i_f] >= BI.FLIGHT_CONFIRM - 1e-12: stance_lost = True
        if s > 5 and min(ff) < 1.0: n_unl += 1
        if aud is not None and s % 5 == 0: aud.step(m, d)
        for i_f in (0, 1): slip = max(slip, float(np.linalg.norm(d.site_xpos[fsite[i_f]][:2] - f0[i_f])))
        peak_grf = max(peak_grf, fz)
        if record: qs.append(d.qpos.copy()); tqs.append(tq.copy()); flb.append(np.asarray(ff)/(S["M"]*G))
        s += 1
        if nrel is not None:
            if not GR and s >= nrel + nft: break
            if GR and ((not g_held and s >= int(round(grip["t_leave"]/dt)) + nft) or (g_held and s >= nrel + nft + ext)): break
        if s > s_hi + nft + 5 + ext: break
    nst = s
    E1 = float(d.energy[0] + d.energy[1]); resid = (E1 - E0) - W_act; closure = resid - W_con - W_pas
    fell = float(d.subtree_com[0][2]) < z0 - 0.25
    bq = d.qpos[S["ball_qadr"]:S["ball_qadr"] + 7].copy(); bv = d.qvel[S["ball_dadr"]:S["ball_dadr"] + 6].copy()
    sep = float(np.linalg.norm(bq[:3] - d.site_xpos[S["site"]]))
    tm = C.twin(dt) if hasattr(C, "twin") else TT.twin_model(dt, density=REAL["rho"], viscosity=(1.8e-5 if REAL["rho"] > 0 else 0.0)); td = mujoco.MjData(tm); tq0 = mujoco.mj_name2id(tm, mujoco.mjtObj.mjOBJ_JOINT, "ball_free"); tq0 = 0 if tq0 < 0 else int(tm.jnt_qposadr[tq0])
    tdof0 = 0 if tq0 == 0 else int(tm.jnt_dofadr[mujoco.mj_name2id(tm, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")])
    if hasattr(C, "settled"): rq, rv = C.settled(dt); td.qpos[7:] = rq; td.qvel[6:] = rv
    td.qpos[tq0:tq0 + 7] = bq; td.qvel[tdof0:tdof0 + 6] = bv; mujoco.mj_forward(tm, td); tball = int(tm.geom_bodyid[mujoco.mj_name2id(tm, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")]) if mujoco.mj_name2id(tm, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom") >= 0 else 1
    land = None; traj = [bq[:3].copy()] if record else None; ntw = int(4.0/dt)
    already = d.ncon > 0 and any(S["ball_body"] in (int(m.geom_bodyid[d.contact[i].geom1]), int(m.geom_bodyid[d.contact[i].geom2])) for i in range(d.ncon))
    if already: land = bq[:3].copy()
    else:
        for i in range(ntw):
            mujoco.mj_step(tm, td)
            if record and i % 10 == 0: traj.append(td.qpos[tq0:tq0 + 3].copy())
            if any(tball in (int(tm.geom_bodyid[td.contact[j].geom1]), int(tm.geom_bodyid[td.contact[j].geom2])) for j in range(td.ncon)): land = td.qpos[tq0:tq0 + 3].copy(); break
    after = None
    if hasattr(C, "twin") and land is not None:          # the target is a thing: run the twin on and record what the hit did to it
        for i in range(int(2.0/dt)): mujoco.mj_step(tm, td)
        after = C.after(tm, td)
    rep = TrajectoryValidityReport(start_qdot_max=start_qdot, energy_residual=resid, energy_tol=max(1.0, 0.02*abs(W_act)), actuator_work=W_act, contact_energy=0.0,
                                   ke_takeoff=0.0, nonfoot_contact=nonfoot, took_off=True, peak_grf_bw=peak_grf/(S["M"]*G), energy_closure=closure,
                                   closure_tol=max(5.0, 0.02*(abs(W_act) + abs(W_con)))).evaluate()
    reasons = list(rep.reasons) + (["STANCE_LOST"] if stance_lost else []) + (["FELL"] if fell else []) + (["OVERSPEED"] if overspeed > T.OVERSPEED_TOL else []) + (["SLIP"] if slip > SLIP_MAX else []) + ([] if land is not None else ["NO_LANDING"]) + (["SELF_CONTACT"] if self_peak > SELF_F else [])
    viol = 0.0
    if "SELF_CONTACT" in reasons: viol += 5.0 + 0.01*self_peak
    if "STANCE_LOST" in reasons: viol += 1.0 + 100.0*n_unl/max(nst, 1)
    if "NONFOOT_CONTACT" in reasons: viol += 5.0
    if "FELL" in reasons: viol += 5.0
    if "ENERGY_CLOSURE" in reasons or "ENERGY_ACCOUNTING_VIOLATION" in reasons: viol += 2.0
    if "OVERSPEED" in reasons: viol += 1.0 + 10.0*max(0.0, overspeed - T.OVERSPEED_TOL)
    if "SLIP" in reasons: viol += 1.0 + 50.0*(slip - SLIP_MAX)
    if "NO_LANDING" in reasons: viol += 10.0
    if "START_NOT_AT_REST" in reasons: viol += 1.0
    bvr = np.array(rel["ball_v"]) if rel else np.zeros(3); spd = float(np.linalg.norm(bvr))
    out = dict(valid=not reasons, reasons=reasons, violation=float(viol), land=(None if land is None else land.tolist()), release=rel, speed=spd,
               elev=float(np.degrees(np.arctan2(bvr[2], np.hypot(bvr[0], bvr[1])))), az=float(np.degrees(np.arctan2(bvr[1], bvr[0]))),
               t_rel=(None if rel is None else rel["t"]), t_rel_stored=t_rel0, slip=slip, overspeed=overspeed, sep_after_ft=sep, W_act=W_act, closure=closure, self_contact_peak=self_peak, pred=pred, mode=mode)
    out["err"] = (float(np.linalg.norm(np.array(land[:2]) - tgt)) if z_t is None else float(np.linalg.norm(np.array(land) - tgt3))) if land is not None else 99.0
    out["after"] = after
    if aud is not None:
        out["world"] = aud.report(m, d)
        if out["world"]["reasons"]: out["valid"] = False; out["reasons"] = list(out["reasons"]) + out["world"]["reasons"]; out["violation"] = float(out["violation"]) + 5.0
    if GR:
        out["grip"] = dict(grip, held_to_end=g_held, delay_ms=(None if grip["t_leave"] is None or grip["t_cmd"] is None else round(1000*(grip["t_leave"] - grip["t_cmd"]), 1)))
        if g_held: out["valid"] = False; out["reasons"] = list(out["reasons"]) + ["NOT_RELEASED"]; out["violation"] = float(out["violation"]) + 10.0
        if grip["early"] and os.environ.get("GRIP_EARLY_OK", "1") == "0":     # controlled release only: the ball may not slip out before the fingers open
            out["valid"] = False; out["reasons"] = list(out["reasons"]) + ["GRIP_SLIP_EARLY"]; out["violation"] = float(out["violation"]) + 3.0 + 0.05*grip["peak_hold"]
    if record: out["trace"] = dict(q=np.asarray(qs), torque=np.asarray(tqs), foot_load_bw=np.asarray(flb), dt=dt, release_step=nrel, ball_traj=np.asarray(traj))
    return out


def run_c(C, S, z, mode, record=False):
    x, amp, ts = C.unpack(z); fn = T.tracker(S, T.scaled_ref(C.ref, amp), 20.0, ts)
    r = rollout(x, S, C, ctrl_fn=fn, mode=mode, record=record); r["amp"] = amp; r["tscale"] = ts; return r


def _slim(r):
    keep = dict(valid=r["valid"], reasons=r["reasons"], err=round(r["err"], 4), speed=round(r["speed"], 3), elev=round(r["elev"], 2), az=round(r["az"], 2), slip=round(r["slip"], 4),
                t_rel=r["t_rel"], trigger=(r["release"] or {}).get("trigger"), pred_err=(r["release"] or {}).get("pred_err"), self_peak=round(r["self_contact_peak"], 1), land=r["land"])
    return keep


def run_ledger(name, n_draws=16, verbose=True):
    """Nominal at both dt and the first n_draws of the R1 draws (seeds 101..) at both dt, time release vs state release on the SAME plants."""
    path = f"{TT.OUT}/{name}.json"; L, C = TT.load_ledger(path); z = np.array(L["z"]); C.c = np.array(L["stance_centre"])
    t0 = time.time(); rows = []
    perts = [None] + TT.PERTS_R1[:n_draws]
    for pert in perts:
        row = dict(seed=(None if pert is None else pert["seed"]), by_dt={})
        for dt in TT.DTS:
            S = TT.plant(dt, pert=pert); out = {}
            for mode in ("time", "state"):
                r = run_c(C, S, z, mode)
                if pert: r = TT._v2(r, S)
                r["hit"] = bool(r["valid"] and r["err"] <= TT.HIT_R); out[mode] = _slim(r); out[mode]["hit"] = r["hit"]
                if pert is None and dt == TT.DTS[0]: out[mode]["pred"] = r["pred"]
            row["by_dt"][str(dt)] = out
        row["hit_time"] = all(row["by_dt"][str(dt)]["time"]["hit"] for dt in TT.DTS); row["hit_state"] = all(row["by_dt"][str(dt)]["state"]["hit"] for dt in TT.DTS)
        rows.append(row)
        if verbose:
            o1 = row["by_dt"]["0.001"]; print(f"  {name:36s} seed {str(row['seed']):5s} | time err {o1['time']['err']:.3f} {'/'.join(o1['time']['reasons']) or 'ok'} | state err {o1['state']['err']:.3f} t_rel {o1['state']['t_rel']} ({o1['state']['trigger']}) {'/'.join(o1['state']['reasons']) or 'ok'} | both-dt hit time {row['hit_time']} state {row['hit_state']}", flush=True)
    nom = rows[0]; per = rows[1:]
    res = dict(ledger=name, target=L["target"], n_draws=len(per), nominal=nom, draws=per, n_pass_time=sum(r["hit_time"] for r in per), n_pass_state=sum(r["hit_state"] for r in per),
               nominal_hit_time=nom["hit_time"], nominal_hit_state=nom["hit_state"], secs=round(time.time() - t0), window=WIN)
    # the release window the open-loop timing had to hit: span of t with predicted err <= HIT_R (nominal, 1 ms, time mode)
    S = TT.plant(TT.DTS[0]); rt = run_c(C, S, z, "trace"); pr_all = [p for p in rt["pred"] if p["err"] is not None]
    pr = [p for p in pr_all if p["err"] <= TT.HIT_R]; res["pred_trace"] = pr_all
    res["release_window_ms"] = (None if not pr else round(1000*(pr[-1]["t"] - pr[0]["t"]), 1))
    k = int(np.argmin([p["err"] for p in pr_all])); res["pred_min"] = dict(err=round(pr_all[k]["err"], 3), t=pr_all[k]["t"])
    res["pred_slope_m_per_ms"] = round(abs(pr_all[min(k + 5, len(pr_all) - 1)]["err"] - pr_all[k]["err"])/5*1000/1000, 4) if len(pr_all) > k + 1 else None
    json.dump(res, open(f"{OUT}/release_{os.path.basename(name)}.json", "w"), indent=1, default=float)
    print(f"[{name}] nominal hit time {res['nominal_hit_time']} state {res['nominal_hit_state']} | draws pass time {res['n_pass_time']}/{len(per)} state {res['n_pass_state']}/{len(per)} | release window {res['release_window_ms']} ms, pred min {res['pred_min']} | {res['secs']} s", flush=True)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run": run_ledger(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    elif cmd == "all":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 16
        for nm in LEDGERS: run_ledger(nm, n)


# ------------------------------------------------------------------ the state trigger INSIDE the search (15 m: timing no longer searched)
class StateConstruction(TT.Construction):
    """throw_target.Construction whose run() releases by the state trigger; the stored release parameter only centres the window."""
    def run(self, S, z, record=False, density=0.0):
        r = run_c(self, S, z, "state", record=record); r.pop("pred", None); return r


def refine_state(name, seed, sched="0.02x40,0.01x20", n_draws=16):
    """Sigma-schedule refine (the R2 rule, soft aggregation over the 4 in-loop draws) warm from a stored ledger, with the state
    trigger in the loop; then the R1 16-draw check. Output results/unified/cycle3/throw/state_<ledger>_s<seed>.json."""
    path = f"{TT.OUT}/{name}.json"; L, C0 = TT.load_ledger(path); C = StateConstruction.__new__(StateConstruction)
    C.ref = C0.ref; C.nT = C0.nT; C.xy = C0.xy; C.tgt = C0.tgt; C.c = np.array(L["stance_centre"]); z = np.array(L["z"])
    def f_both(z_):
        rs = [C.run(TT.plant(dt), z_) for dt in TT.DTS]
        return max(TT.score(r) for r in rs), rs
    f0, rs0 = f_both(z); print(f"[state refine {name} s{seed}] warm f_both {f0:.4f} ({[round(r['err'], 3) for r in rs0]})", flush=True)
    inc = (f0, z.copy()); stages = [dict(stage="warm", f_both=f0)]; t0 = time.time()
    for i, st in enumerate(sched.split(",")):
        sg, it = st.split("x"); sg = float(sg); it = int(it)
        logf = open(f"{OUT}/state_{os.path.basename(name)}_s{seed}.log", "a")
        (fb, zb, rb, meta), hist, secs = TT.search(C, seed + i, it, 16, objective="error", sigma=sg, z0=inc[1], loop_perts=TT.PERTS_LOOP4, agg="soft",
                                                 log=lambda k, b, tt_: (logf.write(f"stage {i} iter {k} best {b[0]:.4f} {tt_:.0f}s\n"), logf.flush()))
        logf.close(); f2, rs2 = f_both(zb); kept = f2 < inc[0]
        stages.append(dict(stage=i, sigma=sg, iters=it, loop_best=meta["loop_best"], f_both=f2, errs=[round(r["err"], 3) for r in rs2], kept=kept, tally=meta["reason_tally"], secs=round(secs)))
        print(f"[state refine {name} s{seed}] stage {i} sigma {sg} f_both {f2:.4f} errs {[round(r['err'], 3) for r in rs2]} kept {kept} ({secs:.0f} s)", flush=True)
        if kept: inc = (f2, zb.copy())
    chk = TT.check_r1(C, inc[1], perts=TT.PERTS_R1[:n_draws])
    res = dict(ledger=name, target=L["target"], seed=seed, sched=sched, stages=stages, f_both=inc[0], z=inc[1].tolist(), check_r1=chk, secs=round(time.time() - t0), window=WIN,
               trigger="release at the minimum of the predicted (vacuum) landing error of the welded ball, window +-80 ms about the stored release time")
    json.dump(res, open(f"{OUT}/state_{os.path.basename(name)}_s{seed}.json", "w"), indent=1, default=float)
    print(f"[state refine {name} s{seed}] DONE nominal hit both {chk['nominal_hit_both']} draws {chk['n_pass_v2']}/{chk['n_pert']} robust {chk['robust_v2']} | {res['secs']} s", flush=True)
    return res


if __name__ == "__main__" and sys.argv[1] == "refine":
    refine_state(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "0.02x40,0.01x20")


def render_state(path, out_mp4):
    """Replay of a state-refine result (state_*.json): robot through release + follow-through, then the ball's flight, robot frozen."""
    R = json.load(open(path)); L, C0 = TT.load_ledger(f"{TT.OUT}/{R['ledger']}.json"); C = StateConstruction.__new__(StateConstruction)
    C.ref = C0.ref; C.nT = C0.nT; C.xy = C0.xy; C.tgt = C0.tgt; C.c = np.array(L["stance_centre"])
    S = TT.plant(TT.DTS[0]); r = C.run(S, np.array(R["z"]), record=True); tr = r["trace"]
    sp = mujoco.MjSpec.from_file(TT.scene_path()); sp.meshdir = f"{TT.MEN}/unitree_g1/assets"
    tb = sp.worldbody.add_body(name="target", pos=[C.xy[0], C.xy[1], 0.001]); g = tb.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[TT.HIT_R, 0.001, 0], rgba=[0.9, 0.2, 0.2, 0.5]); g.contype = 0; g.conaffinity = 0
    sp.compile(); rp = f"{OUT}/render_scene_{L['target']}.xml"; open(rp, "w").write(sp.to_xml())
    Q = list(tr["q"]); qa = S["ball_qadr"]; qlast = Q[-1].copy()
    for p in tr["ball_traj"][1:]:
        for _ in range(10): q = qlast.copy(); q[qa:qa + 3] = p; q[qa + 3:qa + 7] = [1, 0, 0, 0]; Q.append(q)
    for _ in range(300): Q.append(Q[-1])
    title = f"Stock G1 throws at a floor target {L['spec']['dist']:.0f} m away, bearing {np.degrees(L['spec']['az']):.0f} deg: release by state, not by clock"
    sub = f"weld opens when the ball's predicted landing is nearest the target: {r['t_rel']:.3f} s, {r['speed']:.1f} m/s; lands {r['err']:.2f} m off (disc r 0.5); 10 ms lag, rated; frozen after 0.3 s; sim"
    TT._render(rp, np.array(Q), tr["dt"], out_mp4, title, sub, lookat=[0.5*C.xy[0] + 0.25, 0.5*C.xy[1], 0.6], distance=0.75*L["spec"]["dist"] + 4.0, slow=0.5)
    print(out_mp4, "err", round(r["err"], 3), "t_rel", r["t_rel"], "speed", round(r["speed"], 2)); return out_mp4


if __name__ == "__main__" and sys.argv[1] == "render":
    render_state(sys.argv[2], sys.argv[3])
