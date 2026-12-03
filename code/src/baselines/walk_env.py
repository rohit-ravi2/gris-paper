"""RL environment for G1 walking at 0.75 m/s on the M5 plant (track A_rl_baseline).
PLANT = engine.walk's: sprint.plant('G1', dt) with SPRINT_LAG 10 ms, published ratings (knee 120, ankle/waist roll+pitch 35),
STOCK_CONTACT, Newton 50 it; start = the plant's settled stance AT REST (the construction starts from its scaffold's
mid-stance moving state, which RL does not have). Actuation path identical to walk._rollout: activation command -> 10 ms
first-order lag -> torque-speed droop clip -> back-EMF brake.
POLICY: 21 driven joints, 50 Hz; action = joint-target offsets (0.25 rad x a, |a| <= 4) about the nominal stance, tracked by
the unitree_rl_gym G1 PD gains (hip 100/2, knee 150/4, ankle 40/2; waist 100/2.5, arms 40/1) on top of the settled holding
activation a_hold (the plant's gravity hold): cmd = a_hold + PD/tau. (The construction's own omega-25 PD with a locked-chain
I_eff gives the ankle ~10 N m/rad: it cannot balance without the construction's stance force control, so RL gets the standard
legged-RL gains instead: no handicap.) Observation adds the unitree gait clock (sin/cos, period 0.8 s) and foot-contact flags.
GATES (eval, `gates()`): walk._rollout's definitions re-implemented policy-agnostically (no controller clock): a touchdown is a
foot loaded > 2 % BW after >= 20 ms airborne; stride boundaries = right touchdowns; slip = sliding of the sole point under the
CoP <= 2 cm per stance; no flight >= 20 ms after the transient; double support >= 20 ms between consecutive touchdowns;
>= 10 consecutive periodic strides (sprint PER_TOL); net speed (stride chords) within +-5 % of 0.75; |yaw_end| <= 0.1;
no fall (z < 0.6 z0, |roll| or |pitch| > 0.7); no non-foot contact (contacts + collision geoms below the floor); overspeed
<= 1.1; energy closure. Training terminates on the sticky gates (fall, non-foot, overspeed)."""
import os, sys
os.environ.setdefault("SPRINT_LAG", "0.010"); os.environ.setdefault("SPRINT_RATINGS", "published"); os.environ.setdefault("STOCK_CONTACT", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import branch_i as BI, plant as P
from engine import walk as W, sprint as SP

V_DES = 0.75; CTRL_DT = 0.020; HORIZON = 20.0; CLOCK_T = 0.8; G = 9.81; ACT_SCALE = 0.25   # unitree_rl_gym G1: gait period 0.8 s, action scale 0.25


class WalkEnv:
    def __init__(self, dt=0.001, full_gates=False, horizon=HORIZON):
        self.S = SP.plant("G1", dt, uid=(0 if dt == 0.001 and not full_gates else 11)); W.nominal_pose(self.S)
        S = self.S; self.m = S["m"]; self.d = mujoco.MjData(self.m); self.dt = dt; self.nsub = int(round(CTRL_DT/dt)); self.full = full_gates; self.horizon = horizon
        J = S["jarr"]; self.nT = len(S["types"]); self.tau_v = J["tau"].copy(); self.om_v = J["om"].copy()
        d = mujoco.MjData(self.m); d.qpos[:] = S["q_settled"]; mujoco.mj_forward(self.m, d); Mf = np.zeros((self.m.nv, self.m.nv)); mujoco.mj_fullM(self.m, Mf, d.qM)
        def gain(t):   # unitree_rl_gym G1 PD gains (stiffness, damping) N m/rad; waist and arms not in that recipe: 100/2.5 and 40/1
            for k, g in (("hip", (100.0, 2.0)), ("knee", (150.0, 4.0)), ("ankle", (40.0, 2.0)), ("waist", (100.0, 2.5))):
                if k in t: return g
            return (40.0, 1.0)
        self.kp = np.array([gain(t)[0] for t in S["types"]]); self.kd = np.array([gain(t)[1] for t in S["types"]]); self.q_nom = np.array(S["q_settled"])[J["qad"]]
        self.Mg = S["M"]*G; self.floor = S["floor"]
        self.hip_ry = [int(self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{sd}_hip_{k}_joint")]) for sd in ("left", "right") for k in ("roll", "yaw")]
        ab = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in BI.ROBOTS["G1"]["foot_bodies"]]; self.fb = [ab[1], ab[0]]   # 0 right, 1 left (walk's li)
        self.gclass = np.full(self.m.ngeom, 3, int)
        for g in S["robot_geoms"]: self.gclass[g] = 2
        for g in S["feet"][1]: self.gclass[g] = 0
        for g in S["feet"][0]: self.gclass[g] = 1
        self.cg = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in S["robot_bodies"] and g not in S["foot_geoms"] and self.m.geom_group[g] == 3]
        self.obs_dim = (self.m.nq - 2) + self.m.nv + self.nT + 2 + 2; self.act_dim = self.nT; self.sim_steps = 0; self._fv = np.zeros(6); self._ov = np.zeros(6)

    def reset(self):
        S, m, d = self.S, self.m, self.d
        J = S["jarr"]; m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        for i in range(self.nT):
            aid = J["aid"][i]; m.actuator_ctrlrange[aid][:] = [-self.tau_v[i], self.tau_v[i]]; m.actuator_forcerange[aid][:] = m.actuator_ctrlrange[aid]
            m.jnt_actfrcrange[S["tmap"][S["types"][i]][0][0]][:] = m.actuator_ctrlrange[aid]
        mujoco.mj_resetData(m, d); d.qpos[:] = S["q_settled"]; d.qvel[:] = S.get("v_settled", np.zeros(m.nv)); mujoco.mj_forward(m, d)
        for (a_, dof, qad, tau, kp_, kd_) in S["held"]: d.ctrl[a_] = d.qpos[qad]
        self.a_hold = np.array([S["a_hold"][t] for t in S["types"]]); self.act = self.a_hold.copy(); self.alpha = 1.0 - np.exp(-self.dt/SP.ACT_TAU)
        self.s = 0; self.z0 = float(d.qpos[2]); self.E0 = float(d.energy[0] + d.energy[1]); self.W_act = self.W_con = self.W_pas = 0.0
        self.overj = 0.0; self.nonfoot = False; self.fell = False; self.a_prev = np.zeros(self.nT); self.q_tgt = self.q_nom.copy()
        self.loaded = [True, True]; self.t_air = [0.0, 0.0]; self.slide = [np.zeros(2), np.zeros(2)]; self.slide_max = 0.0; self.slip_step = 0.0
        self.both_air = 0.0; self.flights = []; self.ds_t = 0.0; self.ds_steps = []; self.td_all = []; self.bounds = []; self.path = 0.0; self.c_prev = d.subtree_com[1][:2].copy()
        self.n_flight_steps = 0; self.foot_z0 = [float(d.xpos[self.fb[0]][2]), float(d.xpos[self.fb[1]][2])]
        return self.obs()

    def obs(self):
        d = self.d; ph = 2*np.pi*self.s*self.dt/CLOCK_T
        return np.concatenate([d.qpos[2:], d.qvel, self.act, [np.sin(ph), np.cos(ph)], [self.loaded[0], self.loaded[1]]])

    def _substep(self):
        S, m, d, J, dt = self.S, self.m, self.d, self.S["jarr"], self.dt
        qn = d.qpos[J["qad"]]; wv = d.qvel[J["dof"]]
        cmd = self.a_hold + (self.kp*(self.q_tgt - qn) - self.kd*wv)/self.tau_v
        self.act += self.alpha*(cmd - self.act)
        frac = np.maximum(0.0, 1.0 - np.abs(wv)/self.om_v); hi = np.where(wv > 0, self.tau_v*frac, self.tau_v); lo = np.where(wv < 0, self.tau_v*frac, self.tau_v)
        tq = np.clip(self.act*self.tau_v, -lo, hi); self.overj = max(self.overj, float(np.max(np.abs(wv)/self.om_v)))
        d.ctrl[J["aid"]] = tq; BI.backemf_brake(m, d, S)
        qv0 = d.qvel.copy(); mujoco.mj_step(m, d); qm = 0.5*(qv0 + d.qvel)
        self.W_act += float(np.dot(d.actuator_force, qm[S["act_dof"]]))*dt; self.W_con += float(np.dot(d.qfrc_constraint, qm))*dt
        self.W_pas += (float(np.dot(d.qfrc_passive, qm)) + float(np.dot(d.qfrc_applied, qm)))*dt
        ff = [0.0, 0.0]; cop = [np.zeros(2), np.zeros(2)]; nc = d.ncon; fv = self._fv
        if nc:
            gg = d.contact.geom[:nc]; isf = (gg[:, 0] == self.floor) | (gg[:, 1] == self.floor)
            for ci in np.flatnonzero(isf):
                mujoco.mj_contactForce(m, d, int(ci), fv); o = gg[ci, 1] if gg[ci, 0] == self.floor else gg[ci, 0]; k = self.gclass[o]
                if k < 2: ff[k] += fv[0]; cop[k] += fv[0]*d.contact.pos[ci][:2]
                elif k == 2: self.nonfoot = True
        if self.full and self.cg and self.s % 10 == 0 and min(P.geom_low(m, d, g_) for g_ in self.cg) < -0.002: self.nonfoot = True
        t = self.s*dt; c_now = d.subtree_com[1][:2]; self.path += float(np.linalg.norm(c_now - self.c_prev)); self.c_prev = c_now.copy()
        for li in (0, 1):
            on = ff[li] > 0.02*self.Mg
            if not on: self.t_air[li] += dt
            if on and not self.loaded[li]:
                if self.t_air[li] >= BI.FLIGHT_CONFIRM - 1e-12:                       # fresh touchdown
                    self.slide[li] = np.zeros(2); self.td_all.append(t)
                    if len(self.td_all) >= 2: self.ds_steps.append(self.ds_t)
                    self.ds_t = 0.0
                    if li == 0 and self.full:
                        mujoco.mj_subtreeVel(m, d); rr, pp, yy = W.rpy_mat(d.xmat[1].reshape(3, 3)); vh = W.rotz(yy).T @ d.subtree_linvel[1]
                        self.bounds.append(dict(t=t, z=float(d.qpos[2]), roll=float(rr), pitch=float(pp), yaw=float(yy), q=d.qpos[J["qad"]].copy(), qd=d.qvel[J["dof"]].copy(), vx=float(vh[0]), path=self.path, comx=d.subtree_com[1].copy()))
                self.t_air[li] = 0.0
            if on:
                pc = cop[li]/max(ff[li], 1e-9); ov = self._ov; mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.fb[li], ov, 0)
                vp = ov[3:5] + W.cross(ov[:3], np.array([pc[0], pc[1], 0.0]) - d.xpos[self.fb[li]])[:2]; self.slide[li] += vp*dt
                sl = float(np.linalg.norm(self.slide[li])); self.slide_max = max(self.slide_max, sl); self.slip_step = max(self.slip_step, sl)
            self.loaded[li] = on
        if ff[0] > 0.02*self.Mg and ff[1] > 0.02*self.Mg: self.ds_t += dt
        if ff[0] < 1.0 and ff[1] < 1.0: self.both_air += dt; self.n_flight_steps += 1
        elif self.both_air > 0: self.flights.append((t, self.both_air)); self.both_air = 0.0
        rr, pp, _ = W.rpy_mat(d.xmat[1].reshape(3, 3))
        if d.qpos[2] < 0.6*self.z0 or abs(rr) > 0.7 or abs(pp) > 0.7 or not np.isfinite(d.qpos[2]): self.fell = True
        self.s += 1; self.sim_steps += 1

    def step(self, a):
        a = np.clip(np.asarray(a, float), -4.0, 4.0); self.q_tgt = self.q_nom + ACT_SCALE*a
        for _ in range(self.nsub):
            self._substep()
            if self.fell: break
        S, m, d, J = self.S, self.m, self.d, self.S["jarr"]; mujoco.mj_subtreeVel(m, d)
        rr, pp, yy = W.rpy_mat(d.xmat[1].reshape(3, 3)); vh = W.rotz(yy).T @ d.qvel[:3]; w = d.qvel[3:6]
        t = self.s*self.dt; ph = (t % CLOCK_T)/CLOCK_T; legph = [(ph + 0.5) % 1.0, ph]          # 0 right, 1 left (unitree: left = phase, right = phase + 0.5)
        stance = [lp < 0.55 for lp in legph]; contact = sum(1.0 for li in (0, 1) if self.loaded[li] == stance[li])
        fv = 0.0; sw = 0.0
        for li in (0, 1):
            ov = self._ov; mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.fb[li], ov, 0)
            if self.loaded[li]: fv += float(np.sum(ov[3:6]**2))
            else: sw += (float(d.xpos[self.fb[li]][2]) - self.foot_z0[li] - 0.08)**2
        hipdev = float(np.sum((d.qpos[self.hip_ry] - np.asarray(S["q_settled"])[self.hip_ry])**2))
        # SHAPING = the unitree_rl_gym G1 reward set (weights as published there), every term listed in RL_BASELINE.md
        r = (1.0*np.exp(-((vh[0] - V_DES)**2 + vh[1]**2)/0.25) + 0.5*np.exp(-w[2]**2/0.25) - 2.0*vh[2]**2 - 0.05*(w[0]**2 + w[1]**2)
             - 1.0*(rr**2 + pp**2) - 10.0*(float(d.qpos[2]) - self.z0)**2 - 1e-3*float(np.sum(d.qvel[J["dof"]]**2)) - 0.01*float(np.sum((a - self.a_prev)**2))
             + 0.15 - 1.0*hipdev - 0.2*fv - 20.0*sw + 0.18*contact)*CTRL_DT/0.02
        self.a_prev = a
        bad = self.fell or self.nonfoot or self.overj > BI.OVERSPEED_TOL
        done = bad or t >= self.horizon - 1e-9
        if bad: r -= 10.0
        return self.obs(), r, done, (self.gates() if done else None)

    def gates(self):
        """walk._rollout's gate block on this episode (meaningful with full_gates=True: bounds are only collected then)."""
        d = self.d; dt = self.dt; bounds = self.bounds; nb = len(bounds); NT, NP, PT = W.N_TRANS, W.N_PER, W.PER_TOL
        closure = (float(d.energy[0] + d.energy[1]) - self.E0) - self.W_act - self.W_con - self.W_pas; ctol = max(5.0, 0.02*(abs(self.W_act) + abs(self.W_con)))
        per_n = 0; per = None; v_avg = 0.0
        if nb >= NT + 2:
            errs = [dict(z=abs(b["z"] - a["z"])/PT["z"], pitch=abs(b["pitch"] - a["pitch"])/PT["pitch"], roll=abs(b["roll"] - a["roll"])/PT["roll"],
                         q=float(np.sqrt(np.mean((b["q"] - a["q"])**2)))/PT["q"], qd=float(np.sqrt(np.mean((b["qd"] - a["qd"])**2)))/PT["qd"], vx=abs(b["vx"] - a["vx"])/PT["vx"])
                    for a, b in zip(bounds[NT:-1], bounds[NT + 1:])]
            run = 0
            for e in errs: run = run + 1 if max(e.values()) <= 1.0 else 0; per_n = max(per_n, run)
            per = max(max(e.values()) for e in errs); v_avg = W._chord(bounds[NT:])/(bounds[-1]["t"] - bounds[NT]["t"])
        t_tr = bounds[NT]["t"] if nb > NT else None
        fl_after = [f for (te, f) in self.flights if t_tr is not None and te > t_tr]; flight_max = float(max(fl_after)) if fl_after else 0.0
        ds_after = [x for x, te in zip(self.ds_steps, self.td_all[1:]) if t_tr is not None and te > t_tr]; ds_min = float(min(ds_after)) if ds_after else 0.0
        reasons = []
        if self.fell: reasons.append("FELL")
        if self.overj > BI.OVERSPEED_TOL: reasons.append("OVERSPEED")
        if self.nonfoot: reasons.append("NONFOOT_CONTACT")
        if abs(closure) > ctol: reasons.append("ENERGY_CLOSURE")
        if self.slide_max > W.SLIP_MAX: reasons.append("SLIP")
        if not self.fell and flight_max >= BI.FLIGHT_CONFIRM: reasons.append("FLIGHT")
        if not self.fell and ds_after and ds_min < BI.FLIGHT_CONFIRM: reasons.append("NO_DOUBLE_SUPPORT")
        yaw_end = bounds[-1]["yaw"] if bounds else float(W.rpy_mat(d.xmat[1].reshape(3, 3))[2])
        if not self.fell and abs(W.wrap(yaw_end)) > W.HEADING_TOL: reasons.append("HEADING")
        periodic = per_n >= NP; speed_ok = abs(v_avg - V_DES) <= W.SPEED_TOL*V_DES
        mujoco.mj_subtreeVel(self.m, d)
        dx = float(d.subtree_com[1][0] - self.S["q_settled"][0]); t_run = self.s*dt
        return dict(value=float(v_avg), valid=(not reasons) and periodic and speed_ok, reasons=reasons, periodic=bool(periodic), per_n=int(per_n), per_err=per,
                    speed_ok=bool(speed_ok), t_run=t_run, fell=bool(self.fell), overspeed=self.overj, closure=float(closure), slip_max=float(self.slide_max),
                    flight_max=flight_max, ds_min=ds_min, n_td=len(self.td_all), n_bounds=nb, yaw_end=float(yaw_end), mean_vx=dx/max(t_run, 1e-9), dist_x=dx)
