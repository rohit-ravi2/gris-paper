"""RL environment for the G1 max-speed throw on the hard-rule plant (track A_rl_baseline).
Same plant, lag, envelope, back-EMF brake, timestep and gates as throw.rollout (the construction's rollout); the per-step
physics block below is a line-for-line copy of throw.rollout's inner loop with the knot command replaced by the policy's.
  action  = 17 activation offsets from the settled holding command (the construction's knot space: x = 0 holds the stance),
            clipped to [-1, 1] and held for one control period (10 ms), + 1 release logit (release when > 0 and t >= 0.15 s;
            forced at the 0.8 s horizon, the construction's T_REL_MIN / HOR).
  gates   = throw.rollout's: stance (cumulative unloading of a support foot >= 20 ms), non-foot contact, fall (COM -0.25 m),
            overspeed (> 1.10 rated), energy closure + accounting (TrajectoryValidityReport), cone (elev 0-45 deg, |az| <= 20 deg).
            The sticky gates (stance, non-foot, overspeed, fall) TERMINATE the episode when tripped (they can never clear).
  reward  = terminal only: release speed if every gate passes; else -(2 + graded violation), the violation graded exactly as
            throw.penalty (+ overspeed 1 + 5 x excess, which throw.penalty leaves at 0)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import throw as T, branch_i as BI, plant as P
from validity import TrajectoryValidityReport
from baselines import hr_plant as HP

CTRL_DT = 0.010
G = 9.80665


class ThrowEnv:
    def __init__(self, dt=0.001, fresh=False):
        self.task, self.demand = HP.throw_task()
        if fresh:   # EffectTask offsets a fresh plant's start by 1e-9 x (1 + len(task._plants)) and throw.setup caches on that start: two fresh
                    # envs built from new tasks would SHARE one plant (the 0.5 ms env re-timed the 1 ms one: in-training eval bug, fixed 2026-10-20 23:05)
            for i in range(int(round(1e-3/dt)) + 3): self.task._plants[("pad", i)] = None
        self.S = self.task.plant(self.demand, dt, fresh=fresh); self.S.pop("hold_sched", None)
        assert abs(self.S["m"].opt.timestep - dt) < 1e-12
        S = self.S; self.m = S["m"]; self.d = mujoco.MjData(self.m); self.nT = len(S["types"])
        self.nsub = int(round(CTRL_DT/dt)); self.dt = dt
        self.obs_dim = (self.m.nq - 2) + self.m.nv + self.nT + 3; self.act_dim = self.nT + 1
        self.sim_steps = 0; self._fv = np.zeros(6); self.floor = S["floor"]
        # geom class for the contact loop: 0/1 = foot (throw.rollout's feet[0]/feet[1]), 2 = other robot geom (non-foot contact), 3 = free foot / not robot
        self.gclass = np.full(self.m.ngeom, 3, int)
        for g in S.get("robot_geoms", set()):
            if g not in S.get("free_foot_geoms", ()): self.gclass[g] = 2
        for k in (0, 1):
            for g in S["feet"][k]: self.gclass[g] = k

    # ------------------------------------------------------------------
    def reset(self):
        S, m, d = self.S, self.m, self.d
        BI.settle(S); BI._set_capacity_limits(m, S, None); m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        mujoco.mj_resetData(m, d); d.qpos[:] = S["q_settled"]; d.qvel[:] = S["v_settled"]; mujoco.mj_forward(m, d)
        self.E0 = float(d.energy[0] + d.energy[1]); self.start_qdot = float(np.max(np.abs(d.qvel[6:])))
        J = S["jarr"]; self.tau_v = J["tau"].copy(); om_v = J["om"]
        for i, t in enumerate(S["types"]):
            jid, dof, qad, tau, om, sgn, aid = S["tmap"][t][0]
            m.actuator_ctrlrange[aid][:] = [-self.tau_v[i], self.tau_v[i]]; m.actuator_forcerange[aid][:] = m.actuator_ctrlrange[aid]; m.jnt_actfrcrange[jid][:] = m.actuator_ctrlrange[aid]
        self.a_hold = np.array([S["a_hold"][t] for t in S["types"]])
        self.act = self.a_hold.copy(); self.alpha = 1.0 - np.exp(-self.dt/T.LAG_TAU)
        for (a_, dof, qad, tau, kp, kd) in S["held"]: d.ctrl[a_] = S["q_settled"][qad]
        self.W_act = self.W_con = self.W_pas = 0.0; self.nonfoot = False; self.stance_lost = False; self.peak_grf = 0.0; self.n_unl = 0
        self.run_unl = [0.0, 0.0]; self.z0 = float(d.subtree_com[0][2]); self.overspeed = 0.0; self.s = 0; self.vel6 = np.zeros(6)
        qw, qx, qy, qz = np.asarray(S["q_settled"])[3:7]; self.yaw0 = float(np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz)))
        return self.obs()

    def obs(self):
        d = self.d
        return np.concatenate([d.qpos[2:], d.qvel, self.act, [self.s*self.dt/T.HOR, self.run_unl[0]/0.02, self.run_unl[1]/0.02]])

    def _substep(self, cmd):
        """throw.rollout's inner loop body (one physics step), verbatim in effect."""
        S, m, d, J = self.S, self.m, self.d, self.S["jarr"]; s = self.s; dt = self.dt
        self.act += self.alpha*(cmd - self.act)
        w = d.qvel[J["dof"]]; frac = np.maximum(0.0, 1.0 - np.abs(w)/J["om"])
        hi = np.where(w > 0, self.tau_v*frac, self.tau_v); lo = np.where(w < 0, self.tau_v*frac, self.tau_v)
        tq = np.clip(self.act*self.tau_v, -lo, hi); self.overspeed = max(self.overspeed, float(np.max(np.abs(w)/J["om"])))
        d.ctrl[J["aid"]] = tq
        BI.backemf_brake(m, d, S)
        qv0 = d.qvel.copy(); mujoco.mj_step(m, d); qm = 0.5*(qv0 + d.qvel)
        self.W_act += float(np.dot(d.actuator_force, qm[S["act_dof"]]))*dt
        self.W_con += float(np.dot(d.qfrc_constraint, qm))*dt; self.W_pas += float(np.dot(d.qfrc_passive, qm))*dt + float(np.dot(d.qfrc_applied, qm))*dt
        ff = [0.0, 0.0]; fz = 0.0; fv = self._fv; nc = d.ncon
        if nc:
            gg = d.contact.geom[:nc]; isf = (gg[:, 0] == self.floor) | (gg[:, 1] == self.floor)
            for ci in np.flatnonzero(isf):
                mujoco.mj_contactForce(m, d, int(ci), fv); fz += fv[0]
                o = gg[ci, 1] if gg[ci, 0] == self.floor else gg[ci, 0]; k = self.gclass[o]
                if k < 2: ff[k] += fv[0]
                elif k == 2: self.nonfoot = True
        for i_f in S.get("support", (0, 1)):
            if s > 5 and ff[i_f] < 1.0: self.run_unl[i_f] += dt
            if self.run_unl[i_f] >= BI.FLIGHT_CONFIRM - 1e-12: self.stance_lost = True
        if s > 5 and min(ff[i_f] for i_f in S.get("support", (0, 1))) < 1.0: self.n_unl += 1
        self.peak_grf = max(self.peak_grf, fz); self.s += 1; self.sim_steps += 1

    def release(self):
        """Measure at the current step exactly as throw.rollout + tasks/throw (body-frame azimuth) do."""
        S, m, d = self.S, self.m, self.d; nst = self.s
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, S["site"], self.vel6, 0)
        v = np.array(self.vel6[3:6]); spd = float(np.linalg.norm(v)); horiz = float(np.hypot(v[0], v[1]))
        elev = float(np.arctan2(v[2], horiz)); az = float(np.arctan2(v[1], v[0])); az = float((az - self.yaw0 + np.pi) % (2*np.pi) - np.pi)
        E1 = float(d.energy[0] + d.energy[1]); resid = (E1 - self.E0) - self.W_act; closure = resid - self.W_con - self.W_pas
        fell = float(d.subtree_com[0][2]) < self.z0 - 0.25
        rep = TrajectoryValidityReport(start_qdot_max=self.start_qdot, energy_residual=resid, energy_tol=max(1.0, 0.02*abs(self.W_act)),
                                       actuator_work=self.W_act, contact_energy=0.0, ke_takeoff=0.5*T.BALL*spd**2,
                                       nonfoot_contact=self.nonfoot, took_off=True, peak_grf_bw=self.peak_grf/(S["M"]*G),
                                       energy_closure=closure, closure_tol=max(5.0, 0.02*(abs(self.W_act) + abs(self.W_con)))).evaluate()
        reasons = list(rep.reasons) + (["STANCE_LOST"] if self.stance_lost else []) + (["FELL"] if fell else []) + (["OVERSPEED"] if self.overspeed > T.OVERSPEED_TOL else [])
        in_cone = (T.ELEV[0] <= elev <= T.ELEV[1]) and abs(az) <= T.AZ
        if not in_cone: reasons.append("OUT_OF_CONE")
        return dict(speed=spd, elev=elev, az=az, in_cone=in_cone, reasons=reasons, valid=not reasons, t_rel=nst*self.dt,
                    unloaded_frac=self.n_unl/max(nst, 1), overspeed=self.overspeed, closure=closure, W_act=self.W_act)

    @staticmethod
    def violation(r):
        v = 0.0; rs = r["reasons"]
        if "OUT_OF_CONE" in rs: v += 20.0*(max(0.0, T.ELEV[0] - r["elev"], r["elev"] - T.ELEV[1]) + max(0.0, abs(r["az"]) - T.AZ)) + 1.0
        if "STANCE_LOST" in rs: v += 1.0 + 100.0*r.get("unloaded_frac", 1.0)
        if "NONFOOT_CONTACT" in rs: v += 5.0
        if "FELL" in rs: v += 5.0
        if "ENERGY_CLOSURE" in rs or "ENERGY_ACCOUNTING_VIOLATION" in rs: v += 2.0
        if "OVERSPEED" in rs: v += 1.0 + 5.0*max(0.0, r["overspeed"] - T.OVERSPEED_TOL)
        return v

    def step(self, a):
        a = np.asarray(a, float); cmd = self.a_hold + np.clip(a[:self.nT], -1.0, 1.0)
        t = self.s*self.dt
        if (a[self.nT] > 0 and t >= T.T_REL_MIN - 1e-9) or t >= T.HOR - 1e-9:
            r = self.release(); rew = r["speed"] if r["valid"] else -(2.0 + self.violation(r)); return self.obs(), rew, True, r
        for _ in range(self.nsub): self._substep(cmd)
        if self.stance_lost or self.nonfoot or self.overspeed > T.OVERSPEED_TOL or float(self.d.subtree_com[0][2]) < self.z0 - 0.25:
            r = self.release(); r["terminated_early"] = True
            return self.obs(), -(2.0 + self.violation(r)), True, r
        return self.obs(), 0.0, False, None
