"""G1 0.20 m box jump by sampling MPC / offline shooting + MPC, no demonstrations (track W1_mpc_baseline).
PLANT: engine.boxjump2.make_plant('G1', 0.20, dt) (the M3b scene: toes 7.5 cm behind the edge, published ratings), every body
  actuator a motor; actuation = boxjump2.rollout's path: torque command -> 10 ms first-order lag -> torque-speed droop clip ->
  back-EMF brake (verbatim arithmetic). The torque command here is a policy-agnostic PD servo (unitree_rl_gym G1 gains, as the
  walk and RL baselines) on joint targets q_nom + 0.25 a (|a| <= 4), plus the settled stance's inverse-dynamics hold torque.
GATES: boxjump2.rollout's gate set re-implemented without its phase clock (stepwise): start at rest; takeoff = >= 20 ms with no
  support force while rising; first touchdown on the box top; no floor contact after takeoff; no non-foot box contact; no foot
  contact on the front face; not fell; hold window (opens 1.6 s after touchdown, 3.0 s): foot travel <= 2 cm, pelvis drift
  <= 5 cm, upright, standing; both feet on top, heels past the edge, COM over the box, no hop, settled, envelope, joint limits.
  PD gains: unitree x gscale (smallest half-step scale with 2 kp_ankle >= M g z_com; = 3.0 on G1), see BoxEnv.
COST (stand-on-box residuals, fixed a priori, every 20 ms): feet 20 |p_foot - p_foot*|^2 (targets on the box top, heels 5 cm
  past the edge); com 10 |com - com*|^2 (standing height on the box); symmetric feet 20 (dx^2 + dz^2 between feet); upright 5;
  velocity 0.5 |v_com|^2; posture 0.05; control 0.01; penalties: non-foot box contact 50, front-face contact 50, floor contact
  after takeoff 50, fall 100 + 10/s lost.
MODES: mpc   = receding horizon 1.0 s, knots 0.1 s, replan 20 ms, N samples, PS/MPPI, from the settled stance.
       shoot = offline CMA-ES (sigma 0.25, x0 = 0, worse-of-two-dt) over an open-loop sagittal spline (hip pitch, knee, ankle
               pitch mirrored L/R; waist pitch; shoulder pitch, elbow mirrored: 6 channels x 13 knots over 0..1.2 s); score = the
               same cost summed over the open-loop rollout to touchdown + 0.3 s (cap 2.0 s); then 'hybrid' executes the open-loop
               jump to touchdown and hands over to the MPC for landing + hold.
usage: mpc_boxjump.py mpc <ps|mppi> <N> <seed> <perts> | shoot <seed> <iters> | hybrid <shoot json> <ps|mppi> <N> <seed> <perts>"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import branch_i as BI
from engine import core, boxjump2 as B2, boxjump as BJ
from baselines.mpc_core import Planner, Spline

OUT = f"{_REPO}/results/baselines/mpc/boxjump"
HBOX = 0.20; LAG = 0.010; CTRL_DT = 0.020; ACT_SCALE = 0.25; G = 9.80665
H = 1.0; KDT = 0.1; SIGMA = 0.5; T_TAKEOFF_MAX = 2.0
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
W_ = dict(feet=20.0, com=10.0, sym=20.0, upright=5.0, vel=0.5, posture=0.05, control=0.01, nonfoot=50.0, front=50.0, floor=50.0, fall=100.0, fall_rate=10.0)
# perturbation set: M3b's P3/P4 verbatim (start noise 2 mrad seed 13 + box +1 cm; mu 0.8 + box -1 cm). M3b's P1/P2 perturb the
# construction's CONTROLLER parameters (no MPC analogue): replaced by PLANT mass/inertia x N(1, 0.05) draws seeds 11/12 (disclosed).
PERT = {"nominal": {}, "P1m": dict(mass_noise=(11, 0.05)), "P2m": dict(mass_noise=(12, 0.05)),
        "P3": dict(start_sigma=0.002, seed=13, box_dx=0.01), "P4": dict(mu_scale=0.8, box_dx=-0.01)}


def gain(n):
    for k, g in (("hip", (100.0, 2.0)), ("knee", (150.0, 4.0)), ("ankle", (40.0, 2.0)), ("waist", (100.0, 2.5))):
        if k in n: return g
    return (40.0, 1.0)


class BoxEnv:
    def __init__(self, dt, pert="nominal"):
        kw = PERT[pert]; sn = None
        if kw.get("start_sigma"):
            nq = len(core.standard_jump_clip("G1")["start"]); sn = np.zeros(nq); sn[7:] = np.random.default_rng(kw["seed"]).normal(0, kw["start_sigma"], nq - 7)
        S = B2.make_plant("G1", HBOX, dt, box_dx=kw.get("box_dx", 0.0), mu_scale=kw.get("mu_scale", 1.0), start_noise=sn)
        self.S = S; m = S["m"]; self.m = m; self.dt = dt; self.B = B = B2.Body(S)       # Body: index sets, ratings, spec speeds (built on the stock plant)
        if "mass_noise" in kw:
            sd_seed, sd = kw["mass_noise"]; f = np.clip(np.random.default_rng(sd_seed).normal(1.0, sd, m.nbody), 1 - 2*sd, 1 + 2*sd)
            for b in S["robot_bodies"]: m.body_mass[b] *= f[b]; m.body_inertia[b] *= f[b]
            mujoco.mj_setConst(m, mujoco.MjData(m))
        for a in range(m.nu): BI._as_motor(m, a, float(B.tau[a]))
        self.d = mujoco.MjData(m); self.nu = m.nu; self.tq = B.tau; self.om = B.om; self.has_om = np.isfinite(B.om)
        # PD gains: unitree_rl_gym G1 (ankle 40 N m/rad) x the smallest half-step scale that holds the settled stance STATICALLY
        # (2 ankles x kp >= M g z_com; at x1 the stance topples in ~1.3 s, before any controller acts). Rule computed from the plant.
        self.gscale = math.ceil(2.0*float(m.body_subtreemass[1])*G*B.z_stand/(2.0*40.0))/2.0
        self.kp = self.gscale*np.array([gain(n)[0] for n in B.names]); self.kd = self.gscale*np.array([gain(n)[1] for n in B.names])
        self.alpha = 1.0 - np.exp(-dt/LAG); self.nsub = int(round(CTRL_DT/dt)); self.fl, self.bx = S["floor"], S["box"]; self.foot = set(S["foot_geoms"])
        self.h = HBOX; self.edge = S["edge_x"]; self.sim_steps = 0
        q0 = B.q0; self.q_nom = q0[B.qad].copy()
        # targets for the cost: feet on the box top with heels 5 cm past the edge; COM at standing height over them
        self.foot_tgt = [np.array([self.edge + 0.05 + B.heel_off[i], B.y0[i], self.h + B.sole_dz[i]]) for i in range(2)]
        dx = 0.5*(self.foot_tgt[0][0] + self.foot_tgt[1][0]) - 0.5*(q0_foot_x(B)[0] + q0_foot_x(B)[1])
        self.com_tgt = np.array([B.com0[0] + dx, B.com0[1], self.h + B.z_stand])

    def reset(self):
        m, d, B = self.m, self.d, self.B
        mujoco.mj_resetData(m, d); d.qpos[:] = B.q0; d.qvel[:] = 0; mujoco.mj_forward(m, d)
        mujoco.mj_inverse(m, d); self.tff = np.clip(d.qfrc_inverse[B.dof], -self.tq, self.tq); self.act = self.tff.copy(); self.tgt = self.q_nom.copy()
        # pre-settle (not part of the trial; boxjump2 pre-settles 0.6 s too): 1.0 s under this servo with an integral term that finds
        # the gravity-holding torque tff (the inverse-dynamics value is ~0 with soft contacts); tff is then frozen and the trial starts
        for i in range(int(1.0/self.dt)):
            self.tff = np.clip(self.tff + 5.0*self.kp*(self.q_nom - d.qpos[B.qad])*self.dt, -self.tq, self.tq)
            self._substep(count=False)
        self.start_rest = float(np.max(np.abs(d.qvel[6:]))) < 0.05; d.time = 0.0; self.s = 0
        self.st = dict(takeoff_t=None, in_air_t=None, takeoff=None, touch_t=None, touch_on=None, nonfoot_box=False, front_face=False, floor_after=False,
                       overspeed=0.0, lim_exc=0.0, fell=False, hops=0, air_run=0.0, win=None, done=False, on_box=[False, False])

    def _substep(self, count=True):
        m, d, B = self.m, self.d, self.B; dt = self.dt; tq = self.tq; om = self.om; has_om = self.has_om
        qm = d.qpos[B.qad]; wq = d.qvel[B.dof]
        u_ = np.clip(self.tff + self.kp*(self.tgt - qm) - self.kd*wq, -tq, tq)
        self.act += self.alpha*(u_ - self.act)
        frac = np.where(has_om, np.clip(1.0 - np.abs(wq)/np.where(has_om, om, 1.0), 0.0, 1.0), 1.0)
        d.ctrl[:] = np.clip(self.act, -np.where(wq < 0, tq*frac, tq), np.where(wq > 0, tq*frac, tq))
        over = np.where(has_om, np.clip((np.abs(wq) - np.where(has_om, om, 1))/(0.1*np.where(has_om, om, 1)), 0.0, 1.0), 0.0)
        d.qfrc_applied[:] = 0; d.qfrc_applied[B.dof] = -tq*np.sign(wq)*over
        if count:
            r_ = np.where(has_om, np.abs(wq)/np.where(has_om, om, 1), 0.0); self.st["overspeed"] = max(self.st["overspeed"], float(r_.max()))
        mujoco.mj_step(m, d)
        if count: self.sim_steps += 1

    def contacts(self):
        m, d = self.m, self.d; fz = 0.0; fz_box = 0.0; on_box = [False, False]; nonfoot = False; front = False; floor = False; fv = np.zeros(6)
        for ci in range(d.ncon):
            c_ = d.contact[ci]; g1, g2 = c_.geom1, c_.geom2
            sup = self.fl if self.fl in (g1, g2) else (self.bx if self.bx in (g1, g2) else None)
            if sup is None: continue
            other = g2 if g1 == sup else g1; mujoco.mj_contactForce(m, d, ci, fv); fz += fv[0]
            if sup == self.bx:
                fz_box += fv[0]
                if other not in self.foot: nonfoot = True
                else:
                    if c_.pos[2] < self.h - 0.008: front = True
                    on_box[0 if int(m.geom_bodyid[other]) == self.B.fb[0] else 1] = True
            else: floor = True
        return fz, fz_box, on_box, nonfoot, front, floor

    def step(self, a):
        """One 20 ms control step with the gate bookkeeping (plant side). Returns done."""
        st = self.st; m, d, B = self.m, self.d, self.B
        self.tgt = self.q_nom + ACT_SCALE*np.clip(a, -4.0, 4.0)
        for _ in range(self.nsub):
            self._substep(); self.s += 1; t = self.s*self.dt
            fz, fz_box, on_box, nonfoot, front, floor = self.contacts(); com = d.subtree_com[1]; vz = float(d.qvel[2])
            st["nonfoot_box"] |= nonfoot; st["front_face"] |= front
            if st["takeoff_t"] is not None and floor: st["floor_after"] = True
            ex_ = np.maximum(B.lo[B.qad] - d.qpos[B.qad], d.qpos[B.qad] - B.hi[B.qad]) - 0.01; st["lim_exc"] = max(st["lim_exc"], float(ex_.max()))
            if st["takeoff_t"] is None:
                vc = BJ_P_com_velocity(m, d)
                if fz < 1.0 and vc[2] > 0:
                    if st["in_air_t"] is None: st["in_air_t"] = t; st["cand"] = dict(vx=float(vc[0]), vz=float(vc[2]))
                    elif t - st["in_air_t"] >= BI.FLIGHT_CONFIRM: st["takeoff_t"] = st["in_air_t"]; st["takeoff"] = st["cand"]
                else: st["in_air_t"] = None
                if t >= T_TAKEOFF_MAX: st["done"] = True; break
            elif st["touch_t"] is None:
                if fz >= 1.0:
                    st["touch_t"] = t; st["touch_on"] = "box" if fz_box > 0 else "floor"
                    vc = BJ_P_com_velocity(m, d); st["td"] = dict(vx=float(vc[0]), vz=float(vc[2]), t=t)
                    if st["touch_on"] != "box": st["t_end"] = t + 0.05
                    else: st["t_end"] = t + B2.SETTLE_MAX + B2.HOLD_T
            else:
                if fz < 1.0: st["air_run"] += self.dt
                else:
                    if st["air_run"] >= BI.FLIGHT_CONFIRM: st["hops"] += 1
                    st["air_run"] = 0.0
                if st["win"] is None and t >= st["touch_t"] + B2.SETTLE_MAX:
                    fi = BJ._foot_info(m, d, self.S); st["win"] = dict(t0=t, feet0=[f[3] for f in fi], pel0=d.xpos[1].copy(), ft=0.0, pd=0.0, up_min=1.0, zmin=9.0)
                w = st["win"]
                if w is not None:
                    fi = BJ._foot_info(m, d, self.S)
                    w["ft"] = max(w["ft"], max(float(np.linalg.norm(f[3] - p0)) for f, p0 in zip(fi, w["feet0"])))
                    w["pd"] = max(w["pd"], float(np.linalg.norm(d.xpos[1][:2] - w["pel0"][:2]))); w["up_min"] = min(w["up_min"], float(d.xmat[B.tb][8])); w["zmin"] = min(w["zmin"], float(com[2]))
                st["on_box"] = on_box
                if t >= st["t_end"] - 1e-9: st["done"] = True; break
            if d.xmat[B.tb][8] < 0.3 or com[2] < 0.25: st["fell"] = True; st["done"] = True; break
        return st["done"]

    def gates(self):
        st = self.st; m, d, B = self.m, self.d, self.B; t = self.s*self.dt; w = st["win"]
        fi = BJ._foot_info(m, d, self.S); heel_margin = min(f[1] for f in fi) - self.edge; up = float(d.xmat[B.tb][8]); com = d.subtree_com[1]; vc = BJ_P_com_velocity(m, d)
        g = dict(start_rest=self.start_rest, took_off=st["takeoff_t"] is not None, touched_box=st["touch_on"] == "box", no_floor_after=not st["floor_after"],
                 no_nonfoot_box=not st["nonfoot_box"], no_front_face=not st["front_face"], not_fell=not st["fell"],
                 held=w is not None and (t - w["t0"]) >= B2.HOLD_T - 2*self.dt, both_feet_on_top=all(st["on_box"]), feet_past_edge=heel_margin >= 0.0,
                 com_over_box=self.S["edge_x"] + 0.02 <= com[0] <= self.S["box_far_x"] - 0.02, upright=up >= 0.85 and (w is None or w["up_min"] >= 0.8),
                 standing=w is not None and w["zmin"] >= self.h + 0.85*B.z_stand, no_hop=st["hops"] == 0, settled=float(np.linalg.norm(vc)) < 0.1,
                 support=w is not None and w["ft"] <= B2.FOOT_TRAVEL_MAX and w["pd"] <= B2.PELVIS_DRIFT_MAX, envelope=st["overspeed"] <= B2.OVERSPEED_TOL, limits=st["lim_exc"] <= B2.LIM_TOL)
        return dict(valid=bool(all(g.values())), failed=[k for k, v in g.items() if not v], takeoff=st["takeoff"], touch_on=st["touch_on"], td=st.get("td"),
                    heel_margin=float(heel_margin), hops=st["hops"], overspeed=st["overspeed"], lim_exc=st["lim_exc"], t_end=t,
                    window=None if w is None else dict(ft=w["ft"], pd=w["pd"], up_min=w["up_min"], zmin_rel=w["zmin"] - self.h))


def q0_foot_x(B):
    d = B.kd; d.qpos[:] = B.q0; B.fwd(d); return [float(d.xpos[b][0]) for b in B.fb]


def BJ_P_com_velocity(m, d):
    import plant as P
    return P.com_velocity(m, d)


class Model:
    """Planner: a nominal 1 ms BoxEnv (geometry = the plant's: the box position is perceived) with the cost."""
    def __init__(self, pert="nominal"):
        kw = PERT[pert]; geo = {k: v for k, v in kw.items() if k == "box_dx"}
        PERT["_plan"] = geo; self.e = BoxEnv(0.001, "_plan"); self.e.reset(); self.sim_steps = 0

    def cost_tick(self, a, took_off):
        e = self.e; m, d, B = e.m, e.d, e.B
        fz, fz_box, on_box, nonfoot, front, floor = e.contacts(); com = d.subtree_com[1]
        pf = [d.xpos[b] for b in B.fb]; zt = d.xmat[B.tb].reshape(3, 3)[:, 2]; vc = d.qvel[:3]
        c = (W_["feet"]*sum(float(np.sum((pf[i] - e.foot_tgt[i])**2)) for i in range(2)) + W_["com"]*float(np.sum((com - e.com_tgt)**2))
             + W_["sym"]*float((pf[0][0] - pf[1][0])**2 + (pf[0][2] - pf[1][2])**2) + W_["upright"]*float(zt[0]**2 + zt[1]**2)
             + W_["vel"]*float(vc @ vc) + W_["posture"]*float(np.sum((d.qpos[B.qad] - e.q_nom)**2)) + W_["control"]*float(np.sum((ACT_SCALE*a)**2)))
        if nonfoot: c += W_["nonfoot"]
        if front: c += W_["front"]
        if floor and (took_off or com[0] > e.edge): c += W_["floor"]
        return c*CTRL_DT

    def rollout(self, st, act, sp, t0, took_off, horizon=H):
        e = self.e; m, d, B = e.m, e.d, e.B
        mujoco.mj_setState(m, d, st, SPEC); mujoco.mj_forward(m, d); e.act = act.copy(); cost = 0.0; nt = int(round(horizon/CTRL_DT))
        for j in range(nt):
            a = np.clip(sp(t0 + j*CTRL_DT), -4.0, 4.0); e.tgt = e.q_nom + ACT_SCALE*a
            for _ in range(e.nsub): e._substep(count=False)
            self.sim_steps += e.nsub
            if d.xmat[B.tb][8] < 0.3 or d.subtree_com[1][2] < 0.25 or not np.isfinite(d.qpos[2]):
                cost += W_["fall"] + W_["fall_rate"]*(nt - j)*CTRL_DT; break
            cost += self.cost_tick(a, took_off)
        return cost, None


def run_mpc(mode, N, seed, dt, pert="nominal", spline=None):
    """spline: an open-loop jump (offline shooting) executed until touchdown, then the MPC takes over (hybrid)."""
    real = BoxEnv(dt, pert); real.reset(); pl = Model(pert); assert real.m is not pl.e.m
    P = Planner(real.nu, KDT, int(round(H/KDT)) + 1, N, SIGMA, -4.0, 4.0, mode, seed)
    st = np.empty(mujoco.mj_stateSize(real.m, SPEC)); c0 = time.process_time(); k = 0; done = False; log = []
    while not done:
        t = real.s*real.dt
        if spline is not None and real.st["touch_t"] is None:
            a = full_action(real, spline(t))
        else:
            mujoco.mj_getState(real.m, real.d, st, SPEC); act = real.act.copy(); tk = real.st["takeoff_t"] is not None
            if spline is not None and P.nom.t0 == 0.0 and k > 0: P.nom = Spline(real.nu, P.K, KDT, t); P.nom.U[:] = full_action(real, spline(t))   # hand-over warm start
            _, c = P.plan(t, lambda sp: pl.rollout(st, act, sp, t, tk)); a = P.nom(t)
            if k % 25 == 0:
                log.append((round(t, 2), round(c, 3), round(float(real.d.subtree_com[1][0]), 3), round(float(real.d.subtree_com[1][2]), 3)))
                print(f"  t {t:.2f} cost {c:.3f} com {real.d.subtree_com[1].round(3)} took_off {tk} touch {real.st['touch_on']} cpu {time.process_time()-c0:.0f}", flush=True)
        done = real.step(a); k += 1
    g = real.gates()
    return dict(mode=mode, N=N, seed=seed, dt=dt, pert=pert, gates=g, plan_sim_s=pl.sim_steps*0.001, plant_sim_s=real.sim_steps*real.dt, cpu_s=time.process_time() - c0,
                rollouts=P.n_rollouts, log=log, hybrid=spline is not None)


# ------------------------------------------------------------------ offline shooting (sagittal open-loop jump)
NK = 13; TK = 0.1; CH = [("hip_pitch",), ("knee",), ("ankle_pitch",), ("waist_pitch",), ("shoulder_pitch",), ("elbow",)]


def full_action(e, u6):
    a = np.zeros(e.nu)
    for c, keys in enumerate(CH):
        for i, n in enumerate(e.B.names):
            if any(k in n for k in keys): a[i] = u6[c]
    return a


def shoot_spline(x):
    sp = Spline(len(CH), NK, TK, 0.0); sp.U = 4.0*np.asarray(x).reshape(NK, len(CH)); return sp


def shoot_eval(e, pl_cost, x):
    """Open-loop rollout on plant env e; cost = the MPC cost summed over the rollout to touchdown + 0.3 s (cap 2.0 s) + gate terms."""
    sp = shoot_spline(x); e.reset(); cost = 0.0; t = 0.0
    while True:
        a = full_action(e, sp(t)); done = e.step(a); t = e.s*e.dt
        pl_cost.e = e; cost += pl_cost.cost_tick(a, e.st["takeoff_t"] is not None)
        if done or t >= 2.0 or (e.st["touch_t"] is not None and t >= e.st["touch_t"] + 0.3): break
        if e.d.xmat[e.B.tb][8] < 0.3 or e.d.subtree_com[1][2] < 0.25: cost += W_["fall"]; break
    g = e.st; cost += 0.0 if g["takeoff_t"] is not None else 20.0
    cost += 0.0 if g.get("touch_on") == "box" else 20.0
    return cost, dict(took_off=g["takeoff_t"] is not None, touch=g.get("touch_on"), nonfoot=g["nonfoot_box"], front=g["front_face"], t=t)


def run_shoot(seed, iters, pop=16):
    import cma
    os.makedirs(OUT, exist_ok=True); E = {dt: BoxEnv(dt) for dt in (0.001, 0.0005)}; pc = Model.__new__(Model)
    es = cma.CMAEvolutionStrategy(np.zeros(NK*len(CH)), 0.25, dict(bounds=[-1, 1], popsize=pop, seed=seed + 1, verbose=-9))
    best = dict(f=1e9); c0 = time.process_time(); hist = []
    for it in range(iters):
        X = es.ask(); F = []
        for x in X:
            r = {dt: shoot_eval(e, pc, x) for dt, e in E.items()}; f = max(r[dt][0] for dt in r); F.append(f)
            if f < best["f"]: best = dict(f=f, x=list(map(float, x)), it=it, info={str(dt): r[dt][1] for dt in r})
        es.tell(X, F); sim = sum(e.sim_steps*e.dt for e in E.values())
        hist.append(dict(it=it, fmin=float(min(F)), best=best["f"], sim_s=sim, cpu_s=time.process_time() - c0))
        if (it + 1) % 5 == 0: print(f"[bj shoot s{seed}] it {it+1} best {best['f']:.2f} {best['info']} sim {sim:.0f} cpu {time.process_time()-c0:.0f}", flush=True)
        if (it + 1) % 10 == 0 or it + 1 == iters: json.dump(dict(seed=seed, iters=it + 1, pop=pop, best=best, hist=hist), open(f"{OUT}/shoot_s{seed}.json", "w"), indent=1, default=float)
    return best


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); cmd = sys.argv[1]
    if cmd in ("mpc", "hybrid"):
        if cmd == "mpc": mode, N, seed, perts = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(","); sp = None; tag = f"mpc_{mode}_N{N}_s{seed}"
        else:
            src = json.load(open(sys.argv[2])); sp6 = shoot_spline(src["best"]["x"]); mode, N, seed, perts = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6].split(",")
            sp = sp6; tag = f"hybrid_{os.path.basename(sys.argv[2])[:-5]}_{mode}_N{N}_s{seed}"
        dts = [float(x) for x in sys.argv[7 if cmd == "hybrid" else 6].split(",")] if len(sys.argv) > (7 if cmd == "hybrid" else 6) else [0.001, 0.0005]
        fn = f"{OUT}/{tag}.json"; res = json.load(open(fn)) if os.path.exists(fn) else {}
        for pn in perts:
            for dt in dts:
                key = f"{pn}|{dt}"
                if key in res: continue
                r = run_mpc(mode, N, seed, dt, pn, spline=sp); res[key] = r; g = r["gates"]
                print(key, f"valid {g['valid']} failed {g['failed']} takeoff {g['takeoff']} touch {g['touch_on']} plan_sim {r['plan_sim_s']:.0f} cpu {r['cpu_s']:.0f}", flush=True)
                json.dump(res, open(fn, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
    elif cmd == "shoot":
        run_shoot(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 16)
