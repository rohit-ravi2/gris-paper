"""G1 walking at 0.75 m/s by sampling MPC, no demonstrations (track W1_mpc_baseline).
PLANT + GATES: baselines.walk_env.WalkEnv(full_gates=True) = the M5 plant (sprint.plant G1, published ratings, 10 ms lag, STOCK_CONTACT)
  with the M5 gate block (>= 10 periodic strides, speed +-5 %, slip <= 2 cm, DS >= 20 ms, no flight, heading, no fall / non-foot,
  overspeed, energy). Start: the settled stance at rest (the construction starts from its scaffold's mid-stance moving state).
ACTION: the RL baseline's: 21 joint-target offsets (0.25 rad x a, |a| <= 4) tracked at 1 kHz by the unitree_rl_gym G1 PD gains on
  top of the gravity-holding activation, then the plant's 10 ms lag, droop and back-EMF brake.
PLANNER: PS or MPPI (mpc_core), horizon 0.5 s, knots every 0.1 s, replan every 20 ms, sigma 0.5 (0.125 rad), N samples;
  its model is a separate nominal 1 ms M5 plant (uid 0; never perturbed, never told about a shove), synced from the plant each replan.
COST (MJPC Humanoid-Walk-style residuals, weights fixed a priori; evaluated every 20 ms over the horizon), all listed here:
  height 10 (pelvis z - z0)^2; speed 5 (vx - 0.75)^2 + 5 vy^2 (heading frame); balance 1 |capture point - feet midpoint - (0.75/w0, 0)|^2 (xy);
  upright 5 (torso z-axis xy)^2; face-forward 2 yaw^2; posture 0.05 |q - q_nom|^2; control 0.01 |0.25 a|^2;
  gate penalties: fall (z < 0.6 z0, |roll|/|pitch| > 0.7) 100 + 10/s of horizon lost (rollout stops); non-foot floor contact 50; both feet
  unloaded (flight) 5 per tick.
usage: mpc_walk.py <ps|mppi> <N> <seed> <pert[,pert..]> [dt list]  -> results/baselines/mpc/walk/walk_<mode>_N<N>_s<seed>.json"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import os, sys, json, time, math
os.environ.setdefault("SPRINT_LAG", "0.010"); os.environ.setdefault("SPRINT_RATINGS", "published"); os.environ.setdefault("STOCK_CONTACT", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import branch_i as BI
from engine import walk as W, sprint as SP
from baselines.walk_env import WalkEnv, V_DES, ACT_SCALE, CTRL_DT
from baselines.mpc_core import Planner

OUT = f"{_REPO}/results/baselines/mpc/walk"
H = 0.5; KDT = 0.1; REPLAN = 0.020; SIGMA = 0.5; T_RUN = 14.0; T_RUN_SHOVE = 18.0; G = 9.81
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
LAG = SP.ACT_TAU; TC = 0.8          # M5 G1 0.75 gait cycle Tc = 2 T = 0.8 s (stride json); F4's shove at cycle 4.90 -> t = 3.92 s
PERT = {   # walk.PERTURB's fresh set F1-F4 (the construction's robustness label), translated to a start-at-rest controller
    "F1": dict(noise=(9001, 0.02, 0.04), lag_plant=1.15*LAG), "F2": dict(mass_noise=(9002, 0.05)),
    "F3": dict(noise=(9003, 0.02, -0.04), friction=0.7), "F4": dict(shove=(0.0, 0.1, 4.90*TC, 0.2)), "nominal": {}}
V_T = float(os.environ.get("MPC_WALK_V", V_DES))   # cost's speed target (0 = the standing-balance diagnostic; gates still judge 0.75)
W_ = dict(height=10.0, speed=5.0, lat=5.0, balance=1.0, upright=5.0, yaw=2.0, posture=0.05, control=0.01, fall=100.0, fall_rate=10.0, nonfoot=50.0, flight=5.0)


class Model:
    """The planner's lean copy of WalkEnv's actuation path (identical arithmetic) + the residual cost."""
    def __init__(self):
        self.e = WalkEnv(0.001, full_gates=False); self.e.reset(); e = self.e
        self.m, self.d = e.m, e.d; self.sim_steps = 0
        self.w0 = math.sqrt(G/max(0.3, float(e.d.subtree_com[1][2])))
        self.torso = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    def loads(self):
        e, m, d = self.e, self.m, self.d; ff = [0.0, 0.0]; nonfoot = False; fv = e._fv
        for ci in range(d.ncon):
            g1, g2 = d.contact.geom[ci]
            if e.floor not in (g1, g2): continue
            o = g2 if g1 == e.floor else g1; k = e.gclass[o]
            if k < 2: mujoco.mj_contactForce(m, d, ci, fv); ff[k] += fv[0]
            elif k == 2: nonfoot = True
        return ff, nonfoot

    def rollout(self, st, act, sp, t0):
        e, m, d = self.e, self.m, self.d; J = e.S["jarr"]
        mujoco.mj_setState(m, d, st, SPEC); d.xfrc_applied[:] = 0; mujoco.mj_forward(m, d); e.act = act.copy()
        cost = 0.0; nt = int(round(H/CTRL_DT))
        for j in range(nt):
            t = t0 + j*CTRL_DT; a = np.clip(sp(t), -4.0, 4.0); e.q_tgt = e.q_nom + ACT_SCALE*a
            for _ in range(e.nsub):
                qn = d.qpos[J["qad"]]; wv = d.qvel[J["dof"]]
                cmd = e.a_hold + (e.kp*(e.q_tgt - qn) - e.kd*wv)/e.tau_v
                e.act += e.alpha*(cmd - e.act)
                frac = np.maximum(0.0, 1.0 - np.abs(wv)/e.om_v); hi = np.where(wv > 0, e.tau_v*frac, e.tau_v); lo = np.where(wv < 0, e.tau_v*frac, e.tau_v)
                d.ctrl[J["aid"]] = np.clip(e.act*e.tau_v, -lo, hi); BI.backemf_brake(m, d, e.S); mujoco.mj_step(m, d)
            self.sim_steps += e.nsub
            rr, pp, yy = W.rpy_mat(d.xmat[1].reshape(3, 3))
            if d.qpos[2] < 0.6*e.z0 or abs(rr) > 0.7 or abs(pp) > 0.7 or not np.isfinite(d.qpos[2]):
                cost += W_["fall"] + W_["fall_rate"]*(nt - j)*CTRL_DT; break
            cost += self.residual(a, yy)
        return cost, None

    def residual(self, a, yy):
        e, m, d = self.e, self.m, self.d
        mujoco.mj_subtreeVel(m, d); R = W.rotz(yy).T; v = R @ d.subtree_linvel[1]; com = d.subtree_com[1]
        ff, nonfoot = self.loads(); fm = 0.5*(d.xpos[e.fb[0]][:2] + d.xpos[e.fb[1]][:2])
        cp = com[:2] + d.subtree_linvel[1][:2]/self.w0; bal = R[:2, :2] @ (cp - fm) - np.array([V_T/self.w0, 0.0])
        zt = d.xmat[self.torso].reshape(3, 3)[:, 2]
        c = (W_["height"]*(d.qpos[2] - e.z0)**2 + W_["speed"]*(v[0] - V_T)**2 + W_["lat"]*v[1]**2 + W_["balance"]*float(bal @ bal)
             + W_["upright"]*float(zt[0]**2 + zt[1]**2) + W_["yaw"]*yy**2 + W_["posture"]*float(np.sum((d.qpos[e.S["jarr"]["qad"]] - e.q_nom)**2))
             + W_["control"]*float(np.sum((ACT_SCALE*a)**2)))
        if nonfoot: c += W_["nonfoot"]
        if ff[0] < 1.0 and ff[1] < 1.0: c += W_["flight"]
        return c*CTRL_DT


def apply_pert(real, name):
    kw = PERT[name]; m = real.m; S = real.S
    if "mass_noise" in kw:
        sd_seed, sd = kw["mass_noise"]; f = np.clip(np.random.default_rng(sd_seed).normal(1.0, sd, m.nbody), 1 - 2*sd, 1 + 2*sd)
        for b in S["robot_bodies"]: m.body_mass[b] *= f[b]; m.body_inertia[b] *= f[b]
        mujoco.mj_setConst(m, mujoco.MjData(m))
    if "friction" in kw:
        g = [S["floor"]] + sorted(S["foot_geoms"]); m.geom_friction[g, 0] = kw["friction"]
    return kw


GSCALE = os.environ.get("MPC_WALK_GSCALE", "1")   # registered: x1 (the RL baseline's unitree gains). 'rule' (disclosed variant, same rule as the box jump):
                                                   # the smallest half-step scale with 2 kp_ankle >= M g z_com (the servo holds the settled stance statically)


def gscale(e):
    if GSCALE != "rule": return float(GSCALE)
    return math.ceil(2.0*float(e.m.body_subtreemass[1])*G*float(e.d.subtree_com[1][2])/(2.0*40.0))/2.0


def run(mode, N, seed, dt, pert="nominal"):
    real = WalkEnv(dt, full_gates=True, horizon=1e9); pl = Model(); assert real.m is not pl.m
    gs = gscale(pl.e)
    for e_ in (real, pl.e): e_.kp = e_.kp*gs; e_.kd = e_.kd*gs
    m0 = (real.m.body_mass.copy(), real.m.body_inertia.copy(), real.m.geom_friction.copy())
    kw = apply_pert(real, pert); shove = kw.get("shove"); T_end = T_RUN_SHOVE if shove else T_RUN
    try:
        real.reset()
        if "lag_plant" in kw: real.alpha = 1.0 - np.exp(-dt/kw["lag_plant"])
        if "noise" in kw:
            sd_seed, qsd, vx = kw["noise"]; rng = np.random.default_rng(sd_seed); J = real.S["jarr"]
            real.d.qpos[J["qad"]] += rng.normal(0, qsd, len(J["qad"])); real.d.qvel[0] += vx; mujoco.mj_forward(real.m, real.d)
        P = Planner(real.nT, KDT, int(round(H/KDT)) + 1, N, SIGMA, -4.0, 4.0, mode, seed)
        st = np.empty(mujoco.mj_stateSize(real.m, SPEC)); c0 = time.process_time(); nrep = int(round(REPLAN/CTRL_DT)); k = 0; log = []; done = False
        while not done:
            t = real.s*real.dt
            if shove: real.d.xfrc_applied[1, :3] = np.array([shove[0], shove[1], 0.0])*real.Mg if shove[2] - 1e-9 <= t < shove[2] + shove[3] - 1e-9 else 0.0
            if k % nrep == 0:
                mujoco.mj_getState(real.m, real.d, st, SPEC); act = real.act.copy()
                _, c = P.plan(t, lambda sp: pl.rollout(st, act, sp, t));
                if k % 50 == 0:
                    log.append((round(t, 2), round(c, 3), round(float(real.d.qpos[0]), 3), round(float(real.d.qpos[2]), 3)))
                    print(f"  t {t:.2f} cost {c:.3f} x {real.d.qpos[0]:.2f} z {real.d.qpos[2]:.3f} cpu {time.process_time()-c0:.0f}", flush=True)
            _, _, done, info = real.step(P.nom(t)); k += 1
            if real.s*real.dt >= T_end - 1e-9 and not done: done = True; info = real.gates()
        if shove and "ENERGY_CLOSURE" in info["reasons"]: info["reasons"].remove("ENERGY_CLOSURE"); info["energy_note"] = "shove work untracked (walk.py sets ctol = inf)"
        info["valid"] = (not info["reasons"]) and info["periodic"] and info["speed_ok"]
    finally:
        real.m.body_mass[:], real.m.body_inertia[:], real.m.geom_friction[:] = m0; mujoco.mj_setConst(real.m, mujoco.MjData(real.m))
    return dict(mode=mode, N=N, seed=seed, dt=dt, pert=pert, gscale=gs, gates=info, plan_sim_s=pl.sim_steps*0.001, plant_sim_s=real.s*real.dt,
                cpu_s=time.process_time() - c0, rollouts=P.n_rollouts, log=log)


if __name__ == "__main__":
    mode, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); perts = sys.argv[4].split(",") if len(sys.argv) > 4 else ["nominal"]
    dts = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0.001, 0.0005]
    if len(sys.argv) > 6: T_RUN = float(sys.argv[6])
    os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/walk_{mode}_N{N}_s{seed}{'' if GSCALE == '1' else '_g' + GSCALE}{'' if V_T == V_DES else f'_v{V_T:g}'}.json"; res = json.load(open(fn)) if os.path.exists(fn) else {}
    for pn in perts:
        for dt in dts:
            key = f"{pn}|{dt}"
            if key in res: continue
            r = run(mode, N, seed, dt, pn); res[key] = r; g = r["gates"]
            print(key, f"valid {g['valid']} {g['reasons']} periodic {g['per_n']} v {g['value']:.3f} mean_vx {g['mean_vx']:.3f} t_run {g['t_run']:.2f} slip {g['slip_max']:.3f} "
                  f"plan_sim {r['plan_sim_s']:.0f} cpu {r['cpu_s']:.0f}", flush=True)
            json.dump(res, open(fn, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
