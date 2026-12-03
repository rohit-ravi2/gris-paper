"""G1 max-speed throw by MPC / trajectory optimisation, no demonstrations (track W1_mpc_baseline).
Plant, gates and score: baselines.throw_env.ThrowEnv (a verified copy of throw.rollout's inner loop on the hard-rule plant:
published ratings, 10 ms lag, droop, back-EMF brake; stance / non-foot / fall / overspeed / energy / cone gates).
COST = the gates only (no new term): a rollout's value is max over its 10 ms release ticks (t >= 0.15 s) of
  speed if every gate passes, else -(2 + graded violation)   (the RL baseline's reward; throw.penalty's grading).
  mpc   : receding (shrinking) horizon to the 0.8 s release limit; replan every 20 ms; knots every 0.08 s over the 17 activation
          offsets (the construction's knot space); release when the best plan's best release tick is now.
          The planner's model is a separate nominal 1 ms ThrowEnv (never perturbed); its state is synced from the plant each replan.
  shoot : offline direct shooting: CMA-ES over 17 x 10 activation knots (0..0.8 s) + release time, x0 = hold (no prior), sigma 0.25,
          worse-of-two-dt score on fresh plants (the construction's protocol minus its wind-up prior).
usage: mpc_throw.py mpc <ps|mppi> <N> <seed> [perts] [iters per replan]   |   mpc_throw.py shoot <seed> <iters> [pop]   |   mpc_throw.py replay <shoot json> [perts]"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, mujoco
import throw as T
from baselines import hr_plant as HP
from baselines.throw_env import ThrowEnv
from baselines.mpc_core import Planner, Spline

OUT = f"{_REPO}/results/baselines/mpc/throw"
KDT = 0.08; REPLAN = 0.020; SIGMA = 0.25; NT = 17
SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
PLAN_DT = os.environ.get("MPC_PLAN_DT", "1ms")
ATTRS = ["W_act", "W_con", "W_pas", "nonfoot", "stance_lost", "peak_grf", "z0", "overspeed", "E0", "start_qdot", "yaw0"]
PERTS = ["nominal", "mass1", "mass2", "mu0.7", "lag+25%"]


def perturb(S, name):
    """baselines.perturb_throw.perturb, verbatim (copied to avoid its torch import)."""
    m = S["m"]; saved = (m.body_mass.copy(), m.body_inertia.copy(), m.geom_friction.copy(), T.LAG_TAU)
    if name.startswith("mass"):
        rng = np.random.default_rng(int(name[-1])); f = np.clip(rng.normal(1.0, 0.05, m.nbody), 0.9, 1.1)
        for b in S["robot_bodies"]: m.body_mass[b] *= f[b]; m.body_inertia[b] *= f[b]
        mujoco.mj_setConst(m, mujoco.MjData(m))
    elif name == "mu0.7":
        g = [S["floor"]] + sorted(S["foot_geoms"]); m.geom_friction[g, 0] = 0.7
    elif name == "lag+25%": T.LAG_TAU = HP.LAG*1.25
    return saved


def restore(S, saved):
    m = S["m"]; m.body_mass[:], m.body_inertia[:], m.geom_friction[:] = saved[0], saved[1], saved[2]; T.LAG_TAU = saved[3]; mujoco.mj_setConst(m, mujoco.MjData(m))


def env(dt, pad=0):
    """Fresh ThrowEnv; pad > 0 builds a distinct plant copy (1e-9 start offset differs) so the planner never shares the plant's model."""
    if pad:
        e = ThrowEnv.__new__(ThrowEnv); task, dem = HP.throw_task()
        for i in range(pad): task._plants[("pad", i)] = None
        orig = HP.throw_task; HP.throw_task = lambda: (task, dem)
        try: ThrowEnv.__init__(e, dt, fresh=True)
        finally: HP.throw_task = orig
        return e
    return ThrowEnv(dt, fresh=True)


def value(r):
    return r["speed"] if r["valid"] else -(2.0 + ThrowEnv.violation(r))


def sync(pl, real, st):
    mujoco.mj_setState(pl.m, pl.d, st, SPEC); mujoco.mj_forward(pl.m, pl.d)
    for a in ATTRS: setattr(pl, a, getattr(real, a))
    r = real.dt/pl.dt; pl.act = real.act.copy(); pl.run_unl = list(real.run_unl); pl.s = int(round(real.s*r)); pl.n_unl = int(round(real.n_unl*r))


def plan_rollout(pl, real, st, sp):
    """Planner rollout from the plant's current state under spline sp. Returns (cost, info)."""
    sync(pl, real, st); best = -1e9; tb = None
    while True:
        t = pl.s*pl.dt
        if t >= T.T_REL_MIN - 1e-9:
            v = value(pl.release())
            if v > best: best, tb = v, t
        if t >= T.HOR - 1e-9: break
        cmd = pl.a_hold + np.clip(sp(t), -1.0, 1.0)
        for _ in range(pl.nsub): pl._substep(cmd)
        if pl.stance_lost or pl.nonfoot or pl.overspeed > T.OVERSPEED_TOL or float(pl.d.subtree_com[0][2]) < pl.z0 - 0.25:
            v = value(pl.release())
            if v > best: best, tb = v, pl.s*pl.dt
            break
    return -best, dict(t_rel=tb, v=best)


def run_mpc(mode, N, seed, dt, pert="nominal", iters=1):
    pdt = dt if PLAN_DT == "match" else 0.001             # registered: planner at 1 ms on every plant; 'match' (disclosed variant): planner dt = plant dt
    pl = env(pdt, pad=20); pl.reset(); real = env(dt); assert real.m is not pl.m
    sv = perturb(real.S, pert)
    try:
        real.reset(); P = Planner(NT, KDT, int(math.ceil(T.HOR/KDT)) + 1, N, SIGMA, -1.0, 1.0, mode, seed)
        c0 = time.process_time(); st = np.empty(mujoco.mj_stateSize(real.m, SPEC)); t_rel = None; nplan = 0; log = []; done = False; info = None
        while not done:
            t = real.s*real.dt
            if real.s % int(round(REPLAN/real.dt)) == 0:
                mujoco.mj_getState(real.m, real.d, st, SPEC)
                K = int(math.ceil(max(T.HOR - t, KDT)/KDT)) + 1
                pi, c = P.plan(t, lambda sp: plan_rollout(pl, real, st, sp), K=K, iters=iters); t_rel = pi["t_rel"]; nplan += 1
                log.append((round(t, 3), round(-c, 3), t_rel))
            a = np.concatenate([P.nom(t), [1.0 if (t_rel is not None and t >= t_rel - 1e-9) else -1.0]])
            _, rew, done, info = real.step(a)
    finally:
        restore(real.S, sv); T.LAG_TAU = HP.LAG
    return dict(mode=mode, N=N, iters=iters, seed=seed, dt=dt, plan_dt=pdt, pert=pert, speed=info["speed"], valid=bool(info["valid"]), reasons=info["reasons"], t_rel=info["t_rel"],
                elev=info["elev"], az=info["az"], overspeed=info["overspeed"], plan_sim_s=pl.sim_steps*pl.dt, plant_sim_s=real.sim_steps*real.dt,
                cpu_s=time.process_time() - c0, n_plan=nplan, rollouts=P.n_rollouts, log=log)


# ------------------------------------------------------------------ offline direct shooting
NK = 10; TK = T.HOR/(NK - 1)


def shoot_rollout(e, x):
    """Open-loop: activation knots x[:170] (17 x 10 over 0..0.8 s, linear), release time from x[170] in [-1, 1] -> [0.15, 0.8] s."""
    sp = Spline(NT, NK, TK, 0.0); sp.U = np.asarray(x[:NT*NK]).reshape(NK, NT)
    t_rel = T.T_REL_MIN + 0.5*(float(np.clip(x[-1], -1, 1)) + 1.0)*(T.HOR - T.T_REL_MIN); t_rel = round(t_rel/0.01)*0.01
    e.reset(); done = False; n0 = e.sim_steps
    while not done:
        t = e.s*e.dt; a = np.concatenate([np.clip(sp(t), -1, 1), [1.0 if t >= t_rel - 1e-9 else -1.0]]); _, _, done, info = e.step(a)
    return info, (e.sim_steps - n0)*e.dt


SIM_1X = 2227.0     # the construction's measured 1x simulated seconds (budget.json mean)


def run_shoot(seed, iters, pop=16, sim_max=None):
    """iters CMA iterations, or (sim_max given) until sim_max simulated seconds; snapshots at 150 it (= the construction's 2400 evals)
    and at 0.5x / 1x / 2x of its simulated seconds (invalid rollouts stop early, so equal evals != equal simulated time)."""
    import cma
    os.makedirs(OUT, exist_ok=True); E = {dt: env(dt) for dt in (0.001, 0.0005)}; assert E[0.001].m is not E[0.0005].m
    es = cma.CMAEvolutionStrategy(np.zeros(NT*NK + 1), SIGMA, dict(bounds=[-1, 1], popsize=pop, seed=seed + 1, verbose=-9))
    best = dict(f=1e9); sim = 0.0; c0 = time.process_time(); hist = []; snaps = {}
    for it in range(iters):
        X = es.ask(); F = []
        for x in X:
            r = {}
            for dt, e in E.items(): r[dt], s_ = shoot_rollout(e, x); sim += s_
            f = -min(value(r[0.001]), value(r[0.0005])); F.append(f)
            if f < best["f"]: best = dict(f=f, x=list(map(float, x)), it=it, sim_s=sim, cpu_s=time.process_time() - c0, r1=r[0.001], r05=r[0.0005])
        es.tell(X, F); hist.append(dict(it=it, fmin=float(min(F)), best=-best["f"], sim_s=sim, cpu_s=time.process_time() - c0))
        if (it + 1) % 10 == 0: print(f"[shoot s{seed}] it {it+1} best {-best['f']:.2f} sim {sim:.0f} cpu {time.process_time()-c0:.0f}", flush=True)
        if it + 1 in (75, 150, 300, 450, 600): snaps[str(it + 1)] = dict(best=-best["f"], x=best["x"], sim_s=sim, cpu_s=time.process_time() - c0)
        for fx in (0.5, 1.0, 2.0):
            if sim >= fx*SIM_1X and f"sim{fx}x" not in snaps: snaps[f"sim{fx}x"] = dict(best=-best["f"], x=best["x"], sim_s=sim, cpu_s=time.process_time() - c0, it=it + 1)
        stop = (sim_max is not None and sim >= sim_max) or (sim_max is None and it + 1 == iters)
        if (it + 1) % 25 == 0 or stop:
            json.dump(dict(seed=seed, iters=it + 1, pop=pop, sigma=SIGMA, best=best, hist=hist, snaps=snaps), open(f"{OUT}/shoot_s{seed}.json", "w"), indent=1, default=float)
        if stop: break
    return best


def replay_shoot(path, perts):
    j = json.load(open(path)); out = {}
    for tag, x in [("final", j["best"]["x"])] + [(f"it{k}", v["x"]) for k, v in j["snaps"].items()]:
        res = {}
        for pn in perts:
            res[pn] = {}
            for dt in (0.001, 0.0005):
                e = env(dt); sv = perturb(e.S, pn)
                try: r, _ = shoot_rollout(e, x)
                finally: restore(e.S, sv); T.LAG_TAU = HP.LAG
                res[pn][str(dt)] = dict(v=round(r["speed"], 3), ok=bool(r["valid"]), reasons=r["reasons"])
        okp = [all(res[pn][d]["ok"] for d in res[pn]) for pn in perts if pn != "nominal"]
        out[tag] = dict(res=res, nominal_ok=all(res["nominal"][d]["ok"] for d in res["nominal"]), n_ok=int(sum(okp)), robust=bool(sum(okp) >= 3))
        print(tag, out[tag]["nominal_ok"], res["nominal"]["0.001"]["v"], out[tag]["n_ok"], flush=True)
    return out


if __name__ == "__main__":
    T.LAG_TAU = HP.LAG; os.makedirs(OUT, exist_ok=True); cmd = sys.argv[1]
    if cmd == "mpc":
        mode, N, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); perts = sys.argv[5].split(",") if len(sys.argv) > 5 else ["nominal"]
        iters = int(sys.argv[6]) if len(sys.argv) > 6 else 1
        fn = f"{OUT}/mpc_{mode}_N{N}_I{iters}_s{seed}{'_pdtmatch' if PLAN_DT == 'match' else ''}.json"; res = json.load(open(fn)) if os.path.exists(fn) else {}
        for pn in perts:
            for dt in (0.001, 0.0005):
                k = f"{pn}|{dt}"
                if k in res: continue
                r = run_mpc(mode, N, seed, dt, pn, iters); res[k] = r
                print(k, f"v {r['speed']:.2f} valid {r['valid']} {r['reasons']} t_rel {r['t_rel']:.3f} plan_sim {r['plan_sim_s']:.0f} cpu {r['cpu_s']:.0f}", flush=True)
                json.dump(res, open(fn, "w"), indent=1, default=float)
    elif cmd == "shoot":
        if sys.argv[3].startswith("sim"): run_shoot(int(sys.argv[2]), 10**6, 16, sim_max=float(sys.argv[3][3:])*SIM_1X)   # e.g. sim2 = until 2x sim time
        else: run_shoot(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 16)
    elif cmd == "replay":
        perts = sys.argv[3].split(",") if len(sys.argv) > 3 else PERTS
        o = replay_shoot(sys.argv[2], perts); json.dump(o, open(sys.argv[2].replace(".json", "_replay.json"), "w"), indent=1, default=float)
