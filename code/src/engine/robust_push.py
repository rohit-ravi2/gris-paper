"""TRACK W2_robustness_push (2026-10-21): domain-randomised (DR) robust search for the headline skills, one general method.

Method (identical for every skill, no per-task tuning beyond the skill's own registered perturbation classes):
  - objective f(x) = max(nominal score at 1 ms, at 0.5 ms) + 0.5 * sum_i max(0, s_i - that max), over N_TRAIN training draws
    (the same aggregation as the existing M3b robust objective), where the draws are RE-SAMPLED every generation from WIDER
    distributions over the skill's registered perturbation classes (common random numbers within a generation);
  - training draw seeds >= 100000 (gen-indexed); selection set seeds 7001-7006; held-out H sets fixed in PREREG (never trained on);
  - selection: {warm start, best-f, CMA mean} re-scored on nominal both dt + the fixed selection set; the pick is the candidate with the
    nominal valid at both dt and the most selection passes (ties: the skill's nominal score). The warm start is in the pool, so the
    pick is never worse than the start on the selection set;
  - validation: fresh processes / fresh plants at 1 and 0.5 ms, start seeds 0-2, on nominal + the stored P set + the new H set.
Gates, ratings (published), lags (10 / 2 ms per skill) and controllers are untouched.

  python -m engine.robust_push search <skill> <gens> <pop> <workers> <seed> <wall_s> <tag> [x0.json]
  python -m engine.robust_push validate <skill> <cand.json|stored> <workers> <tag>
skills: sprint10 (G1 2.26 gated 10 ms), sprint2 (G1 3.11 gated 2 ms), bjG1 (G1 box 0.20), bjG1h30 (G1 box 0.30), bjH1 (H1 box 0.20)
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import os, sys, json, time
import numpy as np
import faulthandler, signal
faulthandler.register(signal.SIGUSR1, all_threads=True)   # diagnosis: kill -USR1 <pid> dumps every thread stack to stderr (the step log)
ROOT = _REPO; PY = os.path.expanduser("~/venvs/wave2-neuron/bin/python")
OUT = f"{ROOT}/results/robustness_push"
sys.path.insert(0, f"{ROOT}/src")
N_TRAIN = int(os.environ.get("RP_NTRAIN", "4")); SEL_SEEDS = tuple(range(7001, 7007))

SPRINT_SK = {"sprint10": (f"{ROOT}/results/sprint/ladder_G1_K1_pub_lag10ms_gate_s2_r1.5.json", 0, 0.010),
             "sprint2": (f"{ROOT}/results/sprint/ladder_G1_K1_pub_lag2ms_gate_s1_r2.5.json", 0, 0.002)}
BJ_SK = {"bjG1": ("G1", 0.20, f"{ROOT}/results/movements/M3b_box_jump/G1_h020_s10R_gen13/validation_h0.20.json"),
         "bjG1h30": ("G1", 0.30, f"{ROOT}/results/movements/M3b_box_jump/G1_h030_s13/search_h0.30.json"),
         "bjH1": ("H1", 0.20, f"{ROOT}/results/overnight/h1_ratings_fix/boxjump_H1_h020_search_s22R_validation.json")}

# ------------------------------------------------------------------ registered perturbation sets (PREREG; fixed before any run)
SPRINT_P = {"vx": dict(dvx=0.05), "vxm": dict(dvx=-0.05), "qnoise1": dict(qsig=2e-3, qseed=1), "qnoise2": dict(qsig=2e-3, qseed=2),
            "lag125": dict(lagm=1.25), "vy": dict(dvy=0.05), "qn7": dict(qsig=2e-3, qseed=7)}            # stored K1 5 + verifier 2
SPRINT_H = {"H1_vx+0.07": dict(dvx=0.07), "H2_vx-0.07": dict(dvx=-0.07), "H3_vy-0.05": dict(dvy=-0.05),
            "H4_q2mrad_s41": dict(qsig=2e-3, qseed=41), "H5_q2mrad_s42": dict(qsig=2e-3, qseed=42), "H6_lag120": dict(lagm=1.20),
            "H7_vx+0.03_vy+0.03_q1.5_s43": dict(dvx=0.03, dvy=0.03, qsig=1.5e-3, qseed=43), "H8_lag080": dict(lagm=0.80)}
BJ_P = {"P1_param_noise_s11": dict(u_sigma=0.03, useed=11), "P2_param_noise_s12": dict(u_sigma=0.03, useed=12),
        "P3_start_noise_2mrad_box+1cm": dict(start_sigma=0.002, seed=13, box_dx=0.01), "P4_mu0.8_box-1cm": dict(mu_scale=0.8, box_dx=-0.01)}
BJ_H = {"Q1_param_noise_s41": dict(u_sigma=0.03, useed=41), "Q2_param_noise_s42": dict(u_sigma=0.03, useed=42),
        "Q3_start2mrad_s43_box-1cm": dict(start_sigma=0.002, seed=43, box_dx=-0.01), "Q4_mu0.7": dict(mu_scale=0.7),
        "Q5_box+1.5cm": dict(box_dx=0.015), "Q6_lag125": dict(lagm=1.25),
        "Q7_mu0.9_box+0.5cm_start1.5mrad_s44": dict(mu_scale=0.9, box_dx=0.005, start_sigma=0.0015, seed=44)}


def draw_sprint(rng):
    """Training distribution (wider than P/H): each factor active with p 0.5 (at least one)."""
    while True:
        d = {}
        if rng.random() < 0.5: d["dvx"] = float(rng.uniform(-0.10, 0.10))
        if rng.random() < 0.5: d["dvy"] = float(rng.uniform(-0.08, 0.08))
        if rng.random() < 0.5: d["qsig"] = float(rng.uniform(0.5e-3, 3e-3)); d["qseed"] = int(rng.integers(100000, 10**9))
        if rng.random() < 0.5: d["lagm"] = float(rng.choice([0.75, 1.15, 1.35]))
        if d: return d


def draw_bj(rng):
    while True:
        d = {}
        if rng.random() < 0.5: d["u_sigma"] = float(rng.uniform(0.01, 0.04)); d["useed"] = int(rng.integers(100000, 10**9))
        if rng.random() < 0.5: d["start_sigma"] = float(rng.uniform(0.5e-3, 3e-3)); d["seed"] = int(rng.integers(100000, 10**9))
        if rng.random() < 0.5: d["box_dx"] = round(float(rng.uniform(-0.02, 0.02)), 3)
        if rng.random() < 0.5: d["mu_scale"] = round(float(rng.uniform(0.65, 1.0)), 3)
        if rng.random() < 0.5: d["lagm"] = round(float(rng.uniform(0.85, 1.35)), 3)
        if d: return d


# ------------------------------------------------------------------ sprint evaluator (in-process; matched lag = controller + plant)
_SW = {}
def _sprint_env(skill):
    pth, ix, lag = SPRINT_SK[skill]
    os.environ.update(SPRINT_LAG=str(lag), SPRINT_RATINGS="published", SPRINT_FLIGHTGATE="0.04", OMP_NUM_THREADS="1")
    return pth, ix, lag


def _sprint_problem(skill, lagm):
    from engine import sprint as SP, sprint_ceiling as SC
    key = (skill, round(lagm, 4))
    if key not in _SW:
        pth, ix, lag = SPRINT_SK[skill]; R = json.load(open(pth))["rungs"][ix]
        st = dict(SP.select_stride(SC.body_spec("G1"), float(R["stride"].get("extrapolated_from", 2.0))), extrapolated_from=2.0) if R.get("stride_extrapolated") else None
        SP.ACT_TAU = lag*lagm; _SW[key] = SP.Sprint("G1", R["v"], stride=st)
    return _SW[key]


def sprint_run(skill, z, dt, pz):
    from engine import sprint as SP
    pth, ix, lag = SPRINT_SK[skill]; lagm = pz.get("lagm", 1.0); P = _sprint_problem(skill, lagm); SP.ACT_TAU = lag*lagm
    if "_is0" not in _SW: _SW["_is0"] = SP.initial_state
    is0 = _SW["_is0"]
    def initial_state(S, Rr, p):
        q0, v0, ph = is0(S, Rr, p); q0 = np.array(q0, float); v0 = np.array(v0, float)
        v0[0] += pz.get("dvx", 0.0); v0[1] += pz.get("dvy", 0.0)
        if pz.get("qsig"): q0[7:] += pz["qsig"]*np.random.default_rng(pz["qseed"]).standard_normal(len(q0) - 7)
        return q0, v0, ph
    SP.initial_state = initial_state
    try: r = P.run(np.asarray(z, float), dt)
    finally: SP.initial_state = is0; SP.ACT_TAU = lag
    s = SP.summarize(r); return dict(score=float(SP.score(r, P.v)), valid=bool(s["valid"]), value=s["value"], reasons=s["reasons"], fmin=s["flight_min_step"])


# ------------------------------------------------------------------ box-jump evaluator
_BC = {}
def bj_run(robot, h, u, dt, pz, start_seed=0):
    from engine import boxjump as BJ, boxjump2 as B2, core
    u = np.asarray(u, float)
    if pz.get("u_sigma"): u = np.clip(u + np.random.default_rng(pz["useed"]).normal(0, pz["u_sigma"], u.shape), -1, 1)
    kw = {k: pz[k] for k in ("box_dx", "mu_scale") if k in pz}
    n = len(core.standard_jump_clip(robot)["start"]); sn = None
    if pz.get("start_sigma"): sn = np.zeros(n); sn[7:] = np.random.default_rng(pz["seed"]).normal(0, pz["start_sigma"], n - 7)
    if start_seed: sn = (np.zeros(n) if sn is None else sn) + 1e-9*start_seed      # replicate hook (= determinism_recheck.bj_job)
    nominal = not kw and sn is None; key = (robot, h, dt)
    if nominal and key in _BC: S = _BC[key]
    else:
        S = B2.make_plant(robot, h, dt, start_noise=sn, **kw)
        if nominal: _BC[key] = S
    o = B2.rollout(S, B2.par_from(u), lag=B2.LAG*pz.get("lagm", 1.0)); o = B2._clean(o)
    return dict(score=float(B2.score(o, robot, h)), valid=bool(o["valid"]), failed=o["failed"],
                takeoff=o.get("takeoff"), heel_margin=o.get("heel_margin"))


def prebuild_scenes(robot, h, pzs):
    from engine import boxjump as BJ, boxjump2 as B2
    D = B2.geometry(robot)["D"]
    for pz in pzs: BJ.scene(robot, h, D, pz.get("box_dx", 0.0))


def _job(a):
    skill, x, dt, pz, ss = a
    if skill in SPRINT_SK: return sprint_run(skill, x, dt, pz)
    robot, h, _ = BJ_SK[skill]; return bj_run(robot, h, x, dt, pz, ss)


# ------------------------------------------------------------------ warm starts
def warm(skill):
    if skill in SPRINT_SK:
        pth, ix, _ = SPRINT_SK[skill]; return np.asarray(json.load(open(pth))["rungs"][ix]["z"], float)
    w = json.load(open(BJ_SK[skill][2])); return np.asarray(w["best"]["u"] if "best" in w else w["u"], float)


def _agg(sc):
    m = max(sc[:2]); return m + 0.5*sum(max(0.0, c - m) for c in sc[2:])


def search(skill, gens, pop, workers, seed, wall, tag, x0=None, sigma=None):
    import cma, multiprocessing as mp
    if skill in SPRINT_SK: _sprint_env(skill)
    od = f"{OUT}/{tag}"; os.makedirs(od, exist_ok=True); t0 = time.time()
    x0 = warm(skill) if x0 is None else np.asarray(x0, float)
    sigma = sigma or float(os.environ.get("RP_SIGMA", 0.02))
    es = cma.CMAEvolutionStrategy(x0, sigma, dict(bounds=[-1, 1], popsize=pop, seed=seed, verbose=-9))
    draw = draw_sprint if skill in SPRINT_SK else draw_bj; best = dict(f=1e9); hist = []
    with mp.get_context("fork").Pool(workers, maxtasksperchild=int(os.environ.get("RP_MAXTASK", "20"))) as pool:
        for g in range(gens):
            rng = np.random.default_rng(100000 + 1000*seed + g); draws = [draw(rng) for _ in range(N_TRAIN)]
            dts = [float(rng.choice([0.001, 0.0005])) for _ in draws]
            if skill not in SPRINT_SK: prebuild_scenes(*BJ_SK[skill][:2], draws)
            conds = [(0.001, {}), (0.0005, {})] + list(zip(dts, draws)); nc = len(conds)
            X = es.ask(); R = pool.map(_job, [(skill, x, dt, pz, 0) for x in X for (dt, pz) in conds], chunksize=1)
            F = []
            for i, x in enumerate(X):
                rr = R[nc*i:nc*(i + 1)]; f = _agg([r["score"] for r in rr]); F.append(f)
                if f < best["f"]: best = dict(f=f, x=list(map(float, x)), gen=g, nom=rr[:2], ntrain_pass=sum(r["valid"] for r in rr[2:]))
            es.tell(X, F)
            kb = int(np.argmin(F))
            hist.append(dict(gen=g, fmin=float(min(F)), fmed=float(np.median(F)), best=best["f"], secs=time.time() - t0, xgen=list(map(float, X[kb])),
                             gen_train_pass=sum(r["valid"] for r in R[nc*kb + 2:nc*(kb + 1)]), gen_nom_valid=bool(R[nc*kb]["valid"] and R[nc*kb + 1]["valid"]),
                             ntrain_pass_min=[sum(r["valid"] for r in R[nc*i + 2:nc*(i + 1)]) for i in [int(np.argmin(F))]][0],
                             nom_valid_frac=float(np.mean([R[nc*i]["valid"] and R[nc*i + 1]["valid"] for i in range(len(X))])), draws=draws, dts=dts))
            print(f"[{tag}] gen {g} fmin {min(F):.3f} fmed {np.median(F):.2f} best {best['f']:.3f} (gen {best['gen']}, train {best['ntrain_pass']}/{N_TRAIN}) "
                  f"nomvalid {hist[-1]['nom_valid_frac']:.2f} t {time.time() - t0:.0f}s", flush=True)
            json.dump(dict(skill=skill, seed=seed, tag=tag, best=best, mean=list(map(float, es.mean)), x0=list(map(float, x0)), sigma0=sigma,
                           n_train=N_TRAIN, hist=hist), open(f"{od}/search.json", "w"), indent=1, default=float)
            if time.time() - t0 > wall: break
        # selection on the fixed selection set
        cands = {"warm": list(map(float, x0)), "best_f": best["x"], "cma_mean": list(map(float, es.mean))}
        # A2: + up to 3 generation-bests from the last 8 generations (nominal valid; most training passes, then f)
        late = sorted([h for h in hist[-8:] if h.get("gen_nom_valid")], key=lambda h: (-h["gen_train_pass"], h["fmin"]))
        for h in late[:3]: cands[f"gen{h['gen']}"] = h["xgen"]
        sel = [(7001 + i, (draw_sprint if skill in SPRINT_SK else draw_bj)(np.random.default_rng(s))) for i, s in enumerate(SEL_SEEDS)]
        if skill not in SPRINT_SK: prebuild_scenes(*BJ_SK[skill][:2], [p for _, p in sel])
        reps = (0,) if skill in SPRINT_SK else (0, 1, 2)       # A2: box-jump nominal replicated at start seeds 0-2 (1e-9 chaos)
        nn = 2*len(reps); sconds = [(dt, {}, ss) for ss in reps for dt in (0.001, 0.0005)] + [(0.001 if k % 2 else 0.0005, p, 0) for k, (_, p) in enumerate(sel)]
        names = list(cands); R = pool.map(_job, [(skill, cands[n], dt, pz, ss) for n in names for (dt, pz, ss) in sconds], chunksize=1)
    ns = len(sconds); table = {}
    for i, n in enumerate(names):
        rr = R[ns*i:ns*(i + 1)]
        table[n] = dict(nom_valid=bool(all(r["valid"] for r in rr[:nn])), sel_pass=sum(r["valid"] for r in rr[nn:]), nom_score=max(r["score"] for r in rr[:nn]),
                        nom=rr[:nn], sel=rr[nn:])
    pick = sorted(names, key=lambda n: (not table[n]["nom_valid"], -table[n]["sel_pass"], table[n]["nom_score"]))[0]
    out = dict(skill=skill, tag=tag, pick=pick, x=cands[pick], selection=table, sel_draws=sel, cands=cands, secs=time.time() - t0)
    json.dump(out, open(f"{od}/selection.json", "w"), indent=1, default=float)
    print(f"[{tag}] SELECTION " + " ".join(f"{n}: nom {table[n]['nom_valid']} sel {table[n]['sel_pass']}/{len(sel)}" for n in names) + f" -> pick {pick}", flush=True)
    return out


# ------------------------------------------------------------------ validation (fresh process per run, start seeds 0-2)
def _val_child(skill, x_json, dt, pz_json, ss):
    os.environ["MOVEMENT_START_SEED"] = str(ss)
    if skill in SPRINT_SK: _sprint_env(skill)
    x = json.loads(x_json); pz = json.loads(pz_json); r = _job((skill, x, dt, pz, ss))
    if skill in SPRINT_SK:
        import throw as T; r["start_seed"] = T.START_SEED
    print("JSON" + json.dumps(r, default=float))


def _val_job(a):
    import subprocess
    skill, x, dt, name, pz, ss = a
    env = dict(os.environ, OMP_NUM_THREADS="1", MOVEMENT_START_SEED=str(ss))
    o = subprocess.run(["nice", "-n", "10", PY, "-m", "engine.robust_push", "child", skill, json.dumps(list(map(float, x))), str(dt), json.dumps(pz), str(ss)],
                       cwd=f"{ROOT}/src", env=env, capture_output=True, text=True)
    L = [l for l in o.stdout.splitlines() if l.startswith("JSON")]
    return dict(name=name, dt=dt, seed=ss, **(json.loads(L[0][4:]) if L else dict(valid=False, error=o.stderr[-500:])))


def validate(skill, x, workers, tag, seeds=(0, 1, 2)):
    from concurrent.futures import ThreadPoolExecutor
    P, H = (SPRINT_P, SPRINT_H) if skill in SPRINT_SK else (BJ_P, BJ_H)
    sets = [("nominal", {})] + list(P.items()) + list(H.items())
    if skill not in SPRINT_SK: prebuild_scenes(*BJ_SK[skill][:2], [pz for _, pz in sets])
    jobs = [(skill, x, dt, n, pz, s) for s in seeds for (n, pz) in sets for dt in (0.001, 0.0005)]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex: res = list(ex.map(_val_job, jobs))
    summ = {}
    for s in seeds:
        ok = {n: all(r["valid"] for r in res if r["name"] == n and r["seed"] == s) for n, _ in sets}
        vals = [r.get("value") for r in res if r["name"] == "nominal" and r["seed"] == s]
        summ[f"s{s}"] = dict(nominal=ok["nominal"], P=sum(ok[n] for n in P), nP=len(P), H=sum(ok[n] for n in H), nH=len(H), ok=ok, nominal_value=vals)
    out = dict(skill=skill, tag=tag, x=list(map(float, x)), summary=summ, runs=res, secs=time.time() - t0)
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(f"{OUT}/validation_{tag}.json", "w"), indent=1, default=float)
    for k, v in summ.items(): print(f"[{tag}] {k} nominal {v['nominal']} P {v['P']}/{v['nP']} H {v['H']}/{v['nH']} v {v['nominal_value']} fails {[n for n, o in v['ok'].items() if not o]}", flush=True)
    return out


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "child": _val_child(sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5], int(sys.argv[6]))
    elif c == "search":
        sk, gens, pop, wk, seed, wall, tag = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), sys.argv[8]
        x0 = None
        if len(sys.argv) > 9:
            w = json.load(open(sys.argv[9])); x0 = w.get("x") or w["best"]["x"]
        search(sk, gens, pop, wk, seed, wall, tag, x0=x0)
    elif c == "validate":
        sk, src, wk, tag = sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
        x = warm(sk) if src == "stored" else json.load(open(src))["x"]
        validate(sk, x, wk, tag)
