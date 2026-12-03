"""Determinism-fix re-checks (2026-10-21): fresh-process replays at 1 ms and 0.5 ms of quoted results, with the registered
perturbation sets, x start seeds 0-2. Start seed = the explicit 1 nm start offset:
  - movement plants (sprint / walk / walk_headcarry): throw.start_offset = 1e-9 (1 + MOVEMENT_START_SEED);
  - keyframe-start plants with no offset of their own (box jump, K2 head carry): seed 0 = the stored protocol (exact keyframe),
    seed s > 0 adds 1e-9 s to every start qpos (a replicate hook in this script only; no engine change).
Usage (from src/):  python determinism_recheck.py sprint|boxjump|k2 <workers>   -> results/overnight/determinism/<name>.json"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[0]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import os, sys, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = _REPO; PY = os.path.expanduser("~/venvs/wave2-neuron/bin/python")
OUT = f"{ROOT}/results/overnight/determinism"; SEEDS = (0, 1, 2)
sys.path.insert(0, f"{ROOT}/src")

# ------------------------------------------------------------------ sprint (K1): stored 5 + verifier 2 perturbations
SPRINT = [("2.26_gated_10ms", f"{ROOT}/results/sprint/ladder_G1_K1_pub_lag10ms_gate_s2_r1.5.json", 0, 0.010),
          ("3.11_gated_2ms", f"{ROOT}/results/sprint/ladder_G1_K1_pub_lag2ms_gate_s1_r2.5.json", 0, 0.002)]
SPRINT_PERTS = ("none", "vx", "vxm", "qnoise1", "qnoise2", "lag125", "vy", "qn7")


def sprint_child(pth, ix, dt, pert):
    import numpy as np
    from engine import sprint as SP, sprint_ceiling as SC
    import throw as T
    R = json.load(open(pth))["rungs"][ix]
    st = dict(SP.select_stride(SC.body_spec("G1"), float(R["stride"].get("extrapolated_from", 2.0))), extrapolated_from=2.0) if R.get("stride_extrapolated") else None
    _is = SP.initial_state
    def initial_state(S, Rr, p):
        q0, v0, ph = _is(S, Rr, p); q0 = np.array(q0, float); v0 = np.array(v0, float)
        if pert == "vx": v0[0] += 0.05
        if pert == "vxm": v0[0] -= 0.05
        if pert == "vy": v0[1] += 0.05
        if pert.startswith("qnoise"): q0[7:] += 2e-3*np.random.default_rng(int(pert[6:])).standard_normal(len(q0) - 7)
        if pert == "qn7": q0[7:] += 2e-3*np.random.default_rng(7).standard_normal(len(q0) - 7)
        return q0, v0, ph
    SP.initial_state = initial_state
    P = SP.Sprint("G1", R["v"], stride=st); S = P.S[dt]
    s = SP.summarize(P.run(np.asarray(R["z"]), dt))
    print("JSON" + json.dumps(dict(value=s["value"], valid=s["valid"], reasons=s["reasons"], periodic=s["periodic"], fmin=s["flight_min_step"],
                                   start_seed=S["start_seed"], start_offset=S["start_offset"], act_tau=SP.ACT_TAU, gate=SP.FLIGHT_GATE), default=float))


def sprint_job(a):
    name, pth, ix, lag, dt, pert, seed = a
    env = dict(os.environ, SPRINT_LAG=str(lag*1.25 if pert == "lag125" else lag), SPRINT_RATINGS="published", SPRINT_FLIGHTGATE="0.04",
               OMP_NUM_THREADS="1", MOVEMENT_START_SEED=str(seed))
    o = subprocess.run(["nice", "-n", "10", PY, os.path.abspath(__file__), "sprint_child", pth, str(ix), str(dt), pert], cwd=f"{ROOT}/src", env=env, capture_output=True, text=True)
    L = [l for l in o.stdout.splitlines() if l.startswith("JSON")]
    return dict(name=name, dt=dt, pert=pert, seed=seed, **(json.loads(L[0][4:]) if L else dict(error=o.stderr[-400:])))


# ------------------------------------------------------------------ keyframe-start replicate hook
def _offset_setup(seed):
    """seed > 0: every throw.setup / boxjump plant built from the keyframe gets +1e-9 seed on all qpos (fresh copies)."""
    if not seed: return
    import numpy as np, throw as T
    orig = T.setup
    def setup(robot="G1", start=None, **kw):
        if start is None: start = np.array(orig(robot, **kw)["q0"]) + 1e-9*seed
        return orig(robot, start=start, **kw)
    T.setup = setup


def bj_job(a):
    import numpy as np
    robot, h, u, dt, kw, seed = a
    from engine import boxjump as BJ, boxjump2 as B2, core
    if seed:
        orig = BJ.plant
        def plant(robot_, h_, D_, dt_, box_dx=0.0, mu_scale=1.0, start_noise=None):
            n = len(core.standard_jump_clip(robot_)["start"]); sn = np.full(n, 1e-9*seed) + (0 if start_noise is None else start_noise)
            return orig(robot_, h_, D_, dt_, box_dx=box_dx, mu_scale=mu_scale, start_noise=sn)
        BJ.plant = plant
    try: return B2._eval((robot, h, u, dt, kw))
    finally:
        if seed: BJ.plant = orig


def k2_job(a):
    key, obj, mass, z, dt, lag, seed = a
    _offset_setup(seed)
    import k2_ladder as KL
    r = KL.gated((obj, mass, z, dt, lag, True)); return key, dict(t_held=r.get("t_held"), reason=r.get("reason"), foot=r.get("foot_travel_max"), pelvis=r.get("pelvis_drift"), valid=r.get("valid_slip"))


def _pool(fn, jobs, nw):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(nw, maxtasksperchild=1) as p: return p.map(fn, jobs, chunksize=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sprint_child": sprint_child(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]); sys.exit()
    nw = int(sys.argv[2]); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    if cmd == "sprint":
        jobs = [(n, p, ix, lag, dt, pe, s) for s in SEEDS for (n, p, ix, lag) in SPRINT for pe in SPRINT_PERTS for dt in (0.001, 0.0005)]
        with ThreadPoolExecutor(nw) as ex: res = list(ex.map(sprint_job, jobs))
        summ = {}
        for n, *_ in SPRINT:
            for s in SEEDS:
                rr = {(r["pert"], r["dt"]): r for r in res if r["name"] == n and r["seed"] == s}
                ok = {pe: bool(rr[(pe, 0.001)].get("valid") and rr[(pe, 0.0005)].get("valid")) for pe in SPRINT_PERTS}
                summ[f"{n}|s{s}"] = dict(v=[rr[("none", 0.001)].get("value"), rr[("none", 0.0005)].get("value")], nominal=ok["none"],
                                         pass_of_7=sum(ok[pe] for pe in SPRINT_PERTS[1:]), ok=ok)
        json.dump(dict(summary=summ, runs=res, secs=time.time() - t0), open(f"{OUT}/sprint.json", "w"), indent=1, default=float)
    elif cmd == "boxjump":
        import numpy as np
        from engine import boxjump2 as B2
        V = json.load(open(f"{ROOT}/results/movements/M3b_box_jump/G1_h020_s10R_gen13/validation_h0.20.json")); u = np.asarray(V["u"], float)
        conds = [("nominal", u, {})]
        for pz in B2.PERTURB:
            uu = np.clip(u + np.random.default_rng(pz["seed"]).normal(0, pz["u_sigma"], u.shape), -1, 1) if pz.get("u_sigma") else u
            conds.append((pz["name"], uu, {k: pz[k] for k in ("start_sigma", "seed", "box_dx", "mu_scale") if k in pz and not pz.get("u_sigma")}))
        jobs = [("G1", 0.20, uu, dt, kw, s) for s in SEEDS for (_, uu, kw) in conds for dt in (0.001, 0.0005)]
        R = _pool(bj_job, jobs, nw); summ = {}; i = 0; runs = []
        for s in SEEDS:
            ok = {}
            for (nm, _, _) in conds:
                a, b = R[i], R[i + 1]; i += 2; ok[nm] = bool(a["valid"] and b["valid"])
                runs.append(dict(seed=s, name=nm, valid_1ms=a["valid"], valid_05ms=b["valid"], failed_1ms=a["failed"], failed_05ms=b["failed"]))
            summ[f"s{s}"] = dict(nominal=ok["nominal"], pass_of_4=sum(ok[k] for k in ok if k != "nominal"), ok=ok)
        json.dump(dict(summary=summ, runs=runs, stored=dict(nominal=V["nominal"]["valid_both"], n_pass=V["n_pass"]), secs=time.time() - t0), open(f"{OUT}/boxjump_G1_h0.20.json", "w"), indent=1, default=float)
    elif cmd == "k2":
        import numpy as np
        R0 = json.load(open(f"{ROOT}/results/overnight/K2/refine.json"))["pot_lag20ms"]; z0 = np.asarray(R0["z"])
        rng = np.random.default_rng(20261018); zs = [("nom", z0)] + [(f"d{i}", np.clip(z0 + 0.03*rng.standard_normal(z0.size), -1, 1)) for i in range(3)]
        rA = np.random.default_rng(4242); zs += [(f"v{i}", np.clip(z0 + 0.03*rA.standard_normal(z0.size), -1, 1)) for i in range(2)]
        jobs = [(f"s{s}|{t}|{dt}", "pot", 44.0, z.tolist(), dt, 0.020, s) for s in SEEDS for t, z in zs for dt in (0.001, 0.0005)]
        res = dict(_pool(k2_job, jobs, nw)); summ = {}
        for s in SEEDS:
            ok = {t: bool(res[f"s{s}|{t}|0.001"]["valid"] and res[f"s{s}|{t}|0.0005"]["valid"]) for t, _ in zs}
            summ[f"s{s}"] = dict(nominal=ok["nom"], builder_draws_of_3=sum(ok[f"d{i}"] for i in range(3)), verifier_draws_of_2=sum(ok[f"v{i}"] for i in range(2)), ok=ok)
        json.dump(dict(summary=summ, runs=res, stored_nominal=[R0["r1"]["pelvis_drift"], R0["r05"]["pelvis_drift"]], secs=time.time() - t0), open(f"{OUT}/k2_pot44_lag20.json", "w"), indent=1, default=float)
    print(json.dumps(json.load(open(sorted([f"{OUT}/{f}" for f in os.listdir(OUT)], key=os.path.getmtime)[-1]))["summary"], indent=0, default=float)[:3000])
