"""W4 SIM-UNCERTAINTY SWEEP (2026-10-21): a hardware proxy for the verified headline results. Each STORED solution is replayed
(no re-search, no re-tuning) on fresh plants at 1 ms and 0.5 ms, start seeds 0-2, with ONE plant assumption moved at a time
(registered grid below; plus one combined 'corner'). Perturbations act on the true plant only (engine.simu; the controller keeps its
nominal model and its nominal lag assumption). Prediction: results/overnight/W4/PREDICTION_W4.md (committed before the runs).
Usage (from src/):
  python w4_sim_uncertainty.py child <skill> <cond> <dt> <seed>      one replay -> a JSON line
  python w4_sim_uncertainty.py run <workers> [skills] [seeds]         the sweep -> results/overnight/W4/runs.jsonl (resumable)
  python w4_sim_uncertainty.py list                                    the registered grid"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[0]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import os, sys, json, time, subprocess
from concurrent.futures import ThreadPoolExecutor
ROOT = _REPO; PY = os.path.expanduser("~/venvs/wave2-neuron/bin/python")
OUT = f"{ROOT}/results/overnight/W4"; RUNS = f"{OUT}/runs.jsonl"

# ---------------------------------------------------------------- registered grid (one axis at a time about the stored nominal)
SKILLS = {   # skill: nominal plant lag (s) -- the lag the stored solution was built and verified at
    "walk": 0.010, "sprint": 0.010, "boxjump": 0.010, "k2": 0.020, "h2_cube2": 0.010, "h2_cube3": 0.010, "h3_c05": 0.010}
NOISE = {"n1": (0.001, 0.05), "n2": (0.003, 0.15)}     # (sigma_q rad, sigma_qd rad/s) on every robot joint as the controller reads it
AXES = {
    "lag": [0.005, 0.010, 0.015, 0.020, 0.030],          # plant actuator lag (s); the controller keeps its nominal assumption
    "solref": [0.002, 0.004, 0.01, 0.02],                # contact time constant (s), every geom; damping ratio kept
    "fric": [0.6, 0.8, 1.2],                             # friction scale, every geom (floor / feet / pads / objects)
    "mass": [0.9, 1.1],                                  # robot link mass + inertia scale (payloads and objects unchanged)
    "strength": [0.85, 0.9],                             # motor torque limit scale (actuator force range)
    "noise": ["n1", "n2"],                               # joint-state sensor noise levels
}


def conds(skill):
    L = [("nominal", {})] + [(f"{ax}={v}", {ax: v}) for ax, vs in AXES.items() for v in vs]
    L.append(("corner", dict(lag=round(1.5*SKILLS[skill], 4), fric=0.8, mass=1.1, strength=0.9, noise="n1")))
    return L


# ---------------------------------------------------------------- child: one replay
def child(skill, cname, dt, seed):
    cfg = dict(conds(skill))[cname]; lag = cfg.get("lag")
    os.environ["MOVEMENT_START_SEED"] = str(seed); os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, f"{ROOT}/src")
    from engine import simu as SU                      # FIRST: installs the mj_step wrapper before anything captures mj_step
    import numpy as np
    SU.configure(mass=cfg.get("mass", 1.0), fric=cfg.get("fric", 1.0), solref=cfg.get("solref"), strength=cfg.get("strength", 1.0),
                 noise=NOISE[cfg["noise"]] if cfg.get("noise") else None, seed=seed)
    t0 = time.time(); out = dict(skill=skill, cond=cname, dt=dt, seed=seed, cfg=cfg)
    if skill == "walk":
        os.environ.setdefault("SPRINT_LAG", "0.010")
        from engine import walk as W
        g = json.load(open(f"{ROOT}/results/movements/M5_walking/G1/search_v0.75_r2b.json"))
        P = W.Walk(g["robot"], g["v"], g.get("turn", 0.0), g["stride"])
        if lag is not None:
            ro = W.rollout
            def rl(*a, **k): k["lag_plant"] = lag; return ro(*a, **k)
            W.rollout = rl
        SU.wrap_active(W, "rollout"); s = W.summarize(P.run(np.asarray(g["z"]), dt))
        out.update(valid=bool(s["valid"]), value=s["value"], reasons=s["reasons"], metric="v_net m/s", periodic=s["periodic"], per_err=s["per_err"], speed_ok=s["speed_ok"], closure=s["closure"], slip_max=s["slip_max"])
    elif skill == "sprint":
        os.environ.update(SPRINT_LAG="0.010", SPRINT_RATINGS="published", SPRINT_FLIGHTGATE="0.04")
        from engine import sprint as SP, sprint_ceiling as SC
        R = json.load(open(f"{ROOT}/results/sprint/ladder_G1_K1_pub_lag10ms_gate_s2_r1.5.json"))["rungs"][0]
        st = dict(SP.select_stride(SC.body_spec("G1"), float(R["stride"].get("extrapolated_from", 2.0))), extrapolated_from=2.0) if R.get("stride_extrapolated") else None
        P = SP.Sprint("G1", R["v"], stride=st); SP.PLANT_LAG = lag; SU.wrap_active(SP, "rollout")
        s = SP.summarize(P.run(np.asarray(R["z"]), dt))
        out.update(valid=bool(s["valid"]), value=s["value"], reasons=s["reasons"], metric="speed m/s", periodic=s.get("periodic"), act_tau=SP.ACT_TAU, gate=SP.FLIGHT_GATE)
    elif skill == "boxjump":
        from engine import boxjump2 as B2
        import determinism_recheck as DR
        V = json.load(open(f"{ROOT}/results/movements/M3b_box_jump/G1_h020_s10R_gen13/validation_h0.20.json")); u = np.asarray(V["u"], float)
        B2.PLANT_LAG = lag; SU.wrap_active(B2, "rollout")
        o = DR.bj_job(("G1", 0.20, u, dt, {}, seed))
        out.update(valid=bool(o["valid"]), reasons=o.get("failed"), value=None, metric="valid (h 0.20 m)")
    elif skill == "k2":
        os.environ["HC_FRESH"] = "1"
        import determinism_recheck as DR
        DR._offset_setup(seed)
        import k2_lag as K
        from engine import headcarry as HC
        SU.wrap_active(HC, "rollout")
        z0 = json.load(open(f"{ROOT}/results/overnight/K2/refine.json"))["pot_lag20ms"]["z"]; L = SKILLS["k2"] if lag is None else lag
        r = K.job(("g", "head", "pot", 44.0, list(z0), dt, L, K.COMP, True, True, 0.0, None, SKILLS["k2"]/L))[1]   # controller lag model stays 20 ms
        out.update(valid=bool(r.get("valid_slip")), value=r.get("pelvis_drift"), reasons=r.get("reason"), t_held=r.get("t_held"), foot=r.get("foot_travel_max"), metric="pelvis drift m")
    elif skill.startswith("h2_"):
        os.environ["H2_SEED"] = str(seed)
        from engine import verify_h2_physics as V, precision_pinch as PP
        V.OUT = f"{OUT}/h2_tmp/{skill}_{cname}_{dt}_{seed}"; PP.PLANT_LAG = lag; SU.wrap_active(PP, "rollout")
        o = V.run((skill[3:], dt, "nominal")); g = o["builder_gate"]
        out.update(valid=bool(g["ok"]), value=g["slip"], reasons=g["reasons"], lift=g["lift"], indep_slip=o["indep"]["slip_from_lift"], metric="slip m")
    elif skill == "h3_c05":
        from engine import peg_in_hole as PH, precision_pinch as PP
        PP.PLANT_LAG = lag; SU.wrap_active(PH, "rollout")
        r = PH.run_one("c05", np.zeros(PH.NZ), dt, None, seed)
        out.update(valid=bool(r.get("ok")), value=r.get("depth_end_mm"), reasons=r.get("reasons"), F_ins=r.get("F_ins_true_max_N"), metric="insertion depth mm")
    else: raise ValueError(skill)
    import resource
    out.update(secs=round(time.time() - t0, 1), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
               simu=dict(SU.STATS))
    print("JSON" + json.dumps(out, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x) if isinstance(x, (np.floating, np.integer)) else str(x)), flush=True)


def scope_avail_gb():
    try:
        o = subprocess.run(["systemctl", "--user", "show", "claude-movement-law-3351995.scope", "-p", "MemoryAvailable"], capture_output=True, text=True).stdout
        return int(o.strip().split("=")[1])/2**30
    except Exception: return 99.0


def job(a):
    skill, cname, dt, seed = a
    while scope_avail_gb() < 2.0: time.sleep(60)          # per-job guard: never start a ~1.2 GB child into a nearly full scope
    o = subprocess.run(["nice", "-n", "10", PY, os.path.abspath(__file__), "child", skill, cname, str(dt), str(seed)], cwd=f"{ROOT}/src",
                       env=dict(os.environ, OMP_NUM_THREADS="1"), capture_output=True, text=True, timeout=4*3600)
    L = [l for l in o.stdout.splitlines() if l.startswith("JSON")]
    r = json.loads(L[-1][4:]) if L else dict(skill=skill, cond=cname, dt=dt, seed=seed, valid=False, error=o.stderr[-600:])
    with open(RUNS, "a") as f: f.write(json.dumps(r) + "\n")
    print(time.strftime("%H:%M:%S"), skill, cname, dt, seed, r.get("valid"), r.get("value"), str(r.get("reasons"))[:80], r.get("secs"), "s", r.get("maxrss_mb"), "MB", flush=True)
    return r


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "child": child(sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5])); sys.exit()
    if cmd == "list":
        for s in SKILLS: print(s, [c for c, _ in conds(s)])
        sys.exit()
    nw = int(sys.argv[2]); skills = sys.argv[3].split(",") if len(sys.argv) > 3 else list(SKILLS)
    seeds = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, 1, 2]
    os.makedirs(OUT, exist_ok=True)
    done = set()
    if os.path.exists(RUNS):
        for l in open(RUNS):
            r = json.loads(l)
            if "error" not in r: done.add((r["skill"], r["cond"], float(r["dt"]), int(r["seed"])))
    jobs = [(s, c, dt, sd) for sd in seeds for s in skills for c, _ in conds(s) for dt in (0.001, 0.0005) if (s, c, dt, sd) not in done]
    print(len(jobs), "jobs", flush=True)
    with ThreadPoolExecutor(nw) as ex: list(ex.map(job, jobs))
