"""Newton cloth probe follow-up: does slip converge as the numerics tighten (friction regularization eps, VBD iterations),
and does the stiff membrane (M) recover with more iterations? Pre-registration: results/cloth_newton/PREREG.md, section
"Follow-up: numerics convergence". Imports engine.cloth_newton unchanged; only its VBD iteration count is set per config.

usage: PYTHONPATH=src .venv-newton/bin/python src/engine/cloth_newton_followup.py run <config> [<config> ...]
       ... summary
"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import cloth_newton as CN, cloth_substrate as CS

RES = os.path.join(CN.RES, "followup")
TE = ("trap", "enclosure")
CONFIGS = {
    "F4i10": dict(mu=0.8, eps=1e-4, iters=10, grasps=TE), "F4i20": dict(mu=0.8, eps=1e-4, iters=20, grasps=TE),
    "F4i30": dict(mu=0.8, eps=1e-4, iters=30, grasps=TE), "F3i20": dict(mu=0.8, eps=1e-3, iters=20, grasps=TE),
    "F3i30": dict(mu=0.8, eps=1e-3, iters=30, grasps=TE),
    "Mi30": dict(mu=0.8, eps=1e-2, Et=2.0e4, iters=30, grasps=CN.GRASPS), "Mi50": dict(mu=0.8, eps=1e-2, Et=2.0e4, iters=50, grasps=CN.GRASPS)}
# references already run in the battery (10 iterations)
REFS = {"P": dict(eps=1e-2, iters=10, Et=2e3), "E3": dict(eps=1e-3, iters=10, Et=2e3), "M": dict(eps=1e-2, iters=10, Et=2e4)}


def _fn(config, r):
    return os.path.join(RES, config, f"{r['grasp']}_s{r['seed']}_rho{r['density']:.2f}_dt{r['dt']}.json")


def run(config):
    cfg = CONFIGS[config]; CN.ITERATIONS = cfg["iters"]
    cells = [dict(grasp=g, seed=s, density=rho) for g in cfg["grasps"] for rho in CN.DENSITIES for s in CN.SEEDS]
    for dt in sorted(CN.DTS):
        if all(os.path.exists(_fn(config, dict(c, dt=dt))) for c in cells): continue
        out, info = CN.run_batch(cells, dt, dict(mu=cfg["mu"], eps=cfg["eps"], **({"Et": cfg["Et"]} if "Et" in cfg else {})))
        info["iterations"] = cfg["iters"]
        for r in out:
            r["config"] = config; r["iterations"] = cfg["iters"]; r["batch"] = info
            fn = _fn(config, r); os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float)
        os.makedirs(os.path.join(RES, "batches"), exist_ok=True)
        json.dump(info, open(os.path.join(RES, "batches", f"{config}_dt{dt}.json"), "w"), indent=1, default=float)
        print(config, dt, {k: info[k] for k in ("n_worlds", "wall_s", "wall_per_sim_s_per_world", "gpu_mem_peak_mb")}, flush=True)
        for r in out: print(" ", r["grasp"], r["seed"], r["density"], "HOLDS" if r["holds"] else r["fail"], r["slip_hold_mm"], r["slip_hold_material_mm"], flush=True)


def load(config):
    d = os.path.join(RES, config) if config in CONFIGS else os.path.join(CN.RES, config)
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def cost(config):
    d = os.path.join(RES, "batches") if config in CONFIGS else os.path.join(CN.RES, "batches")
    B = {dt: json.load(open(os.path.join(d, f"{config}_dt{dt}.json"))) for dt in CN.DTS if os.path.exists(os.path.join(d, f"{config}_dt{dt}.json"))}
    return {dt: (b["wall_per_sim_s_per_world"], b["wall_s"], b["n_worlds"], b["gpu_mem_peak_mb"]) for dt, b in B.items()}


def med(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 2) if v else None


def summary():
    rows = []; L = []
    for config in ["P", "E3", "F4i10", "F3i20", "F3i30", "F4i20", "F4i30", "M", "Mi30", "Mi50"]:
        R = load(config)
        if not R: continue
        meta = CONFIGS.get(config) or REFS[config]
        for g in CN.GRASPS:
            S = [r for r in R if r["grasp"] == g]
            if not S or (config not in ("M", "Mi30", "Mi50") and g not in TE): continue
            A = [r for r in S if r["clear"] and r["held_contact"]]
            per_dt = {dt: (sum(r["holds"] for r in S if r["dt"] == dt), sum(r["dt"] == dt for r in S)) for dt in CN.DTS}
            rows.append(dict(config=config, eps=meta["eps"], iters=meta["iters"], Et=meta.get("Et", 2e3), grasp=g,
                             holds_1ms=per_dt[0.001], holds_05ms=per_dt[0.0005],
                             wilson_1ms=CS.wilson(*per_dt[0.001]), wilson_05ms=CS.wilson(*per_dt[0.0005]),
                             passes=all(k == n == 8 for k, n in per_dt.values()), aloft=len(A), n=len(S),
                             slip_hand_med=med([r["slip_hold_mm"] for r in A]), slip_mat_med=med([r["slip_hold_material_mm"] for r in A]),
                             slip_mat_lt5=sum(r["slip_hold_material_mm"] is not None and r["slip_hold_material_mm"] < 5 for r in A),
                             extr_hand_med=med([r["extrusion_mm"] for r in A]), extr_mat_med=med([r["extrusion_material_mm"] for r in A]),
                             sustained=sum(bool(r["strain_sustained"]) for r in S), blowups=sum(r["blowup_t"] is not None for r in S),
                             cost=cost(config)))
    L.append("| config | eps | iters | E t | grasp | holds 1 ms [Wilson] | holds 0.5 ms [Wilson] | aloft /16 | slip hand med mm (aloft) | slip material med mm (diag) | material <5 mm | extrusion hand / material med mm | sustained strain | blow-ups | wall s/sim s/world 1 / 0.5 ms |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        c = x["cost"]
        L.append(f"| {x['config']} | {x['eps']:g} | {x['iters']} | {x['Et']:g} | {x['grasp']} | {x['holds_1ms'][0]}/{x['holds_1ms'][1]} {x['wilson_1ms']} | "
                 f"{x['holds_05ms'][0]}/{x['holds_05ms'][1]} {x['wilson_05ms']} | {x['aloft']}/{x['n']} | {x['slip_hand_med']} | {x['slip_mat_med']} | "
                 f"{x['slip_mat_lt5']} | {x['extr_hand_med']} / {x['extr_mat_med']} | {x['sustained']} | {x['blowups']} | "
                 f"{c.get(0.001, ('-',))[0]} / {c.get(0.0005, ('-',))[0]} |")
    md = "\n".join(L); os.makedirs(RES, exist_ok=True)
    open(os.path.join(RES, "summary.md"), "w").write(md + "\n"); json.dump(rows, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=str)
    print(md)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        for c in a[1:]: run(c)
    elif a[0] == "summary":
        summary()
