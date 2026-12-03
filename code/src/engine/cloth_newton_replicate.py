"""Newton cloth probe, replication: enclosure at eps 1e-3 with 30 / 40 / 50 VBD iterations on fresh seeds 4-11, two
replicate launches per cell (GPU runs are non-deterministic), a mu 0.6 sensitivity row, and trap at 40 iterations as a
diagnostic. Pre-registration: results/cloth_newton/PREREG.md, section "Replication". Imports engine.cloth_newton unchanged.

usage: PYTHONPATH=src .venv-newton/bin/python src/engine/cloth_newton_replicate.py run <config> [...]
       ... summary
"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import cloth_newton as CN, cloth_substrate as CS

RES = os.path.join(CN.RES, "replicate")
SEEDS = tuple(range(4, 12))
CONFIGS = {"R30": dict(grasp="enclosure", mu=0.8, eps=1e-3, iters=30, reps=("A", "B")),
           "R40": dict(grasp="enclosure", mu=0.8, eps=1e-3, iters=40, reps=("A", "B")),
           "R50": dict(grasp="enclosure", mu=0.8, eps=1e-3, iters=50, reps=("A", "B")),
           "R40mu06": dict(grasp="enclosure", mu=0.6, eps=1e-3, iters=40, reps=("A", "B")),
           "T40": dict(grasp="trap", mu=0.8, eps=1e-3, iters=40, reps=("A",)),
           "R30fix": dict(grasp="enclosure", mu=0.8, eps=1e-3, iters=30, reps=("A", "B"), rigid_contact_max=20000)}


def _patch_rigid_contact_max(n):
    """Instrument check (PREREG amendment): cloth_newton.run_batch builds newton.CollisionPipeline without rigid_contact_max,
    whose global body-body buffer (1000) overflowed. Wrap the class so run_batch's pipeline gets n (cloth_newton unchanged)."""
    import newton
    base = getattr(newton.CollisionPipeline, "_orig", newton.CollisionPipeline)
    class CP(base):
        _orig = base
        def __init__(self, model, *a, **k):
            k.setdefault("rigid_contact_max", n); super().__init__(model, *a, **k)
    newton.CollisionPipeline = CP


def cells(config):
    return [dict(grasp=CONFIGS[config]["grasp"], seed=s, density=rho) for rho in CN.DENSITIES for s in SEEDS]


def _fn(config, rep, r):
    return os.path.join(RES, config, rep, f"{r['grasp']}_s{r['seed']}_rho{r['density']:.2f}_dt{r['dt']}.json")


def run(config):
    cfg = CONFIGS[config]; CN.ITERATIONS = cfg["iters"]; C = cells(config)
    if cfg.get("rigid_contact_max"): _patch_rigid_contact_max(cfg["rigid_contact_max"])
    for rep in cfg["reps"]:
        for dt in sorted(CN.DTS):
            if all(os.path.exists(_fn(config, rep, dict(c, dt=dt))) for c in C): continue
            out, info = CN.run_batch(C, dt, dict(mu=cfg["mu"], eps=cfg["eps"]))
            info.update(iterations=cfg["iters"], rep=rep)
            for r in out:
                r.update(config=config, rep=rep, iterations=cfg["iters"], batch=info)
                fn = _fn(config, rep, r); os.makedirs(os.path.dirname(fn), exist_ok=True); json.dump(r, open(fn, "w"), indent=1, default=float)
            os.makedirs(os.path.join(RES, "batches"), exist_ok=True)
            json.dump(info, open(os.path.join(RES, "batches", f"{config}_{rep}_dt{dt}.json"), "w"), indent=1, default=float)
            print(config, rep, dt, "holds", sum(r["holds"] for r in out), "/", len(out), "wall", info["wall_s"], flush=True)


def med(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 2) if v else None


def rng(v):
    v = [x for x in v if x is not None]
    return (round(min(v), 2), round(max(v), 2)) if v else None


def summary():
    L = ["| config | grasp | mu | iters | dt | holds (runs) [Wilson 95%] | cells agree A/B | cells hold in both | hand slip mm med (range), holding runs | material slip med (diag) | extrusion mm range (holding) | pen max mm, hold window (run) | sustained strain | drops | wall s / sim s / world |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for config, cfg in CONFIGS.items():
        for dt in CN.DTS:
            R = {rep: {(r["seed"], r["density"]): r for r in (json.load(open(f)) for f in glob.glob(os.path.join(RES, config, rep, f"*_dt{dt}.json")))}
                 for rep in cfg["reps"]}
            allr = [r for d in R.values() for r in d.values()]
            if not allr: continue
            k, n = sum(r["holds"] for r in allr), len(allr); H = [r for r in allr if r["holds"]]
            agree = both = None
            if len(cfg["reps"]) == 2 and R["A"] and R["B"]:
                keys = set(R["A"]) & set(R["B"])
                agree = (sum(R["A"][c]["holds"] == R["B"][c]["holds"] for c in keys), len(keys))
                both = sum(R["A"][c]["holds"] and R["B"][c]["holds"] for c in keys)
            cost = [json.load(open(f))["wall_per_sim_s_per_world"] for f in glob.glob(os.path.join(RES, "batches", f"{config}_*_dt{dt}.json"))]
            row = dict(config=config, grasp=cfg["grasp"], mu=cfg["mu"], iters=cfg["iters"], dt=dt, holds=k, n=n, wilson=CS.wilson(k, n),
                       agree=agree, both=both, slip_med=med([r["slip_hold_mm"] for r in H]), slip_rng=rng([r["slip_hold_mm"] for r in H]),
                       mat_med=med([r["slip_hold_material_mm"] for r in H]), extr_rng=rng([r["extrusion_mm"] for r in H]),
                       pen_hold=max([r["pen_max_mm"] or 0 for r in allr]), pen_run=max(r["pen_run_max_mm"] for r in allr),
                       sustained=sum(bool(r["strain_sustained"]) for r in allr), drops=sum(not r["clear"] for r in allr),
                       fails={f: sum(f in r["fail"] for r in allr) for f in sorted({f for r in allr for f in r["fail"]})},
                       cost=round(float(np.mean(cost)), 3) if cost else None)
            rows.append(row)
            L.append(f"| {config} | {row['grasp']} | {row['mu']} | {row['iters']} | {dt*1000:g} ms | {k}/{n} {row['wilson']} | "
                     f"{'' if agree is None else f'{agree[0]}/{agree[1]}'} | {'' if both is None else both} | {row['slip_med']} {row['slip_rng']} | {row['mat_med']} | "
                     f"{row['extr_rng']} | {row['pen_hold']} ({row['pen_run']}) | {row['sustained']} | {row['drops']} | {row['cost']} |")
    L.append("")
    for x in rows:
        if x["fails"]: L.append(f"- {x['config']} {x['dt']*1000:g} ms failures: {x['fails']}")
    verdict = {}
    for c in ("R30", "R40", "R50"):
        rr = [x for x in rows if x["config"] == c]
        verdict[c] = len(rr) == 2 and all(x["holds"] == x["n"] == 32 for x in rr)
    rob = [x for x in rows if x["config"] == "R40mu06"]
    L.append(f"\nReplicates (32/32 at both dt): {verdict}; mu 0.6 >= 30/32 per dt: {len(rob) == 2 and all(x['holds'] >= 30 for x in rob)}")
    md = "\n".join(L); open(os.path.join(RES, "summary.md"), "w").write(md + "\n")
    json.dump(dict(rows=rows, replicates=verdict), open(os.path.join(RES, "summary.json"), "w"), indent=1, default=str); print(md)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        for c in a[1:]: run(c)
    elif a[0] == "summary":
        summary()
