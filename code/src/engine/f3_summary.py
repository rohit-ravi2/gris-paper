"""F3 summary: per (shape, arm) pass counts by key and seed (a replicate passes only if the same seed passes at both dt),
robustness per seed (nominal AND >= 3/4 of P1-P4), the paired A/B discordance on the same keys/seeds, path error and force of
passing runs, and arm A against the stored H4 arm-A rows. Writes results/hands/F3_reach_aware_drawing/summary.json."""
import os, sys, json, glob
from math import comb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import core
D = f"{core.RES}/hands/F3_reach_aware_drawing"; RUNS = f"{D}/runs"
PK = ["P1", "P2", "P3", "P4"]


def load():
    R = {}
    for f in glob.glob(f"{RUNS}/*/*/*.json"):
        r = json.load(open(f)); R[(r["shape"], r["arm"], r["key"], r["seed"], round(r["dt"]*1e3, 1))] = r
    return R


def rep(R, sh, arm, k, sd, gate):
    a, b = R.get((sh, arm, k, sd, 1.0)), R.get((sh, arm, k, sd, 0.5))
    if a is None or b is None: return None
    return bool(a[gate] and b[gate])


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2*sum(comb(n, i) for i in range(0, min(b, c) + 1))/2**n)


def main():
    R = load(); out = {}
    for sh in sorted({k[0] for k in R}):
        for arm in sorted({k[1] for k in R if k[0] == sh}):
            keys = sorted({k[2] for k in R if k[0] == sh and k[1] == arm}); seeds = sorted({k[3] for k in R if k[0] == sh and k[1] == arm})
            row = dict(keys={}, seeds={})
            for gate in ("ok", "f3_ok"):
                row["keys"][gate] = {k: [rep(R, sh, arm, k, sd, gate) for sd in seeds] for k in keys}
                for sd in seeds:
                    nom = rep(R, sh, arm, "nominal", sd, gate); p = [rep(R, sh, arm, k, sd, gate) for k in PK if k in keys]
                    row["seeds"].setdefault(str(sd), {})[gate] = dict(nominal=nom, P_pass=sum(bool(x) for x in p), P_n=sum(x is not None for x in p),
                                                                      robust=bool(nom and sum(bool(x) for x in p) >= 3))
            runs = [r for k_, r in R.items() if k_[0] == sh and k_[1] == arm]
            okr = [r for r in runs if r["ok"]]
            def st(f): v = [f(r) for r in okr]; v = [x for x in v if x is not None]; return None if not v else dict(median=round(float(np.median(v)), 3), max=round(float(np.max(v)), 3), min=round(float(np.min(v)), 3))
            row["dt_runs"] = dict(n=len(runs), ok=len(okr), f3_ok=sum(r["f3_ok"] for r in runs))
            row["passing_runs"] = dict(line_rms=st(lambda r: r["line"]["rms_mm"]), shape_rms=st(lambda r: r["circle"]["rms_mm"]), shape_max=st(lambda r: r["circle"]["max_mm"]),
                                       line_band=st(lambda r: r["line"]["force_band"]), shape_band=st(lambda r: r["circle"]["force_band"]),
                                       F_mean=st(lambda r: r["circle"]["F_mean"]), F_max=st(lambda r: max(r["line"]["F_max"], r["circle"]["F_max"])), slip=st(lambda r: r["slip_mm"]),
                                       rms_le_05_frac=round(float(np.mean([r["f3_ok"] for r in okr])), 3) if okr else None)
            row["fail_reasons"] = {f"{r['key']}@{r['dt']*1e3:g}ms#s{r['seed']}": r["reasons"][:3] for r in runs if not r["ok"]}
            out[f"{sh}/{arm}"] = row
    # paired A/B (and C/A) on the same shape/key/seed (replicate level)
    pairs = {}
    for sh in sorted({k[0] for k in R}):
        for x, y in (("B", "A"), ("C", "A")):
            for gate in ("ok", "f3_ok"):
                b = c = n = 0; both = 0
                for (s_, a_, k, sd, dt) in R:
                    if s_ != sh or a_ != x or dt != 1.0: continue
                    px, py = rep(R, sh, x, k, sd, gate), rep(R, sh, y, k, sd, gate)
                    if px is None or py is None: continue
                    n += 1; b += px and not py; c += py and not px; both += px and py
                if n: pairs[f"{sh}:{x}vs{y}:{gate}"] = dict(n=n, x_pass=both + b, y_pass=both + c, x_only=b, y_only=c, mcnemar_p=round(mcnemar(b, c), 4))
    out["paired"] = pairs
    # arm A against the stored H4 arm-A rows (grip_reflex runs, same seeds, reflex monitor)
    chk = dict(n=0, same_ok=0, diff=[])
    for (s_, a_, k, sd, dt), r in R.items():
        if s_ != "circle" or a_ != "A": continue
        f = f"{core.RES}/hands/grip_reflex/runs/h4/A/{k}_dt{dt:g}ms_s{sd}.json"
        if not os.path.exists(f): continue
        o = json.load(open(f)); chk["n"] += 1
        if o["ok"] == r["ok"]: chk["same_ok"] += 1
        else: chk["diff"].append(f"{k}@{dt:g}ms#s{sd}")
    out["A_vs_stored_H4"] = chk
    json.dump(out, open(f"{D}/summary.json", "w"), indent=1)
    for k, v in out.items():
        if k in ("paired", "A_vs_stored_H4"): print(k, json.dumps(v)); continue
        print(k, "dt-runs", v["dt_runs"], "seeds", {s: (g["ok"]["nominal"], f'{g["ok"]["P_pass"]}/{g["ok"]["P_n"]}', g["f3_ok"]["robust"]) for s, g in v["seeds"].items()})
        print("   keys ok", v["keys"]["ok"]); print("   passing", v["passing_runs"])


if __name__ == "__main__":
    main()
