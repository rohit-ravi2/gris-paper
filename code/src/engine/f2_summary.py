"""F2 summary: key-level pass (both dt) per arm, paired exact McNemar between arms, Wilson CIs, detector diagnostics.
Arms A/B for cubes/peg/pen-default are the stored H-B runs (results/hands/grip_reflex/runs, bit-identical physics)."""
import sys, os, json, glob, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import core
F2 = f"{core.RES}/hands/F2_creep_aware_slip"; HB = f"{core.RES}/hands/grip_reflex/runs"


def load(root, task, arm):
    out = {}
    for f in glob.glob(f"{root}/{task}/{arm}/*.json"):
        r = json.load(open(f)); out[(r["key"], r["seed"], r["dt"])] = r
    return out


def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k/n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*math.sqrt(p*(1 - p)/n + z*z/(4*n*n))/d; return [round(c - h, 2), round(c + h, 2)]


def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return round(min(1.0, 2*sum(math.comb(n, i) for i in range(k + 1))/2**n), 4)


def table(task, arms, src, keyset=None):
    R = {a: load(src[a], task, a) for a in arms}
    units = sorted({(k, s) for a in arms for (k, s, dt) in R[a]} & set.intersection(*[{(k, s) for (k, s, dt) in R[a]} for a in arms]))
    if keyset: units = [u for u in units if keyset(u[0])]
    passed = {a: {u: all(R[a].get((u[0], u[1], dt), {}).get("ok", False) for dt in (0.001, 0.0005)) and all((u[0], u[1], dt) in R[a] for dt in (0.001, 0.0005)) for u in units} for a in arms}
    rate = {a: dict(k=sum(passed[a].values()), n=len(units), ci=wilson(sum(passed[a].values()), len(units))) for a in arms}
    pairs = {}
    for i, a in enumerate(arms):
        for b in arms[i + 1:]:
            ob = sum(passed[b][u] and not passed[a][u] for u in units); oa = sum(passed[a][u] and not passed[b][u] for u in units)
            pairs[f"{b}-only/{a}-only"] = [ob, oa, mcnemar(ob, oa)]
    diag = {}
    for a in arms:
        rs = [r for r in R[a].values() if (r["key"], r["seed"]) in set(units)]; rx = [r.get("reflex") or {} for r in rs]
        mu = [x.get("mu_est_min") for x in rx if x.get("mu_est_min") is not None]
        ge = [(x.get("v2") or {}).get("gross_events") for x, r in zip(rx, rs) if r["ok"] and x.get("v2") is not None]
        cr = [(x.get("v2") or {}).get("creep_ticks") for x in rx if x.get("v2") is not None]
        diag[a] = dict(runs=len(rs), mu_est_min_median=None if not mu else round(float(np.median(mu)), 3), mu_est_min_p10=None if not mu else round(float(np.percentile(mu, 10)), 3),
                       frac_mu_ge_0p6=None if not mu else round(float(np.mean(np.array(mu) >= 0.6)), 3), frac_mu_lt_0p5=None if not mu else round(float(np.mean(np.array(mu) < 0.5)), 3),
                       slip_events_median=None if not rx else float(np.median([x.get("slip_events", 0) or 0 for x in rx])),
                       passing_runs_gross0=None if not ge else round(float(np.mean(np.array(ge) == 0)), 3), creep_ticks_median=None if not cr else float(np.median(cr)),
                       runs_with_creep=None if not cr else round(float(np.mean(np.array(cr) > 0)), 3),
                       G_mean_median=None if not rx else round(float(np.median([x.get("G_mean", 0) or 0 for x in rx])), 2),
                       at_rating_frac_median=None if not rx else round(float(np.median([x.get("at_rating_frac", 0) or 0 for x in rx])), 3),
                       errors=sum(1 for r in rs if any("error" in str(x) for x in r.get("reasons", []))))
    flips = {a: [f"{u[0]} s{u[1]}" for u in units if passed[a][u]] for a in arms}
    return dict(task=task, units=len(units), pass_both_dt=rate, paired=pairs, diag=diag, passed=flips)


if __name__ == "__main__":
    R = f"{F2}/runs"; out = {}
    if os.path.isdir(f"{R}/pen/A"): out["pen_R64"] = table("pen", ["A", "B", "C"], dict(A=R, B=R, C=R), lambda k: k.startswith("R"))
    if os.path.isdir(f"{R}/disc_edge/A"): out["disc_R21"] = table("disc_edge", ["A", "B", "C"], dict(A=R, B=R, C=R), lambda k: k.startswith("R"))
    for t in ("pen", "cube2", "cube3", "h3_c05", "h3_c10"):
        if os.path.isdir(f"{R}/{t}/C") and glob.glob(f"{R}/{t}/C/[!R]*.json"):
            out[f"{t}_default_pert"] = table(t, ["A", "B", "C"], dict(A=HB, B=HB, C=R), lambda k: k != "nominal" and not k.startswith("R"))
            out[f"{t}_nominal"] = table(t, ["A", "B", "C"], dict(A=HB, B=HB, C=R), lambda k: k == "nominal")
    json.dump(out, open(f"{F2}/summary.json", "w"), indent=1)
    for k, v in out.items():
        print(k, "n", v["units"], {a: (x["k"], x["ci"]) for a, x in v["pass_both_dt"].items()}, v["paired"])
        for a, d in v["diag"].items(): print("   ", a, d)
