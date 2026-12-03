"""F1 touchdown force law: paired A/B summary. A = stored grip-reflex runs/h1/U (same keys/seeds/dt, unified contract),
B = results/hands/F1_touchdown_force_law/runs/B. A rows keep only the failure reasons, so per-touch peaks of A are known only
above the 3.0 N ceiling (from 'touch i ... Fpk x' and 'retract tip force x'); B rows carry every touch's filtered peak by phase."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import json, glob, os, re, sys
import numpy as np
ROOT = _REPO; A_DIR = f"{ROOT}/results/hands/grip_reflex/runs/h1/U"; B_DIR = f"{ROOT}/results/hands/F1_touchdown_force_law/runs/B"
KEYS = ["nominal", "F1", "F2", "F3", "F4", "V1", "V2", "V3", "W1", "W2", "W3"]


def over_ceiling(reasons):
    tp = {int(m.group(1)): float(m.group(2)) for r in reasons for m in [re.match(r"touch (\d+) err .* Fpk ([\d.]+)", r)] if m}
    ret = [float(m.group(1)) for r in reasons for m in [re.match(r"retract tip force ([\d.]+)", r)] if m]
    return tp, (ret[0] if ret else None)


rows = []
for f in sorted(glob.glob(f"{B_DIR}/*.json")):
    b = json.load(open(f)); name = os.path.basename(f); fa = f"{A_DIR}/{name}"
    if not os.path.exists(fa): continue
    a = json.load(open(fa)); tpa, reta = over_ceiling(a["reasons"]); tpb, retb = over_ceiling(b["reasons"])
    T = b.get("touches", []); ph = {}
    for c in T:
        for k, v in (c.get("F_ph") or {}).items(): ph.setdefault(k, []).append(v)
    worst_b = max([c["F_f_max"] for c in T] + [b.get("stray", {}).get("F_ret_max", 0.0)]) if T else None
    rows.append(dict(key=b["key"], dt=b["dt"], seed=b["seed"], A_ok=a["ok"], B_ok=b["ok"], A_over=len(tpa), B_over=len(tpb), A_ret=reta, B_ret=retb,
                     A_worst=max(list(tpa.values()) + ([reta] if reta else []) + [0.0]) or None, B_worst=worst_b,
                     B_touches=len(T), A_reasons=a["reasons"][:3], B_reasons=b["reasons"][:4],
                     B_err_max_mm=round(max([c.get("err_max", 0) for c in T] + [0])*1e3, 3), B_err_mean_mm=round(float(np.mean([c["err"] for c in T]))*1e3, 3) if T else None,
                     B_dwell_mean=round(float(np.mean([c["F_dwell_mean"] for c in T])), 3) if T else None,
                     B_pre_dwell_max=round(max(ph.get("press", [0])), 3), B_dwell_max=round(max(ph.get("press_dwell", [0])), 3), B_retract_max=round(max(ph.get("retract", [0])), 3),
                     B_pre_dwell_median=round(float(np.median(ph.get("press", [0]))), 3), A_T=a.get("T"), B_T=b.get("T"), B_wall=b.get("wall_s")))
S = dict(n=len(rows), A_valid=sum(r["A_ok"] for r in rows), B_valid=sum(r["B_ok"] for r in rows),
         A_over_touches=sum(r["A_over"] for r in rows), B_over_touches=sum(r["B_over"] for r in rows),
         A_retract_viol=sum(r["A_ret"] is not None for r in rows), B_retract_viol=sum(r["B_ret"] is not None for r in rows),
         discordant_B_only=sum((not r["A_ok"]) and r["B_ok"] for r in rows), discordant_A_only=sum(r["A_ok"] and not r["B_ok"] for r in rows))
by_key = {}
for k in KEYS:
    for dt in (0.001, 0.0005):
        rr = [r for r in rows if r["key"] == k and r["dt"] == dt]
        if rr: by_key[f"{k}_{dt*1e3:g}ms"] = dict(A=f"{sum(r['A_ok'] for r in rr)}/{len(rr)}", B=f"{sum(r['B_ok'] for r in rr)}/{len(rr)}")
# robust per seed (B): >= 3/4 per perturbation set (F, V+... sets as declared: F1-F4, V1-V3, W1-W3) at both dt, nominal valid at both dt
rob = {}
for sd in sorted({r["seed"] for r in rows}):
    def ok(k): return all(r["B_ok"] for r in rows if r["key"] == k and r["seed"] == sd) and len([r for r in rows if r["key"] == k and r["seed"] == sd]) == 2
    rob[sd] = dict(nominal=ok("nominal"), F=sum(ok(k) for k in ("F1", "F2", "F3", "F4")), V=sum(ok(k) for k in ("V1", "V2", "V3")), W=sum(ok(k) for k in ("W1", "W2", "W3")))
out = dict(summary=S, by_key=by_key, robust_B_by_seed=rob, rows=rows)
json.dump(out, open(f"{ROOT}/results/hands/F1_touchdown_force_law/summary.json", "w"), indent=1)
print(json.dumps(dict(summary=S, by_key=by_key, robust_B_by_seed=rob), indent=0))
for r in rows: print(r["key"], r["dt"], r["seed"], "A", r["A_ok"], r["A_worst"], "| B", r["B_ok"], r["B_worst"] and round(r["B_worst"], 2), "pre", r["B_pre_dwell_max"], "dw", r["B_dwell_max"], "ret", r["B_retract_max"], "err", r["B_err_max_mm"], "T", round(r["B_T"] or 0), r["B_reasons"][:2])
