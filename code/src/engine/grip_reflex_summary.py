"""Summarise the grip reflex A/B runs (results/hands/grip_reflex/runs) -> summary.json + printed tables.
A replicate passes only if its 1 ms AND 0.5 ms runs pass (same task, arm, key, seed). Wilson 95 % intervals."""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from engine import core
RUNS = f"{core.RES}/hands/grip_reflex/runs"


def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k/n; c = (p + z*z/(2*n))/(1 + z*z/n); h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return (round(max(0.0, c - h), 2), round(min(1.0, c + h), 2))


def med(x):
    x = [v for v in x if v is not None]; return None if not x else round(float(np.median(x)), 3)


def load():
    R = {}
    for f in glob.glob(f"{RUNS}/*/*/*.json"):
        r = json.load(open(f)); R[(r["task"], r["arm"], r["key"], r["dt"], r["seed"])] = r
    return R


def slip_of(r):
    if "slip_mm" in r: return r["slip_mm"]
    if r.get("slip") is not None: return 1000*r["slip"]
    return None


def summarise():
    R = load(); out = {}
    for task, arm in sorted({(k[0], k[1]) for k in R}):
        rows = {k: v for k, v in R.items() if k[0] == task and k[1] == arm}
        keys = sorted({k[2] for k in rows}, key=lambda s: (s != "nominal", s)); seeds = sorted({k[4] for k in rows})
        per = {}; fails = {}
        for key in keys:
            b = []
            for sd in seeds:
                r1 = rows.get((task, arm, key, 0.001, sd)); r2 = rows.get((task, arm, key, 0.0005, sd))
                if r1 is None or r2 is None: continue
                ok = bool(r1["ok"] and r2["ok"]); b.append(ok)
                if not ok: fails[f"{key}@s{sd}"] = {"1ms": r1.get("reasons"), "0.5ms": r2.get("reasons")}
            per[key] = f"{sum(b)}/{len(b)}"
        def count(sel):
            k_ = n_ = 0
            for key in keys:
                if not sel(key): continue
                for sd in seeds:
                    r1 = rows.get((task, arm, key, 0.001, sd)); r2 = rows.get((task, arm, key, 0.0005, sd))
                    if r1 is None or r2 is None: continue
                    n_ += 1; k_ += int(r1["ok"] and r2["ok"])
            return k_, n_
        nom = count(lambda k: k == "nominal"); pert = count(lambda k: k != "nominal")
        rx = [r.get("reflex") or {} for r in rows.values()]
        loss = [x["loss"] for x in rx if x.get("loss")]
        o = dict(per_key=per, nominal=f"{nom[0]}/{nom[1]}", perturbed=f"{pert[0]}/{pert[1]}", perturbed_rate=None if not pert[1] else round(pert[0]/pert[1], 2),
                 perturbed_ci95=wilson(*pert), runs_pass_single_dt=f"{sum(bool(r['ok']) for r in rows.values())}/{len(rows)}",
                 slip_mm_median=med([slip_of(r) for r in rows.values()]), slip_mm_median_passing=med([slip_of(r) for r in rows.values() if r["ok"]]),
                 reflex=dict(G_mean_median=med([x.get("G_mean") for x in rx]), G_now_max_median=med([x.get("G_now_max") for x in rx]), frac_mean_median=med([x.get("frac_mean") for x in rx]),
                             at_rating_frac_median=med([x.get("at_rating_frac") for x in rx]), slip_events_median=med([x.get("slip_events") for x in rx]),
                             slip_events_max=max([x.get("slip_events", 0) or 0 for x in rx], default=None), mu_est_min_median=med([x.get("mu_est_min") for x in rx]),
                             load_max_median=med([x.get("load_max") for x in rx]), grasp_loss_runs=f"{len(loss)}/{len(rx)}",
                             loss_load_median=med([x["load_max_100ms"] for x in loss]), loss_grip_median=med([x["grip_max_100ms"] for x in loss])),
                 fails=fails)
        if task == "h4":
            o["h4"] = dict(circle_F_max_median=med([(r.get("circle") or {}).get("F_max") for r in rows.values()]),
                           circle_rms_median=med([(r.get("circle") or {}).get("rms_mm") for r in rows.values()]),
                           line_rms_median=med([(r.get("line") or {}).get("rms_mm") for r in rows.values()]),
                           pen_not_held=sum("pen_not_held" in (r.get("reasons") or []) for r in rows.values()))
        if task.startswith("h3"):
            o["h3"] = {k: med([r.get(k) for r in rows.values()]) for k in ("slip_in_hand_ins_mm", "F_lat_true_max_N", "F_ins_true_max_N", "depth_end_mm") if any(k in r for r in rows.values())}
        if task == "h1":
            o["h1"] = dict(Fpk_max_median=med([max([t.get("Fpk") or 0 for t in r.get("touches", [])], default=None) for r in rows.values()]))
        out[f"{task}/{arm}"] = o
    json.dump(out, open(f"{core.RES}/hands/grip_reflex/summary.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    for k, v in summarise().items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "fails"}))
