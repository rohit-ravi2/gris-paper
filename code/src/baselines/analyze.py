"""Tables for RL_BASELINE.md: learning curves at matched simulated time and matched CPU, construction vs PPO."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import json, glob, os, sys
import numpy as np
R = f"{_REPO}/results/baselines"


def load_log(p): return [json.loads(l) for l in open(p) if l.strip()]


def best_upto(log, key, lim):
    """best deterministic value valid at BOTH dt among evaluations with log[key] (sim_train+sim_eval or cpu) <= lim"""
    b = None
    for r in log:
        x = (r["sim_train"] + r["sim_eval"]) if key == "sim" else r[key]
        if x > lim: break
        if r.get("valid_both") and (b is None or r["value"] > b): b = r["value"]
    return b


def throw():
    cons = [json.load(open(p)) for p in sorted(glob.glob(f"{R}/construct_hr/throw_s*_budget.json"))]
    out = dict(construct=cons)
    if not cons: return out
    sim_c = float(np.mean([c["sim_s"] for c in cons])); cpu_c = float(np.mean([c["cpu_s"] for c in cons]))
    logs = {os.path.basename(os.path.dirname(p)): load_log(p) for p in sorted(glob.glob(f"{R}/throw_ppo_v2/s*/log.jsonl"))}
    rows = []
    for k in (0.25, 0.5, 1, 1.5, 2):
        row = dict(mult=k, sim_s=round(k*sim_c), cpu_s=round(k*cpu_c))
        for s, lg in logs.items():
            tot_sim = lg[-1]["sim_train"] + lg[-1]["sim_eval"]; tot_cpu = lg[-1]["cpu"]
            row[f"{s}_sim"] = best_upto(lg, "sim", k*sim_c) if tot_sim >= k*sim_c else "n/r"
            row[f"{s}_cpu"] = best_upto(lg, "cpu", k*cpu_c) if tot_cpu >= k*cpu_c else "n/r"
        rows.append(row)
    out.update(sim_c=sim_c, cpu_c=cpu_c, rows=rows,
               reached={s: dict(sim=round(lg[-1]["sim_train"] + lg[-1]["sim_eval"]), cpu=lg[-1]["cpu"], upd=lg[-1]["upd"]) for s, lg in logs.items()},
               curve={s: [(round(r["sim_train"] + r["sim_eval"]), r["train_best_valid"], r["ep_valid_frac"], r.get("det_speed_1ms"), r.get("valid_both"), r.get("det_reasons_1ms"), r.get("det_reasons_05ms")) for r in lg] for s, lg in logs.items()})
    return out


def walk():
    logs = {os.path.basename(os.path.dirname(p)): load_log(p) for p in sorted(glob.glob(f"{R}/walk_ppo/s*/log.jsonl"))}
    out = {}
    for s, lg in logs.items():
        ev = [r for r in lg if r.get("det_t_run") is not None]
        out[s] = dict(sim=round(lg[-1]["sim_train"] + lg[-1]["sim_eval"]), cpu=lg[-1]["cpu"], upd=lg[-1]["upd"],
                      any_valid_both=any(r.get("valid_both") for r in lg), any_valid_1ms=any(r.get("det_valid_1ms") for r in ev),
                      best_t_run=max((r["det_t_run"] for r in ev), default=None), best_per_n=max((r["det_per_n"] for r in ev), default=None),
                      best_mean_vx=max((r["det_mean_vx"] for r in ev), default=None), last_eval=ev[-1] if ev else None,
                      curve=[(round(r["sim_train"] + r["sim_eval"]), r["ep_ret"], r.get("det_t_run"), r.get("det_mean_vx"), r.get("det_per_n"), r.get("det_reasons_1ms")) for r in ev])
    return out


if __name__ == "__main__":
    o = dict(throw=throw(), walk=walk()); json.dump(o, open(f"{R}/analysis.json", "w"), indent=1, default=float)
    t = o["throw"]
    if t.get("rows"):
        print(f"construction (hard-rule plant) sim {t['sim_c']:.0f} s, cpu {t['cpu_c']:.0f} s per 2400-eval run")
        for r in t["rows"]: print(r)
        print("reached", t["reached"])
    for s, w in o["walk"].items(): print(s, {k: v for k, v in w.items() if k != "curve"})
