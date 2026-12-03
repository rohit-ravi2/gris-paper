"""Aggregate track W1_mpc_baseline outputs -> results/baselines/mpc/summary.json (+ printed table lines)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import json, glob, os
R = f"{_REPO}/results/baselines/mpc"
out = dict(throw_mpc={}, throw_shoot={}, walk={}, box={}, box_shoot={})
for f in sorted(glob.glob(f"{R}/throw/mpc_*.json")):
    j = json.load(open(f)); tag = os.path.basename(f)[:-5]; row = {}
    for k, r in j.items():
        pn, dt = k.split("|"); row.setdefault(pn, {})[dt] = dict(v=round(r["speed"], 2), ok=r["valid"], reasons=r["reasons"], t_rel=r["t_rel"],
                                                               sim=round(r["plan_sim_s"] + r["plant_sim_s"], 1), cpu=round(r["cpu_s"], 1))
    s = {}
    for pn, d in row.items():
        if len(d) == 2:
            a, b = d["0.001"], d["0.0005"]
            s[pn] = dict(ok_both=a["ok"] and b["ok"], worse=min(a["v"] if a["ok"] else -1, b["v"] if b["ok"] else -1), v1=a["v"], v05=b["v"],
                         sim=round(a["sim"] + b["sim"], 1), cpu=round(a["cpu"] + b["cpu"], 1), reasons=[a["reasons"], b["reasons"]])
    pert_ok = [s[p]["ok_both"] for p in ("mass1", "mass2", "mu0.7", "lag+25%") if p in s]
    out["throw_mpc"][tag] = dict(runs=row, both=s, n_pert=len(pert_ok), pert_pass=sum(pert_ok), robust=bool(s.get("nominal", {}).get("ok_both") and sum(pert_ok) >= 3 and len(pert_ok) == 4))
    print(tag, {p: (x["ok_both"], x["v1"], x["v05"], x["sim"], x["cpu"]) for p, x in s.items()})
for f in sorted(glob.glob(f"{R}/throw/shoot_s*.json")):
    if f.endswith("_replay.json"): continue
    j = json.load(open(f)); tag = os.path.basename(f)[:-5]
    out["throw_shoot"][tag] = dict(iters=j["iters"], best=-j["best"]["f"], best_it=j["best"]["it"], sim=j["hist"][-1]["sim_s"], cpu=j["hist"][-1]["cpu_s"],
                                   reasons=[j["best"]["r1"]["reasons"], j["best"]["r05"]["reasons"]], snaps={k: dict(best=v["best"], sim=v["sim_s"]) for k, v in j["snaps"].items()})
    print(tag, out["throw_shoot"][tag]["best"], out["throw_shoot"][tag]["reasons"], round(out["throw_shoot"][tag]["sim"]), j["iters"])
for sub, key in (("walk", "walk"), ("boxjump", "box")):
    for f in sorted(glob.glob(f"{R}/{sub}/*.json")):
        if os.path.basename(f).startswith("shoot_"): continue
        j = json.load(open(f)); tag = os.path.basename(f)[:-5]
        for k, r in j.items():
            g = r["gates"]
            if key == "walk":
                row = dict(valid=g["valid"], reasons=g["reasons"], t_run=round(g["t_run"], 2), mean_vx=round(g["mean_vx"], 3), v=round(g["value"], 3), per_n=g["per_n"],
                           slip=round(g["slip_max"], 3), sim=round(r["plan_sim_s"] + r["plant_sim_s"]), cpu=round(r["cpu_s"]))
            else:
                row = dict(valid=g["valid"], failed=g["failed"], takeoff=g["takeoff"], touch=g["touch_on"], t_end=round(g["t_end"], 2), heel=round(g["heel_margin"], 3),
                           sim=round(r["plan_sim_s"] + r["plant_sim_s"]), cpu=round(r["cpu_s"]))
            out[key].setdefault(tag, {})[k] = row; print(tag, k, row)
for f in sorted(glob.glob(f"{R}/boxjump/shoot_s*.json")):
    j = json.load(open(f)); out["box_shoot"][os.path.basename(f)[:-5]] = dict(iters=j["iters"], best=j["best"]["f"], info=j["best"]["info"], sim=j["hist"][-1]["sim_s"], cpu=j["hist"][-1]["cpu_s"])
    print(os.path.basename(f), out["box_shoot"][os.path.basename(f)[:-5]])
json.dump(out, open(f"{R}/summary.json", "w"), indent=1, default=str)
