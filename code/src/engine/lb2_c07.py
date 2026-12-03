"""LB-2. One stored landing failure, two earlier-effect requests LB-1 did not try.

The controller is the counted s8220 vector. The arm intervention that moves the
arms after the hip-to-head line passes 0.90 rad is not in this file and is not
re-tested. C07 is the stored trial: friction 0.8, box 1 cm closer, controller
noise sd 0.03, seed 6007.

Locked before these rollouts:
  lean_dip reduced by 0.03 m (COM x during the dip)
  k_e increased by 0.20 (in-flight foot-placement gain)
Each request is applied after the stored noise, then clipped to the parameter
bounds. A request is kept only if the undisturbed jump stays valid at both
timesteps and C07 is valid at both. This does not recount the hundred.
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.boxjump2 import make_plant, par_from, rollout, u_from_par

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "generalize_auto")
U_PATH = f"{_REPO}/results/movements/M3b_box_jump/ladder_L1_anchor_s8220/validation_h0.20.json"
C07 = dict(id="C07", mu_scale=0.8, box_dx=-0.01, u_sigma=0.03, seed=6007)
DELTAS = (("lean_dip", -0.03), ("k_e", 0.20))


def _shift(u, name, delta):
    par = par_from(u)
    before = par[name]
    par[name] = before + delta
    u2 = u_from_par(par)
    after = par_from(u2)[name]
    return u2, before, after


def _noise(u, trial):
    if not trial or not trial.get("u_sigma"):
        return np.asarray(u, float)
    rng = np.random.default_rng(int(trial["seed"]))
    return np.clip(np.asarray(u, float) + rng.normal(0, float(trial["u_sigma"]), len(u)), -1, 1)


def _one(uu, trial, dt):
    S = make_plant("G1", 0.20, dt, box_dx=float((trial or {}).get("box_dx", 0.0)),
                   mu_scale=float((trial or {}).get("mu_scale", 1.0)), start_noise=None)
    o = rollout(S, par_from(uu))
    to = o.get("takeoff") or {}
    td = o.get("td") or {}
    return dict(dt=dt, valid=bool(o["valid"]), fell=not bool(o["gates"].get("not_fell", False)),
                failed=o["failed"], heel_margin=o["heel_margin"],
                takeoff_pitch=to.get("pitch"), takeoff_wy=to.get("wy"), takeoff_rod=to.get("rod"),
                takeoff_vx=to.get("vx"), takeoff_vz=to.get("vz"),
                td_pitch=td.get("torso_pitch"), td_rod=td.get("rod"),
                td_vx=td.get("vx"), td_vz=td.get("vz"),
                td_cp_minus_centre=td.get("cp_minus_centre"), td_heel_margin=td.get("heel_margin"),
                rod_end=o.get("rod_end"), up_end=o.get("up_end"), phase_end=o.get("phase_end"))


def _prepare(base, trial, name=None, delta=0.0):
    uu = _noise(base, trial)
    note = None
    if name:
        uu, before, after = _shift(uu, name, delta)
        note = dict(name=name, before=before, requested=before + delta, after=after)
    return uu, note


def main():
    base = np.asarray(json.load(open(U_PATH))["u"], float)
    jobs = [("counted", None, 0.0)]
    for name, delta in DELTAS:
        jobs.append((f"{name}{delta:+.2f}", name, delta))
    rows = []
    for label, name, delta in jobs:
        for trial_name, trial in (("N0", None), ("C07", C07)):
            uu, note = _prepare(base, trial, name, delta)
            for dt in (0.001, 0.0005):
                rec = _one(uu, trial, dt)
                rec.update(label=label, trial=trial_name, note=note)
                rows.append(rec)
                print(f"{label} {trial_name} dt={dt} valid={rec['valid']} fell={rec['fell']} "
                      f"td_rod={rec['td_rod']} rod_end={rec['rod_end']} failed={rec['failed']}", flush=True)
    kept = []
    for label, _, _delta in jobs:
        if label == "counted":
            continue
        mine = [r for r in rows if r["label"] == label]
        ok = all(r["valid"] for r in mine)
        kept.append(dict(label=label, kept=ok))
    out = dict(controller="ladder_L1_anchor_s8220", note="no arm intervention; not a 100-count",
               kept=kept, rows=rows)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "lb2_c07.json")
    json.dump(out, open(path, "w"), indent=1)
    print("WROTE", path, flush=True)
    print("KEPT", kept, flush=True)


if __name__ == "__main__":
    main()
