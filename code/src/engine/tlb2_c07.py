"""TL-B2. One smaller flight-trunk request, after TL-B1 overshot the box.

TL-B1 extended the trunk by 0.15 rad. The touchdown line moved and the heels,
which cleared the edge by 12 cm on the stored fall, came up 12 cm short.
This request is one third of that shift, waist_fly -0.05 rad. It is not a
search over magnitudes. The body must report the shift as available before
any rollout. A request is kept only if the undisturbed jump stays valid at
both timesteps and C07 is valid at both. The hundred is not re-run.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "task_law"))
import land_request
from engine.boxjump2 import make_plant, par_from, rollout, u_from_par

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "generalize_auto")
U_PATH = land_request.U_PATH
C07 = dict(id="C07", mu_scale=0.8, box_dx=-0.01, u_sigma=0.03, seed=6007)
NAME, DELTA = "waist_fly", -0.05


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
                td_pitch=td.get("torso_pitch"), td_rod=td.get("rod"),
                td_vx=td.get("vx"), td_vz=td.get("vz"),
                td_cp_minus_centre=td.get("cp_minus_centre"), td_heel_margin=td.get("heel_margin"),
                rod_end=o.get("rod_end"), up_end=o.get("up_end"), phase_end=o.get("phase_end"))


def main():
    request = dict(kind="land", name=NAME, delta=DELTA)
    rec = land_request.classify(request)
    if rec["status"] != "feasible-but-unverified" or rec["facts"][0].get("clipped"):
        raise SystemExit(f"the body did not accept this shift: {rec['status']} {rec['reason']}")
    print("DECISION", rec["status"], request, "when", rec["facts"][0].get("when"), flush=True)
    base = np.asarray(json.load(open(U_PATH))["u"], float)
    label = f"{NAME}{DELTA:+.2f}"
    rows = []
    for job_label, name, delta in (("counted", None, 0.0), (label, NAME, DELTA)):
        for trial_name, trial in (("N0", None), ("C07", C07)):
            uu = _noise(base, trial)
            note = None
            if name:
                uu, before, after = _shift(uu, name, delta)
                note = dict(name=name, before=before, requested=before + delta, after=after)
            for dt in (0.001, 0.0005):
                row = _one(uu, trial, dt)
                row.update(label=job_label, trial=trial_name, note=note)
                rows.append(row)
                print(f"{job_label} {trial_name} dt={dt} valid={row['valid']} fell={row['fell']} "
                      f"td_rod={row['td_rod']} heel_td={row['td_heel_margin']} rod_end={row['rod_end']} "
                      f"failed={row['failed']}", flush=True)
    mine = [r for r in rows if r["label"] == label]
    kept = [dict(label=label, kept=all(r["valid"] for r in mine))]
    out = dict(controller="ladder_L1_anchor_s8220",
               note="smaller flight extension after the 0.15 rad shift overshot; not a 100-count",
               decision=dict(status=rec["status"], reason=rec["reason"], request=request, ran_before=False),
               kept=kept, rows=rows)
    path = os.path.join(OUT, "tlb2_c07.json")
    json.dump(out, open(path, "w"), indent=1)
    print("WROTE", path, flush=True)
    print("KEPT", kept, flush=True)


if __name__ == "__main__":
    main()
