"""One feedback revision of the phase C tuck step. Not a third magnitude.

The quarter-step toward the default made the undisturbed jump hop, and at 1 ms
it turned the stored fall the other way. This request is the same size, the
other sign: lengthen the tuck. phi and waist_fly are not touched. The hundred
is not run.

Kept only if the undisturbed jump is valid at both timesteps and C07 is valid
at both. The body has to call the shift a flight effect, and not clipped,
before the rollout.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "task_law"))
import land_request
from adapter import MovementLawAdapter
from engine.boxjump2 import make_plant, par_from, rollout, u_from_par

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "generalize_auto")
U_PATH = land_request.U_PATH
STORED = os.path.join(OUT, "tlb4_c07.json")
C07 = dict(id="C07", mu_scale=0.8, box_dx=-0.01, u_sigma=0.03, seed=6007)
NAME = "t_tuck"


def _delta():
    expert = land_request.expert_request()
    if expert["name"] != NAME:
        raise SystemExit(f"the locked expert request is not the tuck: {expert['name']}")
    return -float(expert["delta"])


def _noise(u, trial):
    if not trial or not trial.get("u_sigma"):
        return np.asarray(u, float)
    rng = np.random.default_rng(int(trial["seed"]))
    return np.clip(np.asarray(u, float) + rng.normal(0, float(trial["u_sigma"]), len(u)), -1, 1)


def _shift(u, delta):
    par = par_from(u)
    before = float(par[NAME])
    par[NAME] = before + float(delta)
    u2 = u_from_par(par)
    after = float(par_from(u2)[NAME])
    return u2, before, after, abs(after - (before + float(delta))) > 1e-6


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


def main():
    delta = _delta()
    request = dict(kind="land", name=NAME, delta=delta)
    adapter = MovementLawAdapter()
    rec = adapter.estimate_feasibility(request)
    fact = rec["facts"][0]
    if rec["status"] != "feasible-but-unverified" or fact.get("clipped") or fact.get("when") != "flight":
        raise SystemExit(f"the body did not accept this tuck lengthening: {rec['status']} {rec['reason']} {fact}")
    base = np.asarray(json.load(open(U_PATH))["u"], float)
    c07_shift = _shift(_noise(base, C07), delta)
    if "--plan" in sys.argv:
        print(json.dumps(dict(delta=delta, status=rec["status"], when=fact.get("when"), clipped=fact.get("clipped"),
                              clean_before=fact["before"], clean_after=fact["after"],
                              c07_before=c07_shift[1], c07_after=c07_shift[2], c07_clipped=c07_shift[3]), indent=1), flush=True)
        return
    stored = {}
    for row in json.load(open(STORED))["rows"]:
        if row["label"] == "counted":
            stored[(row["trial"], row["dt"])] = row
    label = "t_tuck{:+.6f}".format(delta)
    rows = []
    for job_label, use in (("counted", False), (label, True)):
        for trial_name, trial in (("N0", None), ("C07", C07)):
            uu = _noise(base, trial)
            note = None
            if use:
                uu, before, after, clipped = _shift(uu, delta)
                note = dict(name=NAME, before=before, requested=before + delta, after=after, clipped=clipped)
            for dt in (0.001, 0.0005):
                row = _one(uu, trial, dt)
                row.update(label=job_label, trial=trial_name, note=note)
                rows.append(row)
                print(f"{job_label} {trial_name} dt={dt} valid={row['valid']} fell={row['fell']} "
                      f"takeoff_rod={row['takeoff_rod']} td_rod={row['td_rod']} td_vx={row['td_vx']} "
                      f"cp={row['td_cp_minus_centre']} heel_td={row['td_heel_margin']} "
                      f"rod_end={row['rod_end']} failed={row['failed']}", flush=True)
                if not use:
                    base_row = stored[(trial_name, dt)]
                    for key in ("valid", "td_rod", "rod_end", "takeoff_rod"):
                        if row[key] != base_row[key]:
                            raise SystemExit(f"counted replay mismatch {trial_name} {key}")
    mine = [r for r in rows if r["label"] == label]
    n0_ok = all(r["valid"] for r in mine if r["trial"] == "N0")
    c07_back = [r for r in mine if r["trial"] == "C07" and r["dt"] == 0.001]
    takeoff_same = True
    for row in mine:
        base_row = stored[(row["trial"], row["dt"])]
        if row["takeoff_rod"] != base_row["takeoff_rod"]:
            takeoff_same = False
    kept = all(r["valid"] for r in mine)
    path = os.path.join(OUT, "tlc_tuck.json")
    json.dump(dict(controller="ladder_L1_anchor_s8220",
                   note="opposite tuck step after the quarter-step toward the default broke the nominal jump; not a 100-count",
                   decision=dict(status=rec["status"], reason=rec["reason"], request=request, when="flight"),
                   prediction=dict(n0_valid_both=n0_ok, takeoff_rod_matches_counted=takeoff_same,
                                   c07_1ms_rod_end_positive=bool(c07_back and c07_back[0]["rod_end"] is not None and c07_back[0]["rod_end"] > 0)),
                   kept=kept, rows=rows), open(path, "w"), indent=1)
    print("WROTE", path, flush=True)
    print("KEPT", kept, "N0_VALID", n0_ok, "TAKEOFF_SAME", takeoff_same,
          "C07_1MS_ROD_POSITIVE", c07_back[0]["rod_end"] > 0, flush=True)


if __name__ == "__main__":
    main()
