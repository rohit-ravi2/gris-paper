"""Phase C. Five reasoning variants, one budget, nominal and stored perturbed landings.

Not a relabeling of TL-B1 through TL-B4. phi and waist_fly are not requested.
The hundred is not run. choose() is not this comparison.

Budget cap: 2 evaluations each. An evaluation is one controller on N0 and C07
at both timesteps, or a feasibility answer with no rollout.

  direct imitation: the counted controller.
  rules-only: the construction default, not the counted controller.
  expert-guided: one quarter of the way from the counted tuck time back toward
    the default. The tuck is the largest departure that is not already closed.
  task-law: absorb decreased by a quarter of its span. The counted value is not read.
  task-law plus physical feedback: that request clips. The revision is the
    largest unclipped step in the same direction, onto the low stop.

Kept only if N0 is valid at both timesteps and C07 is valid at both.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "task_law"))
import land_request
from adapter import MovementLawAdapter
from engine.boxjump2 import make_plant, par_from, rollout, u_default, u_from_par

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "generalize_auto")
U_PATH = land_request.U_PATH
STORED = os.path.join(OUT, "tlb4_c07.json")
C07 = dict(id="C07", mu_scale=0.8, box_dx=-0.01, u_sigma=0.03, seed=6007)
MATCH = ("valid", "td_rod", "td_vx", "td_cp_minus_centre", "td_heel_margin", "rod_end")


def _noise(u, trial):
    if not trial or not trial.get("u_sigma"):
        return np.asarray(u, float)
    rng = np.random.default_rng(int(trial["seed"]))
    return np.clip(np.asarray(u, float) + rng.normal(0, float(trial["u_sigma"]), len(u)), -1, 1)


def _shift(u, name, delta):
    par = par_from(u)
    before = float(par[name])
    par[name] = before + float(delta)
    u2 = u_from_par(par)
    after = float(par_from(u2)[name])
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


def _roll(base, trial, name=None, delta=None):
    uu = _noise(base, trial)
    note = None
    if name is not None:
        uu, before, after, clipped = _shift(uu, name, delta)
        note = dict(name=name, before=before, requested=before + float(delta), after=after, clipped=clipped)
    rows = []
    for dt in (0.001, 0.0005):
        row = _one(uu, trial, dt)
        row["note"] = note
        rows.append(row)
    return rows


def _print_row(label, trial_name, row):
    print(f"{label} {trial_name} dt={row['dt']} valid={row['valid']} fell={row['fell']} "
          f"td_rod={row['td_rod']} td_vx={row['td_vx']} cp={row['td_cp_minus_centre']} "
          f"heel_td={row['td_heel_margin']} rod_end={row['rod_end']} failed={row['failed']}", flush=True)


def _stored_counted():
    doc = json.load(open(STORED))
    out = {}
    for row in doc["rows"]:
        if row["label"] == "counted":
            out[(row["trial"], row["dt"])] = row
    return out


def _match(rows, stored, trial_name):
    for row in rows:
        base = stored[(trial_name, row["dt"])]
        for key in MATCH:
            if row[key] != base[key]:
                raise SystemExit(f"counted replay mismatch {trial_name} {key} {row[key]} != {base[key]}")


def _pair(base, name=None, delta=None):
    rows = []
    for trial_name, trial in (("N0", None), ("C07", C07)):
        part = _roll(base, trial, name, delta)
        for row in part:
            row.update(trial=trial_name)
            rows.append(row)
    return rows


def _cost(rows):
    invalid = [r for r in rows if not r["valid"]]
    if not invalid:
        return 0.0
    return sum(float(r["rod_end"]) for r in invalid) / len(invalid)


def _validity(rows):
    return [(r["trial"], r["dt"], bool(r["valid"])) for r in rows]


def _evaluate(records, stored):
    imitation = next(r for r in records if r["variant"] == "direct_imitation")
    base_bits = _validity(imitation["rows"])
    scored = []
    for rec in records:
        rows = rec["rows"]
        item = dict(variant=rec["variant"], effect=rec["effect"], feasibility=rec["feasibility"],
                    n_eval=rec["n_eval"], prediction=rec["prediction"], prediction_holds=rec["prediction_holds"])
        if rows is None:
            item.update(p_success=None, n_valid=None, n_cells=0, failure_cost=None,
                        info_gain=0 if rec["prediction_holds"] else 1, kept=False)
        else:
            n_valid = sum(1 for r in rows if r["valid"])
            differs = _validity(rows) != base_bits
            item.update(p_success=n_valid / len(rows), n_valid=n_valid, n_cells=len(rows),
                        failure_cost=_cost(rows),
                        info_gain=1 if (differs or not rec["prediction_holds"]) else 0,
                        kept=all(r["valid"] for r in rows))
        scored.append(item)
    rolled = [s for s in scored if s["n_cells"]]
    rolled.sort(key=lambda s: (-s["n_valid"], s["failure_cost"], s["n_eval"]))
    best = rolled[0]["variant"] if rolled else None
    return dict(
        note="P(success) is the valid-cell count over the four cells. It is not a calibrated probability. "
             "The score uses only this comparison.",
        variants=scored,
        better_alternative=best,
        beats_imitation=bool(best and best != "direct_imitation" and rolled[0]["n_valid"] > next(
            s["n_valid"] for s in scored if s["variant"] == "direct_imitation")),
        touchdown_unchanged=_touchdown_check(
            next(r for r in records if r["variant"] == "task_law_feedback")["rows"], stored),
    )


def _touchdown_check(rows, stored):
    out = []
    for row in rows:
        if row["trial"] != "C07":
            continue
        base = stored[(row["trial"], row["dt"])]
        same = all(row[k] == base[k] for k in ("td_rod", "td_vx", "td_cp_minus_centre", "td_heel_margin"))
        out.append(dict(dt=row["dt"], same=same))
    return out


def _expert_prediction(rows, stored):
    n0 = [r for r in rows if r["trial"] == "N0"]
    c07 = [r for r in rows if r["trial"] == "C07"]
    line_ok = True
    for row in c07:
        base = stored[(row["trial"], row["dt"])]
        if abs(float(row["td_rod"]) - float(base["td_rod"])) >= 0.05:
            line_ok = False
    return all(r["valid"] for r in n0) and all(not r["valid"] for r in c07) and line_ok


def _feedback_prediction(rows, stored):
    return all(item["same"] for item in _touchdown_check(rows, stored))


def main():
    plan = land_request.assert_phase_c_plan()
    adapter = MovementLawAdapter()
    for key in ("expert", "task", "feedback"):
        body = adapter.estimate_feasibility(land_request._bare(plan[key]))
        if body["status"] != plan[key + "_rec"]["status"]:
            raise SystemExit(f"adapter disagrees on {key}")
    if "--plan" in sys.argv:
        expert_c07 = _shift(_noise(np.asarray(json.load(open(U_PATH))["u"], float), C07),
                            plan["expert"]["name"], plan["expert"]["delta"])
        feedback_c07 = _shift(_noise(np.asarray(json.load(open(U_PATH))["u"], float), C07),
                              plan["feedback"]["name"], plan["feedback"]["delta"])
        print(json.dumps(dict(
            expert=dict(name=plan["expert"]["name"], delta=plan["expert"]["delta"],
                        counted=plan["expert"]["counted"], default=plan["expert"]["default"],
                        status=plan["expert_rec"]["status"], when=plan["expert_rec"]["facts"][0].get("when")),
            task=dict(name=plan["task"]["name"], delta=plan["task"]["delta"],
                      status=plan["task_rec"]["status"], clipped=plan["task_rec"]["facts"][0]["clipped"]),
            feedback=dict(name=plan["feedback"]["name"], delta=plan["feedback"]["delta"],
                          counted=plan["feedback"]["counted"], lo=plan["feedback"]["lo"],
                          status=plan["feedback_rec"]["status"], when=plan["feedback_rec"]["facts"][0].get("when"),
                          clipped=plan["feedback_rec"]["facts"][0]["clipped"]),
            c07_noise=dict(
                expert_before=expert_c07[1], expert_after=expert_c07[2], expert_clipped=expert_c07[3],
                feedback_before=feedback_c07[1], feedback_requested=feedback_c07[1] + plan["feedback"]["delta"],
                feedback_after=feedback_c07[2], feedback_clipped=feedback_c07[3],
            ),
        ), indent=1), flush=True)
        return

    stored = _stored_counted()
    counted_u = np.asarray(json.load(open(U_PATH))["u"], float)
    default_u = u_default()
    records = []

    rows = _pair(counted_u)
    for row in rows:
        _print_row("direct_imitation", row["trial"], row)
    for trial_name in ("N0", "C07"):
        _match([r for r in rows if r["trial"] == trial_name], stored, trial_name)
    records.append(dict(
        variant="direct_imitation", n_eval=1,
        effect=dict(kind="counted_u"),
        feasibility=dict(status="executed", reason="the counted controller is the stored rollout"),
        prediction="N0 valid at both timesteps and C07 invalid at both, matching the stored counted rows",
        prediction_holds=True,
        rows=rows,
    ))

    rows = _pair(default_u)
    for row in rows:
        _print_row("rules_only", row["trial"], row)
    n0_invalid = any(not r["valid"] for r in rows if r["trial"] == "N0")
    records.append(dict(
        variant="rules_only", n_eval=1,
        effect=dict(kind="construction_default"),
        feasibility=dict(status="feasible-but-unverified",
                         reason="the default vector is not a single-parameter effect; the oracle does not certify it"),
        prediction="N0 is invalid at at least one timestep",
        prediction_holds=n0_invalid,
        rows=rows,
    ))

    name, delta = plan["expert"]["name"], plan["expert"]["delta"]
    rows = _pair(counted_u, name, delta)
    for row in rows:
        _print_row("expert_guided", row["trial"], row)
    records.append(dict(
        variant="expert_guided", n_eval=1,
        effect=land_request._bare(plan["expert"]),
        feasibility=dict(status=plan["expert_rec"]["status"], reason=plan["expert_rec"]["reason"],
                         when=plan["expert_rec"]["facts"][0].get("when")),
        prediction="N0 valid both, C07 invalid both, and C07 touchdown line moves by less than 0.05 rad",
        prediction_holds=_expert_prediction(rows, stored),
        rows=rows,
    ))

    records.append(dict(
        variant="task_law", n_eval=1,
        effect=land_request._bare(plan["task"]),
        feasibility=dict(status=plan["task_rec"]["status"], reason=plan["task_rec"]["reason"],
                         clipped=plan["task_rec"]["facts"][0]["clipped"], ran=False),
        prediction="the body refuses absorb -0.02 before a rollout, because the step meets the low stop",
        prediction_holds=plan["task_rec"]["status"] == "failed" and plan["task_rec"]["facts"][0]["clipped"],
        rows=None,
    ))
    print("task_law no rollout", plan["task_rec"]["status"], plan["task"] , flush=True)

    name, delta = plan["feedback"]["name"], plan["feedback"]["delta"]
    rows = _pair(counted_u, name, delta)
    for row in rows:
        _print_row("task_law_feedback", row["trial"], row)
    records.append(dict(
        variant="task_law_feedback", n_eval=2,
        effect=land_request._bare(plan["feedback"]),
        feasibility=dict(status=plan["feedback_rec"]["status"], reason=plan["feedback_rec"]["reason"],
                         when=plan["feedback_rec"]["facts"][0].get("when"),
                         first=dict(status=plan["task_rec"]["status"], clipped=True, ran=False)),
        prediction="C07 touchdown rod, speed, capture point, and heel match the stored fall at both timesteps",
        prediction_holds=_feedback_prediction(rows, stored),
        rows=rows,
    ))

    report = _evaluate(records, stored)
    path = os.path.join(OUT, "phasec_c07.json")
    json.dump(dict(controller="ladder_L1_anchor_s8220",
                   note="five variants, equal budget cap 2, N0 and C07 only; not a 100-count; not a phi or waist_fly request",
                   plan=dict(expert=land_request._bare(plan["expert"]),
                             task=land_request._bare(plan["task"]),
                             feedback=land_request._bare(plan["feedback"])),
                   records=records, evaluator=report), open(path, "w"), indent=1)
    print("WROTE", path, flush=True)
    print("EVAL", json.dumps(report["variants"], indent=1), flush=True)
    print("BETTER", report["better_alternative"], "beats", report["beats_imitation"], flush=True)
    print("KEPT", [dict(variant=s["variant"], kept=s["kept"]) for s in report["variants"]], flush=True)


if __name__ == "__main__":
    main()
