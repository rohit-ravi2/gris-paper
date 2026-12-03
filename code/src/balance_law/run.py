"""Preregistered balance matrix.

`register` writes the matrix and does not roll anything out.
`shakedown` checks that a settled robot stands and that the set changes with the situation.
`dev` tunes on the dev list only and writes whether the preregistered gate improved on lipm-v1.
`held` runs the sealed list once, and only after that gate has passed.
lipm-v1's files stay in results/balance/. This file writes results/balance/<formula>/.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from balance_law.body import prepare
from balance_law.law import predict
from balance_law import geom as G
from balance_law.sim import STIFF, Trial

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Frozen before any scored rollout. The hash of this object is the registration.
# lipm-v1 (H_max/(M ω h), opened held-out, 4/7 dev and 15/51 held) stays on disk and is not retuned.
FORMULA = "lipm-v7"
FORMULA_TEXT = (
    "Same capturable set as lipm-v4. Ankle set unchanged. Upper-body authority is the gravity-line shift each "
    "joint group can hold with the shared servo and no push. A candidate offset is one of 0.05, 0.10, 0.20, 0.35, "
    "0.50, 0.80, 1.10, 1.60 rad, cut by the joint's remaining range. Each sign is ramped over that angle's "
    "rest-to-rest time and then held for the quiet window. A hold counts only when the mean foot-contact count "
    "stays at or above 2, mean torso up-alignment stays at or above up_end, and mean COM height stays at or above "
    "h_frac times the settled height. A sign stops at its first failure. The generator is the shorter of the two "
    "held directions at that same angle, discounted by exp(-omega * T). The set is the ankle set Minkowski-summed "
    "with those generators. One effect leans every holdable group at once. There is no separate hip-only or "
    "arm-only recovery. Ankle still wins inside its own set. A step holds the stance ankle set and does not reuse "
    "the lean. The foot target is the placement computed before the swing. A completed step records the distance "
    "from that target to the foot, and the ankle pitch solved for that placement before the swing against the "
    "ankle pitch at the end of the swing. The solved ankle is not commanded. "
    "The executed lean's destination is that same clipped held pose. The joints move to it at k times the "
    "rest-to-rest average rate of that pose. They do not travel through the opposite angle. On a joint the lean "
    "is driving, the command is the settled angle plus that offset. The tilt servo does not add a second offset "
    "on those joints, because the measured shift was taken with every other joint at the settled pose. Joints "
    "the lean is not driving still take the tilt hold. A state outside the set is predicted not recoverable, "
    "and the execution still applies that same clipped pose. k is the only tuned number. "
    "After the dev winner is frozen, the same seven conditions are run once more at that k with the upper-body "
    "groups removed. That comparison is reported and is not part of the gate."
)
# v1 dev, already scored, is the bar this version has to clear. Cited here before v2 is run.
GATE = dict(baseline_passes=4, baseline_correct=4, baseline_n=7,
            rule="improves if passes > baseline_passes, or passes >= baseline_passes and correct > baseline_correct")
OUT = os.path.join(ROOT, "results", "balance", FORMULA)
HORIZON = 2.5
T_PUSH = 0.5
THRESHOLDS = dict(contact_n=5.0, quiet_s=0.4, v_max=0.20, w_max=0.6, up_end=0.90, h_frac=0.75, h_fall=0.55)
CANDIDATES = {
    "pd": [dict(k=0.15), dict(k=0.35), dict(k=0.60), dict(k=1.00)],
    "cp": [dict(k=0.25, margin=0.0), dict(k=0.25, margin=0.03), dict(k=0.50, margin=0.0), dict(k=0.50, margin=0.03)],
    "law": [dict(k=0.15), dict(k=0.35), dict(k=0.60), dict(k=1.00)],
}
DEV = [
    dict(id="D1", robot="G1", push=[50, 0.15, [1, 0, 0]]),
    dict(id="D2", robot="G1", push=[50, 0.15, [-1, 0, 0]]),
    dict(id="D3", robot="G1", push=[120, 0.15, [1, 0, 0]]),
    dict(id="D4", robot="G1", push=[120, 0.15, [-1, 0, 0]]),
    dict(id="D5", robot="G1", push=[160, 0.15, [0, 1, 0]]),
    dict(id="D6", robot="G1", push=[70, 0.15, [1, 0, 0]], friction=0.5),
    dict(id="D7", robot="G1", push=[0, 0.15, [0, 0, 0]]),
]
# Fresh sealed list. None of these is H01-H17. Not run unless the dev gate passes.
HELD = [
    dict(id="N01", push=[40, 0.20, [1, 0, 0]]),
    dict(id="N02", push=[100, 0.08, [1, 0, 0]]),
    dict(id="N03", push=[140, 0.12, [-1, 0, 0]]),
    dict(id="N04", push=[55, 0.16, [0, 1, 0]]),
    dict(id="N05", push=[90, 0.10, [1, -1, 0]]),
    dict(id="N06", push=[60, 0.12, [1, 0, 0]], friction=0.2),
    dict(id="N07", push=[90, 0.10, [-1, 0, 0]], friction=0.4),
    dict(id="N08", push=[70, 0.12, [1, 0, 0]], slope_deg=5),
    dict(id="N09", push=[30, 0.15, [-1, 0, 0]], slope_deg=12),
    dict(id="N10", push=[40, 0.12, [0, 1, 0]], payload=[2.0, [0.08, 0.05, 0.12]]),
    dict(id="N11", push=[0, 0.15, [0, 0, 0]], payload=[5.0, [0.0, 0.0, 0.2]]),
    dict(id="N12", push=[80, 0.10, [1, 0, 0]], narrow_x=0.08),
    dict(id="N13", push=[30, 0.12, [0, -1, 0]], narrow_x=0.04),
    dict(id="N14", push=[50, 0.15, [1, 0, 0]], stair_h=0.08),
    dict(id="N15", push=[70, 0.12, [1, 0, 0]], delay_s=0.06),
    dict(id="N16", push=[110, 0.10, [-1, 0, 0]], delay_s=0.03),
    dict(id="N17", push=[140, 0.15, [1, 0, 0]], rail=True),
]
BODIES = ["G1", "H1", "T1"]


def _spec():
    return dict(formula=FORMULA, formula_text=FORMULA_TEXT, gate=GATE,
                horizon_s=HORIZON, t_push_s=T_PUSH, stiff=STIFF,
                thresholds=THRESHOLDS, candidates=CANDIDATES, dev=DEV, held=HELD, bodies=BODIES,
                pass_rule="no non-foot ground contact above contact_n, height stays above h_fall*h0, "
                          "torso up-alignment stays above 0.5, and the last quiet_s averages under v_max, "
                          "under w_max, above up_end, and above h_frac*h0",
                prediction="impulse J=F*duration at the COM, then DCM growth over delay_s; recoverable iff some effect is feasible. "
                          "Self-prediction accuracy is correct/n on the derived-law rows, correct meaning pred_recoverable == stood.")


def _hash(spec):
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def register():
    os.makedirs(OUT, exist_ok=True)
    spec = _spec()
    spec["sha256"] = _hash(spec)
    spec["registered_unix"] = time.time()
    path = os.path.join(OUT, "PREREG.json")
    with open(path, "w") as f:
        json.dump(spec, f, indent=2)
    print(path, spec["sha256"])
    return spec


def _situation(cond):
    sit = {}
    for k in ("friction", "slope_deg", "payload", "narrow_x", "stair_h", "rail", "delay_s"):
        if k in cond:
            sit[k] = cond[k]
    if "payload" in sit:
        sit["payload"] = (sit["payload"][0], tuple(sit["payload"][1]))
    return sit


def _one(robot, cond, method, params):
    sit = _situation(cond)
    S, facts = prepare(robot, sit)
    pred = predict(facts, sit, cond["push"])
    trial = Trial(S, facts, sit, method, params.get("k", 0.35), params.get("margin", 0.0))
    out = trial.run(cond["push"], horizon=HORIZON, t_push=T_PUSH, thresholds=THRESHOLDS)
    out["id"] = cond["id"]
    out["robot"] = robot
    out["pred_recoverable"] = bool(pred["recoverable"])
    out["pred_choice"] = pred["choice"]
    out["pred_xi"] = [round(x, 4) for x in pred["xi"]]
    out["ankle_area"] = round(pred["ankle_area"], 5)
    out["match"] = bool(pred["recoverable"]) == bool(out["ok"]) if method == "law" else None
    out["shift"] = [round(float(x), 4) for x in pred.get("shift", [])]
    # kinds values are ints
    out["kinds"] = {k: int(v) for k, v in out.get("kinds", {}).items()}
    return out


def shakedown():
    """Engineering check only. Not a scored condition. Quiet stance, then one small push, then set areas."""
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for robot in BODIES:
        t0 = time.time()
        S, facts = prepare(robot, {})
        areas = {}
        for name, cond in (
            ("flat", {}),
            ("mu0.12", dict(friction=0.12)),
            ("delay80", dict(delay_s=0.08)),
            ("slope8", dict(slope_deg=8)),
            ("narrow", dict(narrow_x=0.06)),
            ("payload", dict(payload=(4.0, (0.20, 0.0, 0.05)))),
        ):
            if name == "flat":
                f = facts
                Ss = S
            else:
                Ss, f = prepare(robot, cond)
            pr = predict(f, cond, [0, 0.15, [0, 0, 0]])
            areas[name] = round(pr["ankle_area"], 5)
        trial = Trial(S, facts, {}, "law", 0.35, 0.0)
        quiet = trial.run([0, 0.15, [0, 0, 0]], horizon=HORIZON, t_push=T_PUSH, thresholds=THRESHOLDS)
        trial2 = Trial(S, facts, {}, "law", 0.35, 0.0)
        push = trial2.run([50, 0.15, [1, 0, 0]], horizon=HORIZON, t_push=T_PUSH, thresholds=THRESHOLDS)
        row = dict(robot=robot, seconds=round(time.time() - t0, 1), mass=round(facts["mass"], 2),
                   h=round(facts["h"], 3), omega=round(facts["omega"], 3),
                   feet=[(f["side"], f["ankle_pitch"] is not None, f["has_roll"], round(f["tau_pitch"], 1), len(f["reach"])) for f in facts["feet"]],
                   arms=len(facts["arms"]), d_hip=None, areas=areas,
                   quiet=quiet["ok"], quiet_reason=quiet["reason"],
                   push50=push["ok"], push_reason=push["reason"], push_kinds=push["kinds"])
        # hip offset at the flat settle
        from balance_law.law import build_sets, capture_state
        st = capture_state(facts, facts["com"], np.zeros(3), 0.0)
        sets = build_sets(facts, st, 1.0)
        row["d_hip"] = [round(x, 4) for x in sets["d_hip"]]
        row["d_arm"] = [round(x, 4) for x in sets["d_arm"]]
        row["sole_area"] = round(G.area(facts["sole"]), 5)
        print(json.dumps(row))
        rows.append(row)
    with open(os.path.join(OUT, "shakedown.json"), "w") as f:
        json.dump(rows, f, indent=2)
    return rows


def _load_prereg():
    path = os.path.join(OUT, "PREREG.json")
    spec = json.load(open(path))
    expect = _hash(_spec())
    # the file's hash was computed on the spec without the hash and timestamp fields
    bare = {k: spec[k] for k in spec if k not in ("sha256", "registered_unix")}
    got = _hash(bare)
    if got != spec["sha256"]:
        raise SystemExit(f"PREREG.json does not match its hash ({got} vs {spec['sha256']})")
    if got != expect:
        raise SystemExit("code constants do not match PREREG.json; re-register before scoring")
    return spec


def _better(a, b):
    """True if candidate summary a beats b. More passes, then lower mean end speed."""
    if a["passes"] != b["passes"]:
        return a["passes"] > b["passes"]
    return a["mean_end_v"] < b["mean_end_v"]


def _law_correct(rows):
    return sum(1 for r in rows if r.get("match"))


def dev():
    """Dev split only. Writes the gate. Does not open the sealed list."""
    spec = _load_prereg()
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "rows.jsonl"), "w").close()
    dev_rows = []
    summary = {m: [] for m in CANDIDATES}
    t0 = time.time()
    for method, cands in CANDIDATES.items():
        for ci, params in enumerate(cands):
            passes = 0
            speeds = []
            rows = []
            for cond in spec["dev"]:
                rec = _one(cond["robot"], cond, method, params)
                rec["candidate"] = ci
                rows.append(rec)
                passes += int(rec["ok"])
                if rec.get("end_v") is not None:
                    speeds.append(rec["end_v"])
                with open(os.path.join(OUT, "rows.jsonl"), "a") as fh:
                    fh.write(json.dumps(dict(rec, split="dev")) + "\n")
                print(f"DEV {method} c{ci} {cond['id']} ok={rec['ok']} {rec['reason']} pred={rec['pred_choice']} match={rec['match']} {time.time()-t0:.0f}s", flush=True)
            correct = _law_correct(rows) if method == "law" else None
            summary[method].append(dict(candidate=ci, params=params, passes=passes, correct=correct,
                                         mean_end_v=float(np.mean(speeds)) if speeds else 99.0, rows=rows))
            dev_rows.extend(rows)
            if method == "law":
                print(f"DEV law c{ci} passes={passes}/{len(rows)} correct={correct}/{len(rows)}", flush=True)
    frozen = {}
    frozen_rows = {}
    for method, items in summary.items():
        best = items[0]
        for item in items[1:]:
            if _better(item, best):
                best = item
        frozen[method] = dict(candidate=best["candidate"], params=best["params"], passes=best["passes"],
                              correct=best["correct"], mean_end_v=best["mean_end_v"])
        frozen_rows[method] = best["rows"]
        print("FREEZE", method, frozen[method], flush=True)
    gate_spec = spec["gate"]
    law = frozen["law"]
    improved = bool(law["passes"] > gate_spec["baseline_passes"] or (
        law["passes"] >= gate_spec["baseline_passes"] and (law["correct"] or 0) > gate_spec["baseline_correct"]))
    gate = dict(sha256=spec["sha256"], improved=improved, passes=law["passes"], correct=law["correct"],
                n=len(frozen_rows["law"]), baseline_passes=gate_spec["baseline_passes"],
                baseline_correct=gate_spec["baseline_correct"], rule=gate_spec["rule"])
    with open(os.path.join(OUT, "dev_scores.json"), "w") as f:
        json.dump(dict(rows=dev_rows, summary=[{**{k: v for k, v in s.items() if k != "rows"}, "method": m}
                                                for m, items in summary.items() for s in items],
                       frozen=frozen, gate=gate), f, indent=2)
    with open(os.path.join(OUT, "frozen.json"), "w") as f:
        json.dump(dict(sha256=spec["sha256"], frozen=frozen), f, indent=2)
    with open(os.path.join(OUT, "gate.json"), "w") as f:
        json.dump(gate, f, indent=2)
    print("GATE", json.dumps(gate), flush=True)
    ablation = _ablation(spec, frozen["law"], frozen_rows["law"])
    with open(os.path.join(OUT, "ablation.json"), "w") as f:
        json.dump(dict(sha256=spec["sha256"], k=frozen["law"]["params"], rows=ablation), f, indent=2)
    print("DONE_DEV", time.time() - t0, flush=True)
    return gate


def _ablation(spec, law_frozen, with_rows):
    """Same dev pushes, upper body removed. Declared before the run. Not a gate input."""
    k = float(law_frozen["params"].get("k", 0.35))
    margin = float(law_frozen["params"].get("margin", 0.0))
    by = {r["id"]: r for r in with_rows}
    rows = []
    for cond in spec["dev"]:
        sit = _situation(cond)
        S, facts = prepare(cond["robot"], sit)
        bare = dict(facts)
        bare["groups"] = []
        pred = predict(bare, sit, cond["push"])
        trial = Trial(S, bare, sit, "law", k, margin)
        out = trial.run(cond["push"], horizon=HORIZON, t_push=T_PUSH, thresholds=THRESHOLDS)
        base = by.get(cond["id"], {})
        direction = cond["push"][2]
        backward = float(direction[0]) < 0 and abs(float(direction[0])) >= abs(float(direction[1]))
        row = dict(id=cond["id"], backward=bool(backward),
                   with_ok=bool(base.get("ok")), with_reason=base.get("reason"), with_pred=base.get("pred_choice"),
                   without_ok=bool(out["ok"]), without_reason=out["reason"],
                   without_pred=pred["choice"], without_recoverable=bool(pred["recoverable"]))
        rows.append(row)
        print(f"ABLATE {cond['id']} backward={int(row['backward'])} with={int(row['with_ok'])} {row['with_reason']} "
              f"without={int(row['without_ok'])} {row['without_reason']} pred={row['without_pred']}", flush=True)
    back = [r for r in rows if r["backward"]]
    print(f"ABLATE backward with={sum(int(r['with_ok']) for r in back)}/{len(back)} "
          f"without={sum(int(r['without_ok']) for r in back)}/{len(back)}", flush=True)
    return rows


def held():
    """Sealed list. Refuses unless this registration's dev gate passed."""
    spec = _load_prereg()
    gate_path = os.path.join(OUT, "gate.json")
    if not os.path.exists(gate_path):
        raise SystemExit("no dev gate on disk; run dev before held")
    gate = json.load(open(gate_path))
    if gate.get("sha256") != spec["sha256"]:
        raise SystemExit("gate.json is from a different registration")
    if not gate.get("improved"):
        raise SystemExit("dev gate did not improve on lipm-v1; held-out stays sealed")
    frozen = json.load(open(os.path.join(OUT, "frozen.json")))["frozen"]
    held_rows = []
    t0 = time.time()
    for cond in spec["held"]:
        for robot in spec["bodies"]:
            for method, fr in frozen.items():
                rec = _one(robot, dict(cond, robot=robot), method, fr["params"])
                held_rows.append(rec)
                with open(os.path.join(OUT, "rows.jsonl"), "a") as fh:
                    fh.write(json.dumps(dict(rec, split="held")) + "\n")
                print(f"HELD {robot} {method} {cond['id']} ok={rec['ok']} {rec['reason']} pred={rec['pred_choice']} match={rec['match']} {time.time()-t0:.0f}s", flush=True)
    dev_rows = json.load(open(os.path.join(OUT, "dev_scores.json")))["rows"]
    with open(os.path.join(OUT, "heldout.json"), "w") as f:
        json.dump(dict(sha256=spec["sha256"], frozen=frozen, rows=held_rows), f, indent=2)
    _report(spec, frozen, dev_rows, held_rows)
    print("DONE_HELD", time.time() - t0, flush=True)


def _report(spec, frozen, dev_rows, held_rows):
    lines = ["# Balance law — scored matrix", "",
             f"Registration `{spec['sha256'][:12]}`. Formula `{spec['formula']}`. Stiffness {spec['stiff']} rad/s fixed.",
             "",
             "Dev is G1 only and chooses one of four candidates per method. Held-out is G1, H1 and T1 with that candidate frozen.",
             ""]
    lines.append("## Dev passes")
    lines.append("")
    for method, fr in frozen.items():
        lines.append(f"- {method}: candidate {fr['candidate']} params {fr['params']} — {fr['passes']}/7")
    # held counts
    lines += ["", "## Held-out passes", ""]
    bodies = spec["bodies"]
    methods = list(frozen)
    header = "| condition | " + " | ".join(f"{b} {m}" for b in bodies for m in methods) + " |"
    sep = "|" + "---|" * (1 + len(bodies) * len(methods))
    lines += [header, sep]
    by = {}
    for r in held_rows:
        by[(r["id"], r["robot"], r["method"])] = r
    ids = []
    for r in held_rows:
        if r["id"] not in ids:
            ids.append(r["id"])
    tot = {(b, m): 0 for b in bodies for m in methods}
    for i in ids:
        cells = []
        for b in bodies:
            for m in methods:
                r = by[(i, b, m)]
                mark = "pass" if r["ok"] else r["reason"]
                cells.append(mark)
                tot[(b, m)] += int(r["ok"])
        lines.append(f"| {i} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Pass counts")
    lines.append("")
    for b in bodies:
        for m in methods:
            lines.append(f"- {b} {m}: {tot[(b, m)]}/{len(ids)}")
    # prediction, law only, one per (body, condition) — the prediction does not depend on k,
    # but it was recomputed per method. Use the law rows.
    lines += ["", "## Prediction (derived set vs derived-law outcome)", ""]
    tp = fp = tn = fn = 0
    for i in ids:
        for b in bodies:
            r = by[(i, b, "law")]
            pred, ok = r["pred_recoverable"], r["ok"]
            if pred and ok:
                tp += 1
            elif pred and not ok:
                fp += 1
            elif not pred and not ok:
                tn += 1
            else:
                fn += 1
    n = tp + fp + tn + fn
    lines.append(f"n={n} accuracy={(tp+tn)/n if n else 0:.3f}  TP={tp} FP={fp} TN={tn} FN={fn}")
    lines.append("")
    lines.append("FP: the set said recoverable and the law fell. FN: the set said not recoverable and the law stood.")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "REPORT.md"), "w") as f:
        f.write(text)
    print(text)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "register"
    if cmd == "register":
        register()
    elif cmd == "shakedown":
        shakedown()
    elif cmd == "dev":
        dev()
    elif cmd == "held":
        held()
    else:
        raise SystemExit("usage: register | shakedown | dev | held")


if __name__ == "__main__":
    main()
