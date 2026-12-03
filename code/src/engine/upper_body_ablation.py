"""Backward recovery with the upper body forced on, versus off.

Locked before the rollouts. This file does not write into the balance-law
worktree and it does not open that worktree's sealed list. k is 1. Neither
arm steps or grabs. The ankle servo stays on in both arms.
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))  # src on path
from movement_law.paths import REPO_S as _REPO, SRC_S as _SRC, MODELS_S as _MODELS, BASELINE_S as _BASELINE  # noqa: E402
import hashlib
import json
import os
import sys

import numpy as np

BAL_SRC = _SRC
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "results", "generalize_auto", "upper_body_ablation.json")
K = 1.0
BACKWARD = ("D2", "D4")
PREDICTION = (
    "On G1, with k fixed at 1, forcing the coordinated lean on passes strictly more "
    "of the backward pushes D2 and D4 than the same controller with that lean forced off."
)

# Their already-opened dev list. Copied here so the sealed N01-N17 list is not imported.
DEV = [
    dict(id="D1", push=[50, 0.15, [1, 0, 0]]),
    dict(id="D2", push=[50, 0.15, [-1, 0, 0]]),
    dict(id="D3", push=[120, 0.15, [1, 0, 0]]),
    dict(id="D4", push=[120, 0.15, [-1, 0, 0]]),
    dict(id="D5", push=[160, 0.15, [0, 1, 0]]),
    dict(id="D6", push=[70, 0.15, [1, 0, 0]], friction=0.5),
    dict(id="D7", push=[0, 0.15, [0, 0, 0]]),
]
HORIZON = 2.5
T_PUSH = 0.5
THRESHOLDS = dict(contact_n=5.0, quiet_s=0.4, v_max=0.20, w_max=0.6, up_end=0.90, h_frac=0.75, h_fall=0.55)


def _hash():
    spec = dict(k=K, backward=list(BACKWARD), prediction=PREDICTION, dev=DEV,
                horizon_s=HORIZON, t_push_s=T_PUSH, thresholds=THRESHOLDS)
    blob = json.dumps(spec, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


def _file_hash(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    if abs(K - 1.0) > 1e-12:
        raise SystemExit("k is not the locked value")
    if not OUT.startswith(HERE + os.sep):
        raise SystemExit("output left the worktree")
    sys.path.insert(0, BAL_SRC)
    from balance_law.body import prepare
    from balance_law.law import predict
    from balance_law.sim import Trial

    sources = {}
    for name in ("law.py", "sim.py", "body.py", "geom.py"):
        sources[name] = _file_hash(os.path.join(BAL_SRC, "balance_law", name))

    class Arm(Trial):
        def __init__(self, S, facts, situation, participate):
            super().__init__(S, facts, situation, "law", K, 0.0)
            self.participate = bool(participate)
            if abs(self.k - 1.0) > 1e-12:
                raise SystemExit("k moved")

        def _law(self, q, d, obs, t, e_xi):
            from balance_law.law import evaluate
            self._ankle(q, e_xi)
            self._trunk(q, obs["tilt"], scale=0.5)
            if not self.participate:
                return "without_upper"
            _results, _st, sets = evaluate(self.facts, obs["com"], obs["v"], self.situation)
            self._leans(q, sets.get("leans") or [], e_xi)
            return "with_upper"

    # Facing is a property of the sole, checked before any scored push.
    S0, facts0 = prepare("G1", {})
    soles = [f["sole"]["pts"] for f in facts0["feet"] if f["sole"] is not None]
    if not soles:
        raise SystemExit("no sole")
    toe = max(float(np.max(p[:, 0])) for p in soles)
    heel = min(float(np.min(p[:, 0])) for p in soles)
    if not (toe > heel and toe > 0 and heel < 0):
        raise SystemExit(f"facing check failed toe={toe} heel={heel}")
    print(f"FACING toe={toe:.4f} heel={heel:.4f} backward is -x", flush=True)

    plants = {(): (S0, facts0)}
    rows = []
    for cond in DEV:
        sit_key = ("friction", float(cond["friction"])) if "friction" in cond else ()
        if sit_key not in plants:
            plants[sit_key] = prepare("G1", dict(friction=cond["friction"]))
        S, facts = plants[sit_key]
        sit = dict(friction=cond["friction"]) if "friction" in cond else {}
        pred = predict(facts, sit, cond["push"])
        for participate, arm in ((False, "without_upper"), (True, "with_upper")):
            trial = Arm(S, facts, sit, participate)
            if trial.n_steps != 0 or trial.step is not None or trial.grab is not None:
                raise SystemExit("a fresh trial is already stepping")
            out = trial.run(cond["push"], horizon=HORIZON, t_push=T_PUSH, thresholds=THRESHOLDS)
            if trial.n_steps != 0 or trial.step is not None or trial.grab is not None:
                raise SystemExit(f"{cond['id']} {arm} stepped or grabbed")
            row = dict(id=cond["id"], arm=arm, ok=bool(out["ok"]), reason=out["reason"],
                       k=K, decision=out["decision"], end_v=out["end_v"],
                       backward=cond["id"] in BACKWARD,
                       pred_choice=pred["choice"], pred_recoverable=bool(pred["recoverable"]))
            rows.append(row)
            print(f"ARM {cond['id']} {arm} ok={row['ok']} reason={row['reason']} decision={row['decision']}",
                  flush=True)
            del trial

    def _passes(arm):
        return sum(1 for r in rows if r["arm"] == arm and r["backward"] and r["ok"])

    held = _passes("with_upper") > _passes("without_upper")
    doc = dict(sha256=_hash(), sources=sources, k=K, prediction=PREDICTION,
               prediction_holds=bool(held), kept=False,
               backward_passes=dict(with_upper=_passes("with_upper"), without_upper=_passes("without_upper")),
               toe_x=toe, heel_x=heel, rows=rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(doc, open(OUT, "w"), indent=1)
    print(f"PREDICTION holds {held} with {_passes('with_upper')} without {_passes('without_upper')}", flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
