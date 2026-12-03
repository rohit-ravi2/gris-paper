"""Core diagnostics: for each failing scoreboard row, which single core capability (counterfactual) would make the
predictor call it recoverable. Ranks what to add to the core by the rows it unlocks. Diagnostic only.

Capabilities:
  base        the current core
  lean        support dilated by the body's holdable hip+arm gravity-line shift (law v1 d_hip + d_arm, body-derived)
  grab        rail position as a hand support point (rail rows only)
  reach1.5    leg reach × 1.5 (is reach binding?)
  fast0.7     swing times × 0.7 (is step time binding?)
  nofric      friction unbounded (is friction binding?)
  nopush      same situation, no push (is the starting stance itself balanced?)
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from movement_law.paths import RESULTS  # noqa: E402
from balance_law.body import prepare  # noqa: E402
from balance_law.law import predict as law_predict  # noqa: E402
from wbc.grid import rows, _situation  # noqa: E402
from ubal import plan as PL  # noqa: E402
from ubal.capture import predict  # noqa: E402


def main():
    sb = sys.argv[1] if len(sys.argv) > 1 else "0a01c2bea33a_u6"
    D = RESULTS / "unified" / "j2" / sb
    todo, P = rows("held")
    out = []
    for row in todo:
        r1 = json.loads((D / f"held_{row['id']}_{row['robot']}_0.001.json").read_text())
        r2 = json.loads((D / f"held_{row['id']}_{row['robot']}_0.0005.json").read_text())
        if r1["ok"] and r2["ok"]:
            continue
        sit = _situation(row)
        S, facts = prepare(row["robot"], sit)
        sh = law_predict(facts, sit, row["push"])["shift"]
        lean = (abs(sh[0]) + abs(sh[2]), abs(sh[1]) + abs(sh[3]))
        res = {}
        variants = [("base", {}, {}), ("lean", {}, dict(dilate=lean)), ("grab", {"_rail": True}, {}),
                    ("reach1.5", {"_reach": 1.5}, {}), ("fast0.7", {}, dict(tscale=0.7)),
                    ("nofric", {"_nofric": True}, {}), ("nopush", {"_nopush": True}, {})]
        if os.environ.get("DIAG_SET") == "full":
            variants = [("base", {}, {}), ("lean", {}, dict(dilate=lean)),
                        ("lean+grab", {"_rail": True}, dict(dilate=lean)),
                        ("lean+fast0.7", {}, dict(dilate=lean, tscale=0.7)), ("nopush", {"_nopush": True}, {})]
        for name, extra, cf in variants:
            if "grab" in name and not sit.get("rail"):
                continue
            PL.CF.update(dilate=None, tscale=1.0)
            PL.CF.update(cf)
            pr = predict(S, facts, row["push"], dict(sit, **extra))
            res[name] = (pr.get("recoverable"), pr.get("mode"))
        PL.CF.update(dilate=None, tscale=1.0)
        rec = dict(id=row["id"], robot=row["robot"], outcome=(r1["ok"], r2["ok"]), reason=r1["reason"],
                   lean_m=[round(x, 3) for x in lean], cf={k: list(v) for k, v in res.items()})
        out.append(rec)
        print(rec["id"], rec["robot"], rec["reason"], "lean", rec["lean_m"],
              {k: v[0] for k, v in res.items()}, flush=True)
    path = RESULTS / "unified" / "ubal" / f"diagnose_{sb}_{os.environ.get('DIAG_SET', 'single')}.json"
    path.write_text(json.dumps(out, indent=1))
    unlock = {}
    for r in out:
        if r["cf"]["base"][0]:
            continue
        for k, v in r["cf"].items():
            if k != "base" and v[0]:
                unlock.setdefault(k, []).append(f"{r['id']}_{r['robot']}")
    print("UNLOCK", json.dumps({k: (len(v), v) for k, v in unlock.items()}), flush=True)


if __name__ == "__main__":
    main()
