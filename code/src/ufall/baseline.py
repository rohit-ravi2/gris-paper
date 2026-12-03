"""Baseline falls: every v5.1 gb1 dev failure (both-dt grade) at 1 ms, fall modes rigid / soft / limp.
Usage: PYTHONPATH=src python -m ufall.baseline [run|summary] [ids...]"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

OUT = RESULTS / "unified" / "fall" / "baseline"
V51 = RESULTS / "unified" / "gb1" / "993b5cb0f13b_margin"
MODES = [m for m in os.environ.get("FALL_MODES", "rigid,soft,limp").split(",")]


def fail_rows(split="dev"):
    from wbc.bench_g1 import sample
    bad = set()
    for p in (V51 / split).glob("*_*.json"):
        r = json.loads(p.read_text())
        if not r["ok"]:
            bad.add(r["id"])
    # strip scenes have no floor (the strip is the only surface): a fall there has no impact to measure
    return [r for r in sample(split) if r["id"] in bad and r["kind"] != "narrow_x"]


def run(ids=None, split="dev"):
    import wbc.grid as Gm
    from ufall.harness import fall_trial
    from ubal.margin_policy import MarginPolicy
    OUT.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    if os.environ.get("FALL_ROWS") == "all":
        from wbc.bench_g1 import sample
        ids = [r["id"] for r in sample(split) if r["kind"] != "narrow_x"]
    rows = [r for r in (fail_rows(split) if not ids else
                        [x for s in ("dev", "held") for x in __import__("wbc.bench_g1", fromlist=["sample"]).sample(s)
                         if x["id"] in ids])]
    for row in rows:
        sit = Gm._situation(row)
        for mode in MODES:
            tag = os.environ.get("FALL_TAG", "")
            path = OUT / f"{row['id']}_{mode}{tag}.json"
            if path.exists():
                continue
            try:
                rec = fall_trial(row, sit, 1e-3, mode=mode, policy=lambda c, S, f: MarginPolicy(c, S, f, sit), P=P)
            except Exception as exc:
                rec = dict(id=row["id"], kind=row["kind"], mode=mode, fell=False, reason=f"ERROR {exc}")
            path.write_text(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
            print("FALL", json.dumps({k: rec.get(k) for k in ("id", "kind", "mode", "reason", "worst_bw", "head_hit",
                                                               "up_end", "com_z_end")}), flush=True)


def summary():
    recs = [json.loads(p.read_text()) for p in OUT.glob("*.json")]
    res = {}
    for mode in MODES:
        R = [r for r in recs if r["mode"] == mode and r.get("fell")]
        if not R:
            continue
        pk = {g: [r["peak_bw"][g] for r in R] for g in R[0]["peak_bw"]}
        res[mode] = dict(n=len(R), head_hit=sum(r["head_hit"] for r in R),
                         worst_bw_median=round(float(np.median([r["worst_bw"] for r in R])), 2),
                         peak_bw_median={g: round(float(np.median(v)), 2) for g, v in pk.items()},
                         peak_bw_max={g: round(float(np.max(v)), 2) for g, v in pk.items()},
                         wrist_over_2bw=sum(r["peak_bw"]["wrist"] > 2 for r in R),
                         qd_peak_rated_median=round(float(np.median([r["qd_peak_rated"] for r in R])), 2),
                         com_vz_median=round(float(np.median([r["com_vz_before_impact"] for r in R])), 2))
    (OUT.parent / "baseline_summary.json").write_text(json.dumps(res, indent=1))
    print("SUMMARY", json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:] or ["run"]
    (summary if a[0] == "summary" else lambda: run(a[1:] or None))()
