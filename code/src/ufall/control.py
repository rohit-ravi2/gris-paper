"""Positive control for the balance oracle (Experiment B, 2026-11-03).

Before the oracle classifies the gb1 failures it has to recover states that are known to be recoverable. A ladder of
pushes from the settled stand on flat ground, three directions, rising impulse. For every rung: v5.1's own outcome
(the gb1 rollout, same horizon and pass rule) and the oracle's search from the push-end state under v5.1.

Reading: the oracle is admissible as a classifier only if it recovers every rung v5.1 recovers; a rung where v5.1
fails and the oracle recovers is the first "recovery v5.1 cannot produce", to be replayed independently (0.5 ms).

Usage: PYTHONPATH=src python -m ufall.control v51 [dt]      v5.1 on the ladder
       PYTHONPATH=src python -m ufall.control snap [dt]     push-end states under v5.1
       PYTHONPATH=src python -m ufall.control search [evals]
       PYTHONPATH=src python -m ufall.control table
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

OUT = RESULTS / "unified" / "fall" / "control"
DIRS = {"fwd": [1.0, 0.0, 0.0], "back": [-1.0, 0.0, 0.0], "left": [0.0, 1.0, 0.0]}
FORCES = [40, 80, 120, 160, 220]
DUR = 0.15           # s; impulse 6–33 N·s on 33 kg (Δv 0.18–1.0 m/s); the dev failures on flat sit at 24–27 N·s


def rows():
    return [dict(id=f"P{k}{F}", robot="G1", push=[float(F), DUR, v], kind="flat", set="control")
            for k, v in DIRS.items() for F in FORCES]


def by_id(rid):
    return next((r for r in rows() if r["id"] == rid), None)


def v51(dt=1e-3):
    import wbc.grid as Gm
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    with Pool(int(os.environ.get("SNAP_PROCS", "8"))) as pool:
        recs = pool.starmap(_cell, [(r, dt, P) for r in rows()])
    out = {r["id"]: dict(ok=rec["ok"], reason=rec.get("reason"), decision=rec.get("decision")) for r, rec in zip(rows(), recs)}
    (OUT / f"v51_{dt:g}.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print("V51", k, v["ok"], v["reason"], flush=True)


def _cell(row, dt, P):
    import wbc.grid as Gm
    rec = Gm.run_cell(row, dt, P)
    rec.pop("trace", None)
    return rec


def snap(dt=1e-3):
    import wbc.grid as Gm
    from ufall import oracle as O
    from multiprocessing import Pool
    O.SNAP.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    with Pool(int(os.environ.get("SNAP_PROCS", "8"))) as pool:
        list(pool.imap_unordered(O._snap_one, [(r, dt, P, 0.0) for r in rows()]))


def search(evals=2000):
    from ufall import oracle as O
    for r in rows():
        o = O.OUTD / f"{r['id']}_opt.json"
        if o.exists() and json.loads(o.read_text()).get("evals", 0) >= evals:
            continue
        O.opt(r["id"], evals, procs=int(os.environ.get("TRAJ_PROCS", "12")))


def table(dt=1e-3):
    from ufall import oracle as O
    v = json.loads((OUT / f"v51_{dt:g}.json").read_text()) if (OUT / f"v51_{dt:g}.json").exists() else {}
    print("rung        impulse  v5.1   oracle  J       up    z/h0  v     w     bad   limit_joint")
    for r in rows():
        o = O.OUTD / f"{r['id']}_opt.json"
        b = json.loads(o.read_text())["best"] if o.exists() else None
        imp = r["push"][0] * r["push"][1]
        vs = v.get(r["id"], {})
        print(f"{r['id']:10s} {imp:6.1f}  {str(vs.get('ok', '-')):6s}", end=" ")
        if b:
            print(f"{'OK' if b['ok'] else 'no':6s} {b['J']:7.3f} {b['up_end']:5.2f} {b['z_end_frac']:5.2f} {b['v_end']:5.2f} {b['w_end']:5.2f} {b.get('bad_frac', 0):5.2f} {b['limit_joint']}")
        else:
            print("-")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "v51":
        v51(float(a[1]) if len(a) > 1 else 1e-3)
    elif a[0] == "snap":
        snap(float(a[1]) if len(a) > 1 else 1e-3)
    elif a[0] == "search":
        search(int(a[1]) if len(a) > 1 else 2000)
    elif a[0] == "table":
        table()
