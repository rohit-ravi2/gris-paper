"""Commit-state snapshots: run the v5.1 margin policy with the time-budget commit (reach time of the v1 tuck, 0.395 s)
on every non-strip gb1 dev row once, and save the full plant state at the moment of commit. Fall trajectories are then
optimised from these states, without re-running the balance controller (most of a trial's cost).

Output: results/unified/fall/snap/<id>_<dt>.npz (qpos, qvel, time, t_commit, push end) for rows that commit.
Usage: PYTHONPATH=src python -m ufall.snap [dt]
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

OUT = RESULTS / "unified" / "fall" / "snap"


class _Stop(Exception):
    pass


def snap_row(row, dt, P):
    import wbc.grid as Gm
    from ufall.harness import fall_trial, FallMode
    from ubal.margin_policy import MarginPolicy
    sit = Gm._situation(row)
    box = {}

    def snapper(R, d, t, ctx):
        box.update(qpos=d.qpos.copy(), qvel=d.qvel.copy(), time=float(d.time), t_commit=float(t))
        return FallMode("limp", R, d.qpos[R["qad"]])

    rec = fall_trial(row, sit, dt, mode="tuck_early", policy=lambda c, S, f: MarginPolicy(c, S, f, sit),
                     fall_factory=snapper, P=P)
    return rec, box


def main(dt=1e-3):
    import wbc.grid as Gm
    from wbc.bench_g1 import sample
    OUT.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    rows = [r for r in sample("dev") if r["kind"] != "narrow_x"]
    from multiprocessing import Pool
    with Pool(int(os.environ.get("SNAP_PROCS", "8"))) as pool:
        list(pool.imap_unordered(_one, [(r, dt, P) for r in rows]))


def _one(args):
    row, dt, P = args
    if True:  # one row
        p = OUT / f"{row['id']}_{dt:g}.npz"
        pj = OUT / f"{row['id']}_{dt:g}.json"
        if pj.exists():
            return
        try:
            rec, box = snap_row(row, dt, P)
        except Exception as exc:  # plant instability (e.g. D021 at 0.5 ms) is recorded, not hidden
            rec, box = dict(id=row["id"], reason=f"ERROR {exc}"), {}
        f, dur, _ = row["push"]
        if box:
            np.savez(p, push_end=P["t_push_s"] + float(dur), **box)
        meta = dict(id=row["id"], kind=row["kind"], reason=rec.get("reason"), commit=rec.get("commit"),
                    t_commit=rec.get("t_commit"), snap=p.name if p.exists() else None)
        pj.write_text(json.dumps(meta, default=str))
        print("SNAP", json.dumps(meta, default=str), flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1e-3)
