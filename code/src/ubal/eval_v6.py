"""Evaluate a MarginV6 flag set on the positive-control ladder and the gb1 dev set (both at 1 ms by default), under
the frozen pass rule, against v5.1's recorded outcomes. Results: results/unified/fall/v6/<flags>/<split>_<dt>.json.

Usage: PYTHONPATH=src python -m ubal.eval_v6 <flags|v51> <ladder|dev|held> [dt] [procs]
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

from movement_law.paths import RESULTS

OUT = RESULTS / "unified" / "fall" / "v6"


def _cell(args):
    row, dt, flags = args
    import wbc.grid as Gm
    from wbc.run import rollout
    from ubal.margin_policy import MarginPolicy
    from ubal.margin_v6 import MarginV6
    P = json.loads(Gm.PREREG.read_text())
    sit = Gm._situation(row)
    if flags == "v51":
        stepper = lambda ctl, S, facts: MarginPolicy(ctl, S, facts, sit)  # noqa: E731
    else:
        stepper = lambda ctl, S, facts: MarginV6(ctl, S, facts, sit, flags=flags)  # noqa: E731
    t0 = time.time()
    try:
        r = rollout("G1", dt=dt, T=P["horizon_s"], push=row["push"], t_push=P["t_push_s"], cond=sit, stepper=stepper)
        ev = [(e.get("ev"), e.get("t")) for e in (r.get("events") or []) if e.get("ev") in ("trigger", "touchdown")][:8]
        return dict(id=row["id"], kind=row.get("kind"), ok=bool(r["ok"]), reason=r["reason"], n_steps=r.get("n_steps"), events=ev, wall=round(time.time() - t0, 1))
    except Exception as exc:
        return dict(id=row["id"], kind=row.get("kind"), ok=False, reason=f"ERROR {type(exc).__name__}: {exc}", wall=round(time.time() - t0, 1))


def rows_of(split):
    if split == "ladder":
        from ufall.control import rows
        return rows()
    if split == "sealed":
        # the evaluator's sealed holdout: rows only (the seed file is never read here); every run is an access,
        # logged in the registry by the caller — reserved for nominated candidates and their baseline
        from evaluator import EVAL
        return json.loads((EVAL / "holdout_rows.json").read_text())
    from wbc.bench_g1 import sample
    rows = sample(split)
    if os.environ.get("ONLY_KIND"):
        rows = [r for r in rows if r.get("kind") == os.environ["ONLY_KIND"]]
    return rows


def run(flags, split, dt=1e-3, procs=8):
    from multiprocessing import Pool
    d = OUT / (flags.replace(",", "+") + (f"_{os.environ['ONLY_KIND']}" if os.environ.get("ONLY_KIND") else ""))
    d.mkdir(parents=True, exist_ok=True)
    rows = rows_of(split)
    t0 = time.time()
    with Pool(procs) as pool:
        res = pool.map(_cell, [(r, dt, flags) for r in rows], chunksize=1)
    n_ok = sum(r["ok"] for r in res)
    rec = dict(flags=flags, split=split, dt=dt, n=len(res), ok=n_ok, wall_min=round((time.time() - t0) / 60, 1), rows=res)
    (d / f"{split}_{dt:g}.json").write_text(json.dumps(rec, indent=1))
    print(f"EVAL {flags} {split} {dt:g}: {n_ok}/{len(res)} in {rec['wall_min']} min", flush=True)
    return rec


def compare(flags, split, dt=1e-3):
    a = json.loads((OUT / flags.replace(",", "+") / f"{split}_{dt:g}.json").read_text())
    b = json.loads((OUT / "v51" / f"{split}_{dt:g}.json").read_text())
    A = {r["id"]: r for r in a["rows"]}; B = {r["id"]: r for r in b["rows"]}
    gained = [i for i in A if A[i]["ok"] and not B[i]["ok"]]
    lost = [i for i in A if not A[i]["ok"] and B[i]["ok"]]
    print(f"{flags} vs v5.1 on {split}: {a['ok']}/{a['n']} vs {b['ok']}/{b['n']} | gained {gained} | lost {lost}")
    return gained, lost


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "compare":
        compare(a[1], a[2], float(a[3]) if len(a) > 3 else 1e-3)
    else:
        run(a[0], a[1], float(a[2]) if len(a) > 2 else 1e-3, int(a[3]) if len(a) > 3 else 8)
