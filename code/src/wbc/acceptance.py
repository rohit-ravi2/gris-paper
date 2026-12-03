"""J1 acceptance: quiet stand 30 s and the battery-v1 pushes on the WBC, G1/H1/T1 at 1 ms and 0.5 ms.

Usage: python -m wbc.acceptance [stand|push|all] [robots...]. One record per cell in results/unified/j1/,
written as each cell finishes (resumable: an existing record is not rerun). Summary: results/unified/j1/summary.json.
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from movement_law.paths import RESULTS  # noqa: E402
from wbc.run import rollout, make  # noqa: E402

OUT = RESULTS / "unified" / "j1"
DTS = (1e-3, 5e-4)
PUSHES = {"B1": [45, 0.11, [1, 0, 0]], "B2": [45, 0.11, [-1, 0, 0]], "B3": [45, 0.11, [0, 1, 0]], "B4": [45, 0.11, [0, -1, 0]]}
V1_PUSH = {"G1": 4, "H1": 3, "T1": 4}  # battery v1 (balance law, native dt), reproduced bit-exact in J0


def _save(name, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{name}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    os.replace(tmp, OUT / f"{name}.json")


def cell(name, fn):
    p = OUT / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text())
    rec = fn()
    _save(name, rec)
    print("CELL", name, rec["ok"], rec["reason"], "qp_fail", rec["qp_fail"], "ticks", rec["ticks"],
          "wall", rec["wall_s"], flush=True)
    return rec


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    robots = sys.argv[2:] or ["G1"]   # one form factor (G1); others by explicit argument
    for robot in robots:
        for dt in DTS:
            tag = f"{robot}_{dt:g}"
            if what in ("stand", "all"):
                cell(f"stand30_{tag}", lambda: rollout(robot, dt=dt, T=30.0))
            if what in ("push", "all"):
                plant = None
                for pid, push in PUSHES.items():
                    if (OUT / f"push_{tag}_{pid}.json").exists():
                        continue
                    plant = plant or make(robot, dt)
                    plant[3].stats.update(ticks=0, fail=0, solve_s=0.0, max_solve_s=0.0)
                    plant[3]._prob = None
                    cell(f"push_{tag}_{pid}", lambda: rollout(robot, dt=dt, T=2.5, push=push, t_push=0.5, plant=plant))
    rows = {}
    for p in sorted(OUT.glob("*.json")):
        if p.name == "summary.json":
            continue
        r = json.loads(p.read_text())
        rows[p.stem] = dict(ok=r["ok"], reason=r["reason"], qp_fail=r["qp_fail"], ticks=r["ticks"],
                            min_fz=r["worst"]["min_fz"], cone_res=r["worst"]["cone_res"], tau_util=r["worst"]["tau_util"])
    table = {}
    for robot in ("G1", "H1", "T1"):
        for dt in DTS:
            tag = f"{robot}_{dt:g}"
            st = rows.get(f"stand30_{tag}")
            ps = [rows.get(f"push_{tag}_{k}") for k in PUSHES]
            table[tag] = dict(stand30=None if st is None else st["ok"],
                              push=None if None in ps else f"{sum(p['ok'] for p in ps)}/4 (v1 {V1_PUSH[robot]}/4)")
    ticks = sum(r["ticks"] for r in rows.values())
    fails = sum(r["qp_fail"] for r in rows.values())
    _save("summary", dict(table=table, qp_ticks=ticks, qp_fail=fails, rows=rows))
    print("TABLE", json.dumps(table), "qp_ticks", ticks, "qp_fail", fails, flush=True)


if __name__ == "__main__":
    main()
