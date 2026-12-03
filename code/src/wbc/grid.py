"""J2 scoreboard: the balance push grid on the WBC with the law-v1 selector and the step executor.

Rows: balance-law PREREG `held` (H01–H17 × G1, H1, T1 = 51) and `dev` (D1–D7, G1). Situation, push, horizon
(2.5 s), push time (0.5 s) and the pass rule are the balance-law ones, unchanged. This is a scoreboard: versioned
by the WBC source hash, re-runnable, every failure kept. Comparators: the stored balance-law held-out rows
(native dt): capture-point 20/51, law 15/51, PD 12/51.

Usage: python -m wbc.grid [held|dev|all] [dt ...]   (default all, 1e-3 5e-4). Resumable per cell.
"""
import hashlib
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from movement_law.paths import RESULTS, SRC  # noqa: E402
from wbc.run import rollout  # noqa: E402
from wbc.step import LawStepper  # noqa: E402

PREREG = RESULTS / "balance" / "PREREG.json"
STEPPER = os.environ.get("WBC_STEPPER", "law")  # law (J2 LawStepper) | u6 (ubal.stepper.UStepper)
# One form factor for benchmarks (Rohit, 2026-11-02): G1 only. Other bodies only by explicit opt-in.
BODIES = os.environ.get("WBC_BODIES", "G1").split(",")
STORED = RESULTS / "balance" / "heldout.json"


def wbc_hash():
    h = hashlib.sha256()
    for f in sorted((SRC / "wbc").glob("*.py")) + sorted((SRC / "balance_law").glob("*.py")) + sorted((SRC / "ubal").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _situation(cond):
    sit = {k: cond[k] for k in ("friction", "slope_deg", "payload", "narrow_x", "stair_h", "rail", "delay_s") if k in cond}
    if "payload" in sit:
        sit["payload"] = (sit["payload"][0], tuple(sit["payload"][1]))
    return sit


def rows(which):
    p = json.loads(PREREG.read_text())
    out = []
    if which in ("dev", "all"):
        out += [dict(r, set="dev") for r in p["dev"] if r["robot"] in BODIES]
    if which in ("held", "all"):
        for robot in [b for b in p["bodies"] if b in BODIES]:
            out += [dict(r, robot=robot, set="held") for r in p["held"]]
    return out, p


def run_cell(row, dt, P):
    sit = _situation(row)
    wkw = {}
    if os.environ.get("WBC_SYN") == "1":
        import numpy as _np
        z = _np.load(RESULTS / "unified" / "synergy" / "basis.npz")
        wkw = dict(syn_V=z["V"], w_par=float(os.environ.get("WBC_WPAR", "0.1")),
                   w_perp=float(os.environ.get("WBC_WPERP", "3.0")))
    if STEPPER == "margin":
        from ubal.margin_policy import MarginPolicy
        stepper = lambda ctl, S, facts: MarginPolicy(ctl, S, facts, sit)  # noqa: E731
    elif STEPPER == "u6":
        from ubal.stepper import UStepper
        stepper = lambda ctl, S, facts: UStepper(ctl, S, facts, sit)  # noqa: E731
    else:
        stepper = lambda ctl, S, facts: LawStepper(ctl, S, facts, sit)  # noqa: E731
    t0 = time.time()
    try:
        r = rollout(row["robot"], dt=dt, T=P["horizon_s"], push=row["push"], t_push=P["t_push_s"], cond=sit,
                    stepper=stepper, **wkw)
    except Exception as exc:  # a crash is a kept failure, not a skipped cell
        return dict(ok=False, reason=f"ERROR {type(exc).__name__}: {exc}", wall_s=round(time.time() - t0, 1))
    r.pop("q", None)
    r["trace"] = r["trace"][::4]
    return r


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    dts = [float(x) for x in sys.argv[2:]] or [1e-3, 5e-4]
    H = wbc_hash()
    out_dir = RESULTS / "unified" / "j2" / (H[:12] + ("" if STEPPER == "law" else f"_{STEPPER}") + ("_syn" if os.environ.get("WBC_SYN") == "1" else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wbc_hash.txt").write_text(H + "\n")
    todo, P = rows(which)
    for dt in dts:
        for row in todo:
            key = f"{row['set']}_{row['id']}_{row['robot']}_{dt:g}"
            path = out_dir / f"{key}.json"
            if path.exists():
                continue
            rec = run_cell(row, dt, P)
            rec.update(key=key, id=row["id"], robot=row["robot"], set=row["set"], dt_req=dt, push=row["push"])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            os.replace(tmp, path)
            print("CELL", key, rec["ok"], rec["reason"], "steps", rec.get("n_steps"), "dec", rec.get("decision"),
                  "qp_fail", rec.get("qp_fail"), "wall", rec.get("wall_s"), flush=True)
    summarize(out_dir, P)


def summarize(out_dir, P):
    recs = [json.loads(p.read_text()) for p in sorted(out_dir.glob("*.json")) if p.name != "summary.json"]
    stored = json.loads(STORED.read_text())["rows"]
    base = {}
    for r in stored:
        base.setdefault(r["method"], {}).setdefault(r["robot"], 0)
        base[r["method"]][r["robot"]] += bool(r["ok"])
    table = {}
    for dt in sorted({r["dt_req"] for r in recs}, reverse=True):
        for s in ("held", "dev"):
            sub = [r for r in recs if r["dt_req"] == dt and r["set"] == s]
            if not sub:
                continue
            per = {}
            for r in sub:
                per.setdefault(r["robot"], [0, 0])
                per[r["robot"]][0] += bool(r["ok"])
                per[r["robot"]][1] += 1
            steps = sum(1 for r in sub if (r.get("n_steps") or 0) > 0)
            table[f"{s}@{dt:g}"] = dict(total=f"{sum(v[0] for v in per.values())}/{sum(v[1] for v in per.values())}",
                                        per_body={k: f"{v[0]}/{v[1]}" for k, v in sorted(per.items())},
                                        trials_with_steps=steps,
                                        qp_fail=sum(r.get("qp_fail") or 0 for r in sub))
    comparators = {m: dict(total=f"{sum(v.get(b, 0) for b in BODIES)}/{17 * len(BODIES)}",
                           per_body={b: v.get(b, 0) for b in BODIES}) for m, v in base.items()}
    doc = dict(wbc_hash=out_dir.name, table=table, comparators_stored_native_dt=comparators)
    (out_dir / "summary.json").write_text(json.dumps(doc, indent=1))
    print("SUMMARY", json.dumps(doc), flush=True)
    return doc


if __name__ == "__main__":
    main()
