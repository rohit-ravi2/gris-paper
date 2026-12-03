"""G1 push benchmark (gb1): one form factor, seeded, with a dev split and a held-out split.

Rows are sampled (numpy default_rng) from:
  situation  flat (weight 0.3) | friction μ ∈ [0.15, 0.6] | slope ∈ [2, 10]° | payload ∈ [1, 4] kg at an offset
             within ±0.15 m | narrow strip ∈ [0.06, 0.16] m | stair ∈ [0.03, 0.08] m | sensing delay ∈ [0.02, 0.08] s
             (weights 0.3, then 0.7 split evenly over the six non-flat kinds)
  push       force ∈ [30, 200] N, duration ∈ [0.08, 0.20] s, horizontal direction uniform on the circle
Splits: dev = 60 rows from seed 1 (used while building), held = 150 rows from seed 2 (scored per frozen version
only, recorded by code hash; never used to choose a change). Pass rule, horizon (2.5 s), push time (0.5 s) and
harness are the balance-law PREREG ones (wbc.grid). Both timesteps (1 ms, 0.5 ms); a row passes only if both pass.

Slope direction note: the balance-law plant tilts gravity about the y axis (`slope_deg`), so slope rows vary in
magnitude only; the push direction supplies the relative angle.

Usage: WBC_STEPPER=u6 python -m wbc.bench_g1 [dev|held|list] [dt ...]
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

SPLITS = {"dev": (1, 60), "held": (2, 150)}
KINDS = ["flat", "friction", "slope", "payload", "narrow_x", "stair_h", "delay_s"]
WEIGHTS = [0.3] + [0.7 / 6] * 6


def sample(split):
    seed, n = SPLITS[split]
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        kind = KINDS[rng.choice(len(KINDS), p=WEIGHTS)]
        ang = rng.uniform(0, 2 * np.pi)
        push = [round(float(rng.uniform(30, 200)), 1), round(float(rng.uniform(0.08, 0.20)), 3),
                [round(float(np.cos(ang)), 4), round(float(np.sin(ang)), 4), 0.0]]
        row = dict(id=f"{split[0].upper()}{i:03d}", robot="G1", push=push, kind=kind)
        if kind == "friction":
            row["friction"] = round(float(rng.uniform(0.15, 0.6)), 3)
        elif kind == "slope":
            row["slope_deg"] = round(float(rng.uniform(2, 10)), 2)
        elif kind == "payload":
            row["payload"] = [round(float(rng.uniform(1, 4)), 2),
                              [round(float(rng.uniform(-0.15, 0.15)), 3), round(float(rng.uniform(-0.15, 0.15)), 3),
                               round(float(rng.uniform(0.0, 0.15)), 3)]]
        elif kind == "narrow_x":
            row["narrow_x"] = round(float(rng.uniform(0.06, 0.16)), 3)
        elif kind == "stair_h":
            row["stair_h"] = round(float(rng.uniform(0.03, 0.08)), 3)
        elif kind == "delay_s":
            row["delay_s"] = round(float(rng.uniform(0.02, 0.08)), 3)
        rows.append(row)
    return rows


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if split == "list":
        for s in SPLITS:
            rs = sample(s)
            from collections import Counter
            print(s, len(rs), Counter(r["kind"] for r in rs))
        return
    dts = [float(x) for x in sys.argv[2:]] or [1e-3, 5e-4]
    import wbc.grid as Gm
    H = Gm.wbc_hash()
    out = RESULTS / "unified" / "gb1" / (H[:12] + "_" + Gm.STEPPER + ("_syn" if os.environ.get("WBC_SYN") == "1" else "")) / split
    out.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    for row in sample(split):
        for dt in dts:
            p = out / f"{row['id']}_{dt:g}.json"
            if p.exists():
                continue
            rec = Gm.run_cell(row, dt, P)
            rec.update(id=row["id"], kind=row["kind"], row=row, dt_req=dt)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            os.replace(tmp, p)
            print("CELL", row["id"], row["kind"], dt, rec["ok"], rec["reason"], flush=True)
    summarize(out)


def summarize(out):
    recs = {}
    for p in out.glob("*.json"):
        if p.name == "summary.json":
            continue
        r = json.loads(p.read_text())
        recs.setdefault(r["id"], {})[r["dt_req"]] = r
    by_kind = {}
    n_both = 0
    for rid, d in recs.items():
        ok = all(x["ok"] for x in d.values()) and len(d) == 2
        k = next(iter(d.values()))["kind"]
        t = by_kind.setdefault(k, [0, 0])
        t[0] += ok
        t[1] += 1
        n_both += ok
    doc = dict(version=out.parent.name, split=out.name, both_dt=f"{n_both}/{len(recs)}",
               by_kind={k: f"{v[0]}/{v[1]}" for k, v in sorted(by_kind.items())})
    (out / "summary.json").write_text(json.dumps(doc, indent=1))
    print("SUMMARY", json.dumps(doc), flush=True)


if __name__ == "__main__":
    main()
