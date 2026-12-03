"""Is model error the bottleneck? Log the margin model's one-step (20 ms) DCM prediction along gb1 dev rollouts
(v5.1 margin policy, 1 ms) and compare failures with recoveries. Prediction: ξ(t+Δ) = p + (ξ − p) e^{ωΔ}, p the
CoP point the model assumes. Also fits, per trial, the one-parameter correction an online adapter would learn
(effective ω scale s: ξ(t+Δ) − p = (ξ − p) e^{sωΔ}) and a constant CoP offset b (ξ(t+Δ) = p+b + (ξ−p−b) e^{ωΔ}).
Usage: PYTHONPATH=src WBC_STEPPER=margin python -m ubal.pred_error [sim|analyze]
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

OUT = RESULTS / "unified" / "adapt" / "pred_error"


def sim():
    import wbc.grid as Gm
    from wbc.bench_g1 import sample
    from wbc.run import rollout, make
    from ubal.margin_policy import MarginPolicy
    OUT.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    for row in sample("dev"):
        path = OUT / f"{row['id']}.json"
        if path.exists():
            continue
        sit = Gm._situation(row)
        box = {}

        def mk(c, S, f):
            box["p"] = MarginPolicy(c, S, f, sit)
            return box["p"]
        try:
            plant = make("G1", 1e-3, sit)
            r = rollout("G1", dt=1e-3, T=P["horizon_s"], push=row["push"], t_push=P["t_push_s"], cond=sit,
                        stepper=mk, plant=plant)
            rec = dict(id=row["id"], kind=row["kind"], row=row, ok=bool(r["ok"]), reason=str(r["reason"]),
                       log=box["p"].predlog if "p" in box else [])
        except Exception as exc:
            rec = dict(id=row["id"], kind=row["kind"], row=row, ok=False, reason=f"ERROR {exc}", log=[])
        path.write_text(json.dumps(rec))
        print("SIM", row["id"], row["kind"], rec["ok"], rec["reason"], len(rec["log"]), flush=True)


def errors(log, t0=0.5, t1=1.5):
    """One-step errors over consecutive logged decisions with an unchanged stance count, t in [t0, t1)."""
    E = []
    for a, b in zip(log, log[1:]):
        t, xi, w, p, ns = a
        if not (t0 <= t < t1) or b[4] != ns:
            continue
        dt = b[0] - t
        xi, p, xn = np.array(xi), np.array(p), np.array(b[1])
        pred = p + (xi - p) * np.exp(w * dt)
        E.append(dict(err=xn - pred, dev=xi - p, obs=xn - p, w=w, dt=dt, ns=ns))
    return E


def analyze():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("D*.json"))]
    res = dict(trials=[])
    agg = {True: [], False: []}
    for r in rows:
        E = errors(r["log"])
        if len(E) < 3:
            continue
        err = np.array([np.linalg.norm(e["err"]) for e in E])
        # signed error along the outward deviation direction (positive = DCM ran further out than predicted)
        out = np.array([np.dot(e["err"], e["dev"]) / max(np.linalg.norm(e["dev"]), 1e-6) for e in E])
        # per-trial ω scale s (least squares on log-growth where the deviation is meaningful)
        ratios = [np.log(max(np.dot(e["obs"], e["dev"]) / max(np.dot(e["dev"], e["dev"]), 1e-12), 1e-6)) / (e["w"] * e["dt"])
                  for e in E if np.linalg.norm(e["dev"]) > 0.005 and np.dot(e["obs"], e["dev"]) > 0]
        s = float(np.median(ratios)) if ratios else float("nan")
        tr = dict(id=r["id"], kind=r["kind"], ok=r["ok"], n=len(E), rms_mm=round(1e3 * float(np.sqrt(np.mean(err**2))), 2),
                  outward_mean_mm=round(1e3 * float(out.mean()), 2), omega_scale=round(s, 3) if np.isfinite(s) else None)
        res["trials"].append(tr)
        agg[r["ok"]].append(tr)
    for k, v in agg.items():
        if v:
            res["ok" if k else "fail"] = dict(n=len(v), rms_mm=round(float(np.median([x["rms_mm"] for x in v])), 2),
                                              outward_mm=round(float(np.median([x["outward_mean_mm"] for x in v])), 2),
                                              omega_scale=round(float(np.nanmedian([x["omega_scale"] if x["omega_scale"] is not None else np.nan for x in v])), 3))
    (OUT.parent / "pred_error_analysis.json").write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "trials"}), flush=True)


if __name__ == "__main__":
    (analyze if len(sys.argv) > 1 and sys.argv[1] == "analyze" else sim)()
