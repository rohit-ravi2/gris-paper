"""What decides recovery? Dimensionless physical groups per gb1 trial, then separation (AUC), a logistic model
(fit on dev, evaluated on held-out) and PCA of the group space. G1 only. Diagnostic, not a controller.

Groups (u = unit push direction, v0 = F·dur/m, ω = sqrt(g_z/h), d_edge = distance from the COM to the edge of the
settled support polygon along u):
  pi_dcm    = (v0/ω) / d_edge             DCM excursion over the room the feet give
  pi_fric   = v0 ω / (μ g_z)              braking demand over friction
  pi_delay  = ω · delay                   sensing delay in fall time-constants
  pi_slope  = (g_xy·u / ω²) / d_edge      gravity-tilt shift along the push over the room (signed)
  pi_reach  = reach_u / (v0/ω)            leg reach along u (kinematic reach set) over the DCM excursion
  pi_mass   = payload / m,  pi_stair = stair_h / leg length,  pi_lat = |u_y| (sideways share)
Usage: PYTHONPATH=src python -m ubal.factors <gb1 version dir name>
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402
from balance_law.body import prepare  # noqa: E402
from wbc.grid import _situation  # noqa: E402
from ubal.capture import _foot_polys, _poly  # noqa: E402
from ubal.plan import ray_exit  # noqa: E402
from ubal.reach import reach_set  # noqa: E402

FEATS = ["pi_dcm", "pi_fric", "pi_delay", "pi_slope", "pi_reach", "pi_mass", "pi_stair", "pi_lat"]


def load(version):
    out = []
    for split in ("dev", "held"):
        D = RESULTS / "unified" / "gb1" / version / split
        if not D.exists():
            continue
        recs = {}
        for p in D.glob("*.json"):
            if p.name == "summary.json":
                continue
            r = json.loads(p.read_text())
            recs.setdefault(r["id"], {})[r["dt_req"]] = r
        for rid, d in recs.items():
            if len(d) != 2:
                continue
            r = d[0.001]
            out.append(dict(split=split, id=rid, row=r["row"], kind=r["kind"], ok=all(x["ok"] for x in d.values()),
                            reason=r["reason"], reason05=d[0.0005]["reason"], n_steps=r.get("n_steps")))
    return out


_CACHE = {}


def groups(row):
    sit = _situation(row)
    key = json.dumps(sit, sort_keys=True)
    if key not in _CACHE:
        S, f = prepare("G1", sit)
        q = S["q_settled"]
        feet = _foot_polys(f, S, q)
        sup = _poly(np.vstack(list(feet.values())))
        g = np.asarray(S["m"].opt.gravity, float)
        if "flat_reach" not in _CACHE:
            _CACHE["flat_reach"] = np.vstack([reach_set(S, b, q) for b in feet])
        _CACHE[key] = dict(sup=sup, com=np.asarray(f["com"], float), m=float(f["mass"]), g=g,
                           leg=float(f["feet"][0]["leg_len"]))
    c = _CACHE[key]
    F, dur, dvec = row["push"]
    u = np.asarray(dvec[:2], float)
    u = u / max(np.linalg.norm(u), 1e-9)
    gz = abs(c["g"][2])
    h = c["com"][2]
    w = np.sqrt(gz / h)
    v0 = F * dur / c["m"]
    xi0 = v0 / w
    d_edge = max(ray_exit(c["sup"], c["com"][:2], u), 1e-3)
    mu = float(sit.get("friction") or 1.0)
    reach_u = float(np.max(_CACHE["flat_reach"] @ u))
    pay = sit.get("payload")
    return dict(pi_dcm=xi0 / d_edge, pi_fric=v0 * w / (mu * gz), pi_delay=w * float(sit.get("delay_s") or 0.0),
                pi_slope=float(c["g"][:2] @ u) / w**2 / d_edge, pi_reach=reach_u / max(xi0, 1e-6),
                pi_mass=(pay[0] if pay else 0.0) / c["m"], pi_stair=float(sit.get("stair_h") or 0.0) / c["leg"],
                pi_lat=abs(u[1]), d_edge=d_edge, xi0=xi0)


def auc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def logistic(X, y, lam=1e-2, iters=50):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        W = p * (1 - p)
        H = Xb.T @ (Xb * W[:, None]) + lam * np.eye(len(w))
        w -= np.linalg.solve(H, Xb.T @ (p - y) + lam * w)
    return w


def transform(G):
    # log for positive ratio groups (heavy-tailed), raw for signed/bounded ones
    X = []
    for gr in G:
        X.append([np.log(gr["pi_dcm"]), np.log(gr["pi_fric"]), gr["pi_delay"], gr["pi_slope"],
                  np.log(gr["pi_reach"]), gr["pi_mass"], gr["pi_stair"], gr["pi_lat"]])
    return np.array(X)


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else "a7e741ff708f_u6"
    data = load(version)
    if version != "43cc31f98445_u6":
        data += [x for x in load("43cc31f98445_u6") if x["split"] == "dev"]
    seen, rows = set(), []
    for x in data:
        k = (x["split"], x["id"])
        if k not in seen:
            seen.add(k)
            rows.append(x)
    for x in rows:
        x["g"] = groups(x["row"])
        print("ROW", x["split"], x["id"], x["kind"], x["ok"], {k: round(v, 3) for k, v in x["g"].items()}, flush=True)
    X = transform([x["g"] for x in rows])
    y = np.array([1.0 if x["ok"] else 0.0 for x in rows])
    dev = np.array([x["split"] == "dev" for x in rows])
    mu_, sd = X[dev].mean(0), X[dev].std(0) + 1e-9
    Z = (X - mu_) / sd
    uni = {f: round(max(auc(Z[:, i], y), 1 - auc(Z[:, i], y)), 3) for i, f in enumerate(FEATS)}
    w = logistic(Z[dev], y[dev])
    sc = np.hstack([Z, np.ones((len(Z), 1))]) @ w
    pred = sc > 0
    held = ~dev
    res = dict(n_dev=int(dev.sum()), n_held=int(held.sum()), pass_rate_held=float(y[held].mean()),
               univariate_auc=uni, logistic_weights={f: round(float(w[i]), 3) for i, f in enumerate(FEATS)},
               logistic_held_auc=round(auc(sc[held], y[held]), 3),
               logistic_held_acc=round(float((pred[held] == (y[held] == 1)).mean()), 3))
    # PCA of the group space (all rows)
    Zc = Z - Z.mean(0)
    U, Sv, Vt = np.linalg.svd(Zc, full_matrices=False)
    var = Sv**2 / np.sum(Sv**2)
    pcs = Zc @ Vt.T
    res["pca_var"] = [round(float(v), 3) for v in var]
    res["pca_loadings"] = [{f: round(float(Vt[k, i]), 2) for i, f in enumerate(FEATS)} for k in range(3)]
    res["pca_auc"] = [round(max(auc(pcs[:, k], y), 1 - auc(pcs[:, k], y)), 3) for k in range(len(var))]
    # one-group law: success iff pi_dcm below a threshold (fit on dev), how far does it go?
    i = FEATS.index("pi_dcm")
    best = max(((np.mean((Z[dev, i] <= t) == (y[dev] == 1)), t) for t in np.unique(Z[dev, i])))
    res["pi_dcm_threshold_dev_acc"] = round(best[0], 3)
    res["pi_dcm_threshold_held_acc"] = round(float(np.mean((Z[held, i] <= best[1]) == (y[held] == 1))), 3)
    res["pi_dcm_threshold_value"] = round(float(np.exp(best[1] * sd[i] + mu_[i])), 3)
    out = RESULTS / "unified" / "ubal" / f"factors_{version}.json"
    out.write_text(json.dumps(dict(result=res, rows=[{k: v for k, v in x.items() if k != "row"} | {"row": x["row"]}
                                                      for x in rows]), indent=1, default=float))
    print("RESULT", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
