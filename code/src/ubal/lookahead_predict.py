"""Action-conditioned recoverability predictor on the lookahead branches, grouped by prefix state.

Features at the decision (the same for every branch of a state): capture point relative to the stance centre
in the pelvis yaw frame, COM velocity, |L| and its sagittal/lateral components, torso up, pelvis height, hold
margin, both feet's step margins, the feet offset; plus the action: hold / foot (near vs far from the capture
point) / swing time. Label: eventual frozen-rule verdict. Split: GroupKFold by state. Compared with the margin
ranking (pick the foot with the larger margin, T 0.25, or hold) on the same held-out states, and with "best
branch exists" as the ceiling.

Usage: PYTHONPATH=src python -m ubal.lookahead_predict
"""
import json
from collections import defaultdict

import numpy as np

from movement_law.paths import RESULTS

OUT = RESULTS / "unified" / "fall" / "lookahead"


import os
TAG = os.environ.get("LA_TAG", "")      # e.g. "fast+anchor": use only the branches generated under that continuation


_K = {}


def _kind(cid):
    if not _K:
        from wbc.bench_g1 import sample
        for sp in ("dev", "held"):
            for r in sample(sp): _K[r["id"]] = r["kind"]
    return _K.get(cid, "flat")


def rows():
    X, y, g, meta = [], [], [], []
    for p in sorted(OUT.glob(f"*{TAG}.json" if TAG else "*.json")):
        if not TAG and ("fast+anchor" in p.stem or "fixed" in p.stem):
            continue
        c = json.loads(p.read_text())
        br = c["branches"]
        v = next((b["view"] for b in br if b["view"]), None)
        if v is None:
            continue
        s0 = next((b["state0"] for b in br if b.get("state0")), None)
        d0 = br[0]["at_decision"]
        ml, mr = (v["per_foot"]["left"]["m"] or -1.0), (v["per_foot"]["right"]["m"] or -1.0)
        for b in br:
            o = b["override"]
            a_hold = 1.0 if o["action"] == "hold" else 0.0
            a_left = 1.0 if o.get("swing") == "left" else 0.0
            T = o.get("T", 0.0) if o["action"] == "step" else 0.0
            X.append([v["m_hold"], ml, mr, d0["v"], d0["L"], d0["up"], d0["pz"], a_hold, a_left, T, a_left * ml + (1 - a_left) * mr * (1 - a_hold)])
            # group by CASE (Pback120, D031, ...): sampled times of one case are near-duplicate states and must not
            # straddle the split
            cid = p.stem.split("_")[0]
            gid = cid if os.environ.get("LA_GROUP", "case") == "case" else (cid[1:5].rstrip("0123456789") if cid.startswith("P") else _kind(cid))
            y.append(int(b["ok"])); g.append(gid); meta.append(dict(state=p.stem, action=o, ok=b["ok"], m_hold=v["m_hold"], ml=ml, mr=mr))
    return np.array(X, float), np.array(y), np.array(g), meta


def main():
    from sklearn.model_selection import GroupKFold
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    X, y, g, meta = rows()
    print(f"{len(y)} branches, {len(set(g))} states, ok {y.sum()}")
    states = sorted(set(g))
    k = min(5, len(states))
    print("groups (cases):", states)
    pred = {"logistic": np.zeros(len(y)), "gbt": np.zeros(len(y))}
    for tr, te in GroupKFold(n_splits=k).split(X, y, g):
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)).fit(X[tr], y[tr]); pred["logistic"][te] = lr.predict_proba(X[te])[:, 1]
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=5).fit(X[tr], y[tr]); pred["gbt"][te] = gb.predict_proba(X[te])[:, 1]
    for name, p in pred.items():
        print(f"  {name:9s} branch-level held-out AUC {roc_auc_score(y, p):.3f}")
    # decision-level: per held-out state, does the argmax branch recover? vs the margin pick vs ceiling
    by = defaultdict(list)
    for i, m in enumerate(meta):
        by[m["state"]].append(i)
    res = {"ceiling": 0, "margin": 0, "logistic": 0, "gbt": 0, "hold_always": 0, "n": 0}
    for st, idx in by.items():
        res["n"] += 1
        res["ceiling"] += int(any(y[i] for i in idx))
        m0 = meta[idx[0]]
        best_side = "left" if m0["ml"] >= m0["mr"] else "right"; best_m = max(m0["ml"], m0["mr"])
        pick = "hold" if best_m <= m0["m_hold"] + 0.03 else best_side
        def ok_of(sel):
            return int(any(y[i] for i in idx if sel(meta[i]["action"])))
        res["margin"] += ok_of(lambda a: (a["action"] == "hold" and pick == "hold") or (a["action"] == "step" and a.get("swing") == pick and abs(a.get("T", 0) - 0.25) < 1e-6))
        res["hold_always"] += ok_of(lambda a: a["action"] == "hold")
        for name, p in pred.items():
            j = max(idx, key=lambda i: p[i]); res[name] += int(y[j])
    print("  decision-level (held-out states): recovered when following each rule:", {k: (v if k == "n" else f"{v}/{res['n']}") for k, v in res.items()})


if __name__ == "__main__":
    main()
