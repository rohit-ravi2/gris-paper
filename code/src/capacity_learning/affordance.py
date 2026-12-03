"""Affordance baselines (campaign Program C): predict the executor's outcome from the state.

Labels: "v5.1 recovered" / "v5.1 failed" on the push dataset (capacity_learning.experiments). They describe the
executor, not physical recoverability: a model trained here is a learned lower bound on V. Split by trial (all
instants of a trial on one side), stratified by kind. Features at each instant (push end … +0.5 s): COM height,
COM velocity and capture point in the pelvis yaw frame relative to the stance-foot centre, torso tilt (up vector z),
torso angular velocity, support-polygon signed distance of the capture point (via the policy's margin, recorded),
the number of steps taken, time since push end, and the push impulse (known to the executor only via its effect).

Comparators: (1) the policy's own best margin thresholded at 0 (the κ-type heuristic); (2) logistic regression;
(3) histogram gradient boosting; (4) an ensemble of 5 small MLPs (uncertainty = disagreement).
Metrics on held-out trials: accuracy, AUC, Brier, false-negative rate (recoverable predicted lost → needless fall) and
false-positive rate (lost predicted recoverable → late protective action), per instant.

Usage: PYTHONPATH=src python -m capacity_learning.affordance fit [min_trials]
"""
import json
import os
import sys

import numpy as np
import mujoco

from movement_law.paths import RESULTS

PUSH = RESULTS / "unified" / "learn" / "push"
OUT = RESULTS / "unified" / "learn" / "affordance"


def features(m, d, facts, margin, after, n_steps, imp):
    torso = facts["torso"]
    mujoco.mj_forward(m, d)
    com = d.subtree_com[0].copy()
    Jc = np.zeros((3, m.nv))
    mujoco.mj_jacSubtreeCom(m, d, Jc, 0)
    comv = Jc @ d.qvel
    R = d.xmat[1].reshape(3, 3)                 # pelvis
    yaw = np.arctan2(R[1, 0], R[0, 0])
    Ry = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    feet = [d.xpos[f["body"]][:2] for f in facts["feet"]]
    fc = np.mean(feet, axis=0)
    fz = [d.xpos[f["body"]][2] for f in facts["feet"]]
    h = max(com[2] - min(fz), 0.2)
    w = np.sqrt(9.81 / h)
    xi = com[:2] + comv[:2] / w
    up = float(d.xmat[torso].reshape(3, 3)[2, 2])
    wt = d.cvel[torso][:3]
    f = np.concatenate([
        [h, up], Ry @ (com[:2] - fc), Ry @ comv[:2], [comv[2]], Ry @ (xi - fc), Ry @ wt[:2], [wt[2]],
        Ry @ (feet[0] - feet[1]), [abs(fz[0] - fz[1])],
        [np.nan if margin is None else margin, after]])
    # not features: n_steps (the trial's final step count — known only at the end, a label leak) and the push impulse
    # (the robot's sensors do not measure the push; it is only observable through the state, which is already here)
    return f


def build(min_trials=200):
    import wbc.grid as Gm
    from wbc.run import make
    recs = []
    for p in sorted(PUSH.glob("*.json")):
        j = json.loads(p.read_text())
        if "ok" not in j:
            continue
        recs.append((p, j))
    if len(recs) < min_trials:
        print("only", len(recs), "trials"); return None
    # one nominal model for every trial: slope and friction do not change the robot's mass or geometry, and the
    # features are body-relative (COM, feet, torso), so the nominal model reads them correctly; a payload changes
    # the mass distribution slightly (≤ 6 kg at the torso) and is read with the nominal model too, stated here.
    # (The first version cached a full scene per unique situation — hundreds of models — and ran the machine out
    # of memory.)
    S, facts, R, _ = make("G1", 1e-3, {})
    m = S["m"]
    X, y, g, inst, kinds = [], [], [], [], []
    for p, j in recs:
        row = j["row"]
        d = mujoco.MjData(m)
        z = np.load(p.with_suffix(".npz"))
        imp = row["push"][0] * row["push"][1]
        for k, a in enumerate(z["times"]):
            d.qpos[:] = z["qpos"][k]; d.qvel[:] = z["qvel"][k]
            X.append(features(m, d, facts, j["margins"].get(str(float(a)), j["margins"].get(f"{a:g}")), float(a), j["n_steps"], imp))
            y.append(int(j["ok"])); g.append(p.stem); inst.append(float(a)); kinds.append(row["kind"])
    X = np.array(X, float); y = np.array(y); g = np.array(g); inst = np.array(inst); kinds = np.array(kinds)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "features.npz", X=X, y=y, g=g, inst=inst, kinds=kinds)
    print("built", X.shape, "trials", len(recs), "recovered", int(y[inst == 0].sum()), "of", int((inst == 0).sum()))
    return X, y, g, inst, kinds


def fit(min_trials=200, seed=0, cached=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score, brier_score_loss
    from sklearn.model_selection import GroupKFold
    if cached and (OUT / "features.npz").exists():
        z = np.load(OUT / "features.npz", allow_pickle=True)
        X = z["X"]
        if X.shape[1] == 19:          # first build carried n_steps and impulse: drop them, keep margin and time
            X = X[:, :-2]
        b = (X, z["y"], z["g"], z["inst"], z["kinds"])
    else:
        b = build(min_trials)
    if b is None:
        return
    X, y, g, inst, kinds = b
    margin = X[:, -2]
    res = {}
    gkf = GroupKFold(n_splits=5)
    models = {
        "logistic": lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
        "gbt": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=seed),
        "mlp_ens": None,
    }
    pred = {k: np.full(len(y), np.nan) for k in list(models) + ["margin"]}
    unc = np.full(len(y), np.nan)
    for tr, te in gkf.split(X, y, g):
        for name, mk in models.items():
            if name == "mlp_ens":
                ps = []
                for s in range(5):
                    mdl = make_pipeline(SimpleImputer(), StandardScaler(),
                                        MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=600, random_state=seed * 10 + s, alpha=1e-3))
                    mdl.fit(X[tr], y[tr]); ps.append(mdl.predict_proba(X[te])[:, 1])
                ps = np.array(ps); pred[name][te] = ps.mean(0); unc[te] = ps.std(0)
            else:
                mdl = mk(); mdl.fit(X[tr], y[tr]); pred[name][te] = mdl.predict_proba(X[te])[:, 1]
        # the heuristic: best margin ≥ 0 → recoverable (no fitting; missing margin → treat as lost)
        mm = margin[te]
        pred["margin"][te] = np.where(np.isnan(mm), 0.0, 1 / (1 + np.exp(-20 * mm)))
    def metrics(p, mask):
        yy, pp = y[mask], p[mask]
        if len(np.unique(yy)) < 2 or np.isnan(pp).any():
            return None
        hard = pp >= 0.5
        return dict(n=int(mask.sum()), acc=round(float((hard == yy).mean()), 3), auc=round(float(roc_auc_score(yy, pp)), 3),
                    brier=round(float(brier_score_loss(yy, pp)), 3),
                    fnr=round(float(((~hard) & (yy == 1)).sum() / max(1, (yy == 1).sum())), 3),
                    fpr=round(float((hard & (yy == 0)).sum() / max(1, (yy == 0).sum())), 3))
    for name, p in pred.items():
        res[name] = {"all": metrics(p, np.ones(len(y), bool))}
        for a in sorted(set(inst)):
            res[name][f"t+{a:g}"] = metrics(p, inst == a)
        for k in sorted(set(kinds)):
            res[name][k] = metrics(p, kinds == k)
    res["mlp_ens_uncertainty"] = dict(mean_std=round(float(np.nanmean(unc)), 3),
                                      std_when_wrong=round(float(np.nanmean(unc[(pred["mlp_ens"] >= 0.5) != (y == 1)])), 3),
                                      std_when_right=round(float(np.nanmean(unc[(pred["mlp_ens"] >= 0.5) == (y == 1)])), 3))
    res["label_provenance"] = "v5.1 outcome on random pushes (learn/push); a lower bound on V, not physical recoverability"
    np.savez_compressed(OUT / "preds.npz", y=y, g=g, inst=inst, kinds=kinds, unc=unc, **{f"p_{k}": v for k, v in pred.items()})
    res["n_trials"] = int(len(set(g)))
    (OUT / "baselines.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v.get("all") if isinstance(v, dict) else v for k, v in res.items()}, indent=1))
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "fit":
        fit(int(a[1]) if len(a) > 1 else 200)
    elif a[0] == "refit":
        fit(cached=True)
    elif a[0] == "build":
        build(int(a[1]) if len(a) > 1 else 200)
