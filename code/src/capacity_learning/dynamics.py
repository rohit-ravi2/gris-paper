"""Program A pilot: can a learned residual over the nominal model predict hidden-parameter bodies better than the
nominal model alone, and can the probes identify the hidden parameters?

Models (all predict the residual of the nominal one-step prediction, in tangent space: dq (nv) via
mj_differentiatePos and dv (nv)):
  nominal   — the stock model integrated with the same servo (analytical only; residual predicted as 0)
  ridge     — linear in (x_t, u_t)
  mlp       — small MLP (128,128) in (x_t, u_t)
  ridge_h5 / mlp_h5 — the same on a history of the last 5 control steps of (x, u)
Split by body: train 0–11, validation 12–14 (alpha / early stopping), held-out test 15–19 (never seen).
Metrics: one-step RMSE (joint positions rad, joint velocities rad/s, base dq), 10-step open-loop rollout RMSE of
joint positions at step 10 (history variants use the true history: a simplification, stated), and hidden-parameter
identification: ridge from per-probe residual statistics to the 8 draws, leave-one-body-out R² per parameter.
Usage: PYTHONPATH=src python -m capacity_learning.dynamics fit
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from capacity_learning.bodies import OUT, nominal, PD, servo_step, CTRL_DT, PARAMS  # noqa: E402

H = 5
TRAIN, VAL, TEST = list(range(0, 12)), list(range(12, 15)), list(range(15, 20))


class Nominal:
    def __init__(self):
        S, facts, R = nominal()
        self.m, self.R = S["m"], R
        self.d = mujoco.MjData(self.m)
        self.pd = PD(R, S["q_settled"][R["qad"]])
        self.every = int(round(CTRL_DT / float(self.m.opt.timestep)))
        self.nq, self.nv = self.m.nq, self.m.nv

    def predict(self, x, u):
        d = self.d
        d.qpos[:] = x[:self.nq]
        d.qvel[:] = x[self.nq:]
        mujoco.mj_forward(self.m, d)
        servo_step(self.m, d, self.R, self.pd, u, 1.0, self.every)
        return np.concatenate([d.qpos, d.qvel])

    def residual(self, x_true, x_hat):
        dq = np.zeros(self.nv)
        mujoco.mj_differentiatePos(self.m, dq, 1.0, x_hat[:self.nq], x_true[:self.nq])
        return np.concatenate([dq, x_true[self.nq:] - x_hat[self.nq:]])

    def add(self, x_hat, r):
        q = x_hat[:self.nq].copy()
        mujoco.mj_integratePos(self.m, q, r[:self.nv], 1.0)
        return np.concatenate([q, x_hat[self.nq:] + r[self.nv:]])


def feat(x, u, qad):
    return np.concatenate([x, u - x[qad]])


def load(N, out=None):
    """Per body: lists of (X, U, Xhat, Rres, F, Fh, name) per probe."""
    out = out or OUT
    data = {}
    for i in range(20):
        z = np.load(out / f"body_{i}.npz")
        X, U = z["X"], z["U"]
        names = [str(n) for n in z["probes"]]
        probes = []
        for p in range(X.shape[0]):
            xh = np.array([N.predict(X[p, k], U[p, k]) for k in range(U.shape[1])])
            rr = np.array([N.residual(X[p, k + 1], xh[k]) for k in range(U.shape[1])])
            F = np.array([feat(X[p, k], U[p, k], N.R["qad"]) for k in range(U.shape[1])])
            Fh = np.array([np.concatenate([F[max(0, k - j)] for j in range(H)]) for k in range(U.shape[1])])
            probes.append(dict(X=X[p], U=U[p], Xhat=xh, R=rr, F=F, Fh=Fh, name=names[p]))
        data[i] = probes
    return data


def stack(data, bodies, key):
    F = np.concatenate([pr[key] for b in bodies for pr in data[b]])
    Y = np.concatenate([pr["R"] for b in bodies for pr in data[b]])
    return F, Y


def fit_models(data):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    models = {}
    for key, tag in (("F", ""), ("Fh", "_h5")):
        Ftr, Ytr = stack(data, TRAIN, key)
        Fva, Yva = stack(data, VAL, key)
        sx, sy = StandardScaler().fit(Ftr), StandardScaler().fit(Ytr)
        best = None
        for a in (1e-2, 1e-1, 1.0, 10.0, 100.0):
            r = Ridge(alpha=a).fit(sx.transform(Ftr), sy.transform(Ytr))
            err = np.sqrt(np.mean((sy.inverse_transform(r.predict(sx.transform(Fva))) - Yva) ** 2))
            if best is None or err < best[0]:
                best = (err, a, r)
        models["ridge" + tag] = dict(sx=sx, sy=sy, m=best[2], alpha=best[1], val_rmse=float(best[0]))
        t = time.time()
        mlp = MLPRegressor(hidden_layer_sizes=(128, 128), early_stopping=True, max_iter=400, random_state=0,
                           validation_fraction=0.15, n_iter_no_change=15).fit(sx.transform(Ftr), sy.transform(Ytr))
        err = np.sqrt(np.mean((sy.inverse_transform(mlp.predict(sx.transform(Fva))) - Yva) ** 2))
        models["mlp" + tag] = dict(sx=sx, sy=sy, m=mlp, val_rmse=float(err), fit_s=round(time.time() - t, 1), iters=mlp.n_iter_)
    return models


def predict(model, F):
    if model is None:
        return np.zeros((F.shape[0], 70))
    return model["sy"].inverse_transform(model["m"].predict(model["sx"].transform(F)))


def one_step(data, models, N, bodies):
    out = {}
    jd = N.R["dof"]
    for name in ["nominal"] + list(models):
        key = "Fh" if name.endswith("_h5") else "F"
        F, Y = stack(data, bodies, key)
        P = predict(models.get(name), F)
        E = P - Y
        out[name] = dict(dq_joint_rad=float(np.sqrt(np.mean(E[:, jd] ** 2))), dq_base=float(np.sqrt(np.mean(E[:, :6] ** 2))),
                         dv_joint=float(np.sqrt(np.mean(E[:, N.nv + jd] ** 2))), all=float(np.sqrt(np.mean(E ** 2))))
    return out


def rollout(data, models, N, bodies, steps=10, starts=(0, 10, 20, 30)):
    out = {}
    jd, qad = N.R["dof"], N.R["qad"]
    for name in ["nominal"] + list(models):
        errs, errs1 = [], []
        for b in bodies:
            for pr in data[b]:
                for k0 in starts:
                    x = pr["X"][k0].copy()
                    for j in range(steps):
                        k = k0 + j
                        xh = N.predict(x, pr["U"][k])
                        if name == "nominal":
                            x = xh
                        else:
                            f = feat(x, pr["U"][k], qad)
                            if name.endswith("_h5"):
                                f = np.concatenate([f] + [pr["F"][max(0, k - j2)] for j2 in range(1, H)])
                            x = N.add(xh, predict(models[name], f[None])[0])
                        if j == 0:
                            errs1.append(x[qad] - pr["X"][k + 1][qad])
                    errs.append(x[qad] - pr["X"][k0 + steps][qad])
        out[name] = dict(joint_rad_at_10=float(np.sqrt(np.mean(np.array(errs) ** 2))),
                         joint_rad_at_1=float(np.sqrt(np.mean(np.array(errs1) ** 2))))
    return out


def identify(data, use=None, out=None):
    """Hidden parameters from probe statistics: leave-one-body-out ridge, R² per parameter. `use` = probe names."""
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    draws = json.loads(((out or OUT) / "bodies.json").read_text())["bodies"]
    Fb = np.array([np.concatenate([np.concatenate([pr["R"].mean(0), pr["R"].std(0)]) for pr in data[i]
                                   if use is None or pr["name"] in use]) for i in range(20)])
    Yb = np.array([[draws[i][p] for p in PARAMS] for i in range(20)])
    pred = np.zeros_like(Yb)
    for i in range(20):
        tr = [j for j in range(20) if j != i]
        sx = StandardScaler().fit(Fb[tr])
        r = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(sx.transform(Fb[tr]), Yb[tr])
        pred[i] = r.predict(sx.transform(Fb[i:i + 1]))[0]
    r2 = 1 - ((pred - Yb) ** 2).sum(0) / ((Yb - Yb.mean(0)) ** 2).sum(0)
    return {p: round(float(v), 3) for p, v in zip(PARAMS, r2)}


def rollout_own(data, models, N, bodies, steps=50, report=(10, 50)):
    """Open-loop rollout from the probe start; history models are fed their OWN predicted history."""
    out = {}
    qad = N.R["qad"]
    for name in ["nominal"] + list(models):
        errs = {r: [] for r in report}
        nonfinite = 0
        for b in bodies:
            for pr in data[b]:
                x = pr["X"][0].copy()
                hist = []
                for k in range(steps):
                    xh = N.predict(x, pr["U"][k])
                    if name == "nominal":
                        x = xh
                    else:
                        f = feat(x, pr["U"][k], qad)
                        hist.insert(0, f)
                        if name.endswith("_h5"):
                            f = np.concatenate([hist[min(j, len(hist) - 1)] for j in range(H)])
                        x = N.add(xh, predict(models[name], f[None])[0])
                    if not np.isfinite(x).all():
                        nonfinite += 1
                        break
                    if k + 1 in errs:
                        errs[k + 1].append(x[qad] - pr["X"][k + 1][qad])
        out[name] = {f"joint_rad_at_{r}": float(np.sqrt(np.mean(np.array(v) ** 2))) if v else None for r, v in errs.items()}
        out[name]["nonfinite"] = nonfinite
    return out


def main2():
    """Test 2: confound-separating probes, information gain per probe, corrected 1 s rollouts (v2 data)."""
    import evaluator as E
    t0 = time.time()
    out = OUT / "v2"
    N = Nominal()
    data = load(N, out)
    names = [pr["name"] for pr in data[0]]
    base8 = names[:8]
    print("probes", names, flush=True)
    r2_base = identify(data, base8, out)
    r2_all = identify(data, names, out)
    gain_add = {}
    for pname in names[8:]:
        r2 = identify(data, base8 + [pname], out)
        gain_add[pname] = {k: round(r2[k] - r2_base[k], 3) for k in PARAMS}
        print("ADD", pname, gain_add[pname], flush=True)
    gain_drop = {}
    for pname in names:
        r2 = identify(data, [n for n in names if n != pname], out)
        gain_drop[pname] = {k: round(r2_all[k] - r2[k], 3) for k in PARAMS}
    models = fit_models(data)
    for k, v in models.items():
        print("FIT", k, {kk: vv for kk, vv in v.items() if kk not in ("sx", "sy", "m")}, flush=True)
    res = dict(probes=names, identify_r2_base8=r2_base, identify_r2_all12=r2_all, gain_when_added_to_base8=gain_add,
               gain_leave_one_probe_out=gain_drop, one_step_test=one_step(data, models, N, TEST),
               rollout_own_history_test=rollout_own(data, models, N, TEST), wall_s=round(time.time() - t0, 1),
               provenance="hidden-parameter plants in simulation (v2/bodies.json); nothing measured on hardware")
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    for k, v in res["rollout_own_history_test"].items():
        print("ROLLOUT(own hist) test", k, v)
    print("R2 base8", r2_base)
    print("R2 all12", r2_all)
    E.register("Program A test 2: confound-separating probes (forward lean, one-leg lift, ankle-roll slip, 2 Hz arm swing); information gain per probe; corrected 1 s rollouts",
               dict(bodies=20, probes=names, split=dict(train=TRAIN, val=VAL, test=TEST), history=H),
               dict(identify_r2_base8=r2_base, identify_r2_all12=r2_all, gain_when_added_to_base8=gain_add,
                    rollout_own_history_test=res["rollout_own_history_test"]),
               "provisional", cost_cpu_h=round(res["wall_s"] / 3600, 3), seeds=[0], program="A",
               notes="simulation-only; LOO over 20 bodies; rollouts 1 s open-loop with own predicted history")


def main():
    import evaluator as E
    t0 = time.time()
    N = Nominal()
    data = load(N)
    n_tr = sum(pr["R"].shape[0] for b in TRAIN for pr in data[b])
    print("loaded; train samples", n_tr, "nominal residual RMS (train)", round(float(np.sqrt(np.mean(stack(data, TRAIN, 'F')[1] ** 2))), 5), flush=True)
    models = fit_models(data)
    for k, v in models.items():
        print("FIT", k, {kk: vv for kk, vv in v.items() if kk not in ("sx", "sy", "m")}, flush=True)
    res = dict(one_step_test=one_step(data, models, N, TEST), one_step_train=one_step(data, models, N, TRAIN),
               rollout_test=rollout(data, models, N, TEST), identify_r2_loo=identify(data),
               split=dict(train=TRAIN, val=VAL, test=TEST), history=H, wall_s=round(time.time() - t0, 1),
               provenance="hidden-parameter plants in simulation (bodies.json); nothing measured on hardware")
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    for k, v in res["one_step_test"].items():
        print("ONE-STEP test", k, {kk: round(vv, 5) for kk, vv in v.items()})
    for k, v in res["rollout_test"].items():
        print("ROLLOUT test", k, {kk: round(vv, 5) for kk, vv in v.items()})
    print("IDENTIFY R2 (LOO)", res["identify_r2_loo"])
    E.register("Program A pilot: learned residual over the nominal model on hidden-parameter bodies; probe-based parameter identification",
               dict(bodies=20, probes=8, ctrl_hz=50, split=res["split"], models=list(models), history=H),
               dict(one_step_test=res["one_step_test"], rollout_test=res["rollout_test"], identify_r2_loo=res["identify_r2_loo"]),
               "provisional", cost_cpu_h=round(res["wall_s"] / 3600, 3), seeds=[0], program="A",
               notes="simulation-only; hidden draws are simulator parameters, not hardware measurements")


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] == "fit":
        main()
    elif sys.argv[1:] and sys.argv[1] == "fit2":
        main2()
