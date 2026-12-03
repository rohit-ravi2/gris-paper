"""Recovery synergies: PCA of the whole-body motion in the second after a push (G1, gb1 dev rows, v4 executor).

Stage 1 (sim): re-run each dev row at 1 ms with joint trajectories recorded at 30 Hz; keep the actuated-joint angle
deviation from the settled pose for t in [0.5, 1.5) s (30 frames x 29 joints) plus outcome and step count.
Stage 2 (analysis): PCA over all frames of all trials (joint-space synergies); variance explained; per-trial
synergy usage (RMS of each PC score); separation of recovered vs failed by usage (AUC); and the same PCA on
recovered trials only (how many synergies a successful recovery needs).
Usage: PYTHONPATH=src WBC_STEPPER=u6 python -m ubal.synergy_pca [sim|analyze]
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "u6")

import numpy as np  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

OUT = RESULTS / "unified" / "synergy"


def sim():
    import wbc.grid as Gm
    from wbc.bench_g1 import sample
    from wbc.run import rollout, make
    from ubal.stepper import UStepper
    OUT.mkdir(parents=True, exist_ok=True)
    P = json.loads(Gm.PREREG.read_text())
    for row in sample("dev"):
        path = OUT / f"{row['id']}.npz"
        if path.exists():
            continue
        sit = Gm._situation(row)
        plant = make("G1", 1e-3, sit)
        S, R = plant[0], plant[2]
        r = rollout("G1", dt=1e-3, T=P["horizon_s"], push=row["push"], t_push=P["t_push_s"], cond=sit,
                    stepper=lambda c, S_, f: UStepper(c, S_, f, sit), plant=plant, record_q=True)
        q = np.asarray(r["q"])
        if q.ndim < 2:   # a trial that ended before the first recorded frame
            q = q.reshape(0, plant[0]["m"].nq)
        dtq = float(r["dt_q"])
        qa = R["qad"]
        i0, i1 = int(round(0.5 / dtq)), int(round(1.5 / dtq))
        seg = np.full((i1 - i0, len(qa)), np.nan)
        part = q[i0:i1, :][:, qa] - S["q_settled"][qa]
        seg[:len(part)] = part
        np.savez(path, seg=seg, ok=r["ok"], reason=str(r["reason"]), n_steps=r["n_steps"] or 0, kind=row["kind"],
                 row=json.dumps(row))
        print("SIM", row["id"], row["kind"], r["ok"], r["reason"], r["n_steps"], flush=True)


def auc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg]))


def analyze():
    trials = []
    skipped = []
    for p in sorted(OUT.glob("*.npz")):
        z = np.load(p)
        seg = z["seg"]
        if seg.ndim < 2 or (~np.isnan(seg).any(1)).sum() < 3:
            skipped.append(p.stem)   # fell before the analysis window had 3 frames
            continue
        trials.append(dict(id=p.stem, seg=seg, ok=bool(z["ok"]), steps=int(z["n_steps"]), kind=str(z["kind"])))
    # frames before a fall are kept; frames after the trial ended are NaN and dropped
    frames = np.vstack([t["seg"][~np.isnan(t["seg"]).any(1)] for t in trials])
    mu = frames.mean(0)
    U, S, Vt = np.linalg.svd(frames - mu, full_matrices=False)
    var = S**2 / np.sum(S**2)
    cum = np.cumsum(var)
    k90 = int(np.searchsorted(cum, 0.90) + 1)
    use = []
    for t in trials:
        f = t["seg"][~np.isnan(t["seg"]).any(1)]
        sc = (f - mu) @ Vt[:6].T
        use.append(np.sqrt(np.mean(sc**2, axis=0)))
    use = np.array(use)
    y = np.array([1.0 if t["ok"] else 0.0 for t in trials])
    sep = [round(max(auc(use[:, k], y), 1 - auc(use[:, k], y)), 3) for k in range(6)]
    # synergies needed by successful recoveries alone
    okf = np.vstack([t["seg"][~np.isnan(t["seg"]).any(1)] for t in trials if t["ok"]])
    _, So, Vto = np.linalg.svd(okf - okf.mean(0), full_matrices=False)
    vo = So**2 / np.sum(So**2)
    import mujoco
    from wbc.model import build
    S_, _, R = build("G1", 1e-3)
    names = [mujoco.mj_id2name(S_["m"], mujoco.mjtObj.mjOBJ_JOINT, j) for j in R["jnt"]]
    top = []
    for k in range(4):
        idx = np.argsort(-np.abs(Vt[k]))[:5]
        top.append({names[i].replace("_joint", ""): round(float(Vt[k, i]), 2) for i in idx})
    res = dict(n_trials=len(trials), n_ok=int(y.sum()), skipped_no_frames=skipped, var=[round(float(v), 3) for v in var[:8]],
               k_for_90pct=k90, usage_auc_ok_vs_fail=sep,
               ok_only_var=[round(float(v), 3) for v in vo[:8]],
               ok_only_k90=int(np.searchsorted(np.cumsum(vo), 0.90) + 1), top_joints=top,
               mean_usage_ok=[round(float(v), 3) for v in use[y == 1].mean(0)],
               mean_usage_fail=[round(float(v), 3) for v in use[y == 0].mean(0)])
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps(res), flush=True)


if __name__ == "__main__":
    (analyze if len(sys.argv) > 1 and sys.argv[1] == "analyze" else sim)()
