"""Labelled disturbance dataset for the affordance model (DEVELOPMENTAL.md, question 2).

Random pushes from the settled stand under the v5.1 executor. For each trial the full state (qpos, qvel) is saved at
push end and every 0.1 s after it up to +0.5 s, with the policy's own best margin at that instant, and the trial's
gb1 outcome (ok, reason). A positive label (recovered) is a certificate that the state is in V; a negative one is
censored (this executor failed) — a lower bound on V, not V.

Usage: PYTHONPATH=src python -m capacity_learning.experiments gen <n> [seed] [dt]
       PYTHONPATH=src python -m capacity_learning.experiments table
Files: results/unified/learn/push/<seed>_<i>.npz (states) and .json (label, push, situation, margins).
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("WBC_STEPPER", "margin")

import numpy as np  # noqa: E402
import mujoco  # noqa: E402

from movement_law.paths import RESULTS  # noqa: E402

OUT = RESULTS / "unified" / "learn" / "push"
TIMES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]      # s after push end
KINDS = ["flat", "flat", "flat", "slope", "friction", "payload"]   # flat weighted; strip/stair excluded (no floor / later)


def draw(rng):
    """A push and a situation, wider than gb1's: impulse 3–40 N·s, duration 0.08–0.25 s, any horizontal direction."""
    kind = KINDS[rng.integers(len(KINDS))]
    ang = rng.uniform(0, 2 * np.pi)
    dur = float(rng.uniform(0.08, 0.25))
    imp = float(rng.uniform(3.0, 40.0))
    row = dict(push=[round(imp / dur, 1), round(dur, 3), [round(float(np.cos(ang)), 4), round(float(np.sin(ang)), 4), 0.0]],
               kind=kind, robot="G1")
    if kind == "slope":
        row["slope_deg"] = round(float(rng.uniform(-6, 6)), 2)
    elif kind == "friction":
        row["friction"] = round(float(rng.uniform(0.3, 0.9)), 3)
    elif kind == "payload":
        row["payload"] = [round(float(rng.uniform(1, 6)), 2), [0.0, 0.0, round(float(rng.uniform(0.1, 0.4)), 3)]]
    return row


def trial(row, dt=1e-3):
    """v5.1 through the gb1 horizon; states and margins at TIMES after push end; the gb1 verdict."""
    import wbc.grid as Gm
    from wbc.run import make, CTRL_DT, _up, _bad_contact, TH
    from wbc.model import backemf_all
    from ubal.margin_policy import MarginPolicy
    P = json.loads(Gm.PREREG.read_text())
    sit = Gm._situation(row)
    S, facts, R, ctl = make("G1", dt, sit)
    m = S["m"]
    d = mujoco.MjData(m)
    d.qpos[:] = S["q_settled"]
    d.qvel[:] = S["v_settled"]
    mujoco.mj_forward(m, d)
    h0 = float(d.subtree_com[0][2])
    stp = MarginPolicy(ctl, S, facts, sit)
    torso = facts["torso"]
    dt_s = float(m.opt.timestep)
    every = max(1, int(round(CTRL_DT / dt_s)))
    t_push, horizon = P["t_push_s"], P["horizon_s"]
    force, dur, direction = row["push"]
    fvec = float(force) * np.asarray(direction, float) / max(np.linalg.norm(direction), 1e-12)
    push_end = t_push + float(dur)
    marks = {round(push_end + a, 4): a for a in TIMES}
    states, margins = {}, {}
    reason = None
    v_m = w_m = 0.0
    up_m, z_m = 1.0, 10.0
    Jc = np.zeros((3, m.nv))
    n = int(round(horizon / dt_s))
    for s in range(n):
        t = s * dt_s
        if s % every == 0:
            mujoco.mj_forward(m, d)
            stp.update(d, t)
            ctl.tick(d, t)
        backemf_all(m, d, R)
        d.xfrc_applied[:] = 0
        if t_push <= t < push_end:
            d.xfrc_applied[torso, :3] = fvec
        mujoco.mj_step(m, d)
        tk = round(t + dt_s, 4)
        if tk in marks:
            a = marks[tk]
            states[a] = (d.qpos.copy(), d.qvel.copy())
            margins[a] = None if stp.best_margin is None else float(stp.best_margin)
        z, up = float(d.subtree_com[0][2]), float(_up(d, torso))
        if reason is None and _bad_contact(m, d, facts, TH["contact_n"]):
            reason = "FORBIDDEN_CONTACT"
        if reason is None and z < TH["h_fall"] * h0:
            reason = "COLLAPSED"
        if reason is None and up < 0.5:
            reason = "TIPPED"
        if t >= horizon - TH["quiet_s"]:
            mujoco.mj_jacSubtreeCom(m, d, Jc, 0)
            v_m = max(v_m, float(np.linalg.norm(Jc @ d.qvel)))
            w_m = max(w_m, float(np.linalg.norm(d.cvel[torso][:3])))
            up_m, z_m = min(up_m, up), min(z_m, z)
    if reason is None and not (v_m < TH["v_max"] and w_m < TH["w_max"] and up_m >= TH["up_end"] and z_m >= TH["h_frac"] * h0):
        reason = "NOT_QUIET"
    return dict(ok=reason is None, reason=reason, push_end=push_end, h0=h0, margins=margins,
                n_steps=stp.n_steps, decision=stp.decision), states


def _one(args):
    seed, i, dt = args
    p = OUT / f"{seed}_{i}"
    if p.with_suffix(".json").exists():
        return
    rng = np.random.default_rng([seed, i])
    row = draw(rng)
    try:
        lab, states = trial(row, dt)
    except Exception as exc:
        (p.with_suffix(".json")).write_text(json.dumps(dict(row=row, error=str(exc))))
        print("TRIAL", seed, i, "ERROR", exc, flush=True)
        return
    np.savez(p.with_suffix(".npz"), times=np.array(sorted(states)),
             qpos=np.stack([states[a][0] for a in sorted(states)]), qvel=np.stack([states[a][1] for a in sorted(states)]))
    (p.with_suffix(".json")).write_text(json.dumps(dict(row=row, dt=dt, **lab)))
    print("TRIAL", seed, i, row["kind"], round(row["push"][0] * row["push"][1], 1), "N·s", lab["ok"], lab["reason"], flush=True)


def gen(n, seed=0, dt=1e-3):
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(int(os.environ.get("GEN_PROCS", "12"))) as pool:
        list(pool.imap_unordered(_one, [(seed, i, dt) for i in range(n)]))


def table():
    import collections
    recs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    recs = [r for r in recs if "ok" in r]
    print("trials", len(recs), "recovered", sum(r["ok"] for r in recs))
    print(collections.Counter(r["reason"] for r in recs))
    by = collections.defaultdict(list)
    for r in recs:
        by[r["row"]["kind"]].append(r["ok"])
    for k, v in by.items():
        print(f"  {k:9s} {sum(v)}/{len(v)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gen":
        gen(int(a[1]), int(a[2]) if len(a) > 2 else 0, float(a[3]) if len(a) > 3 else 1e-3)
    elif a[0] == "table":
        table()
